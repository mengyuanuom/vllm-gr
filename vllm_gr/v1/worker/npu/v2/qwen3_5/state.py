# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Hybrid attention inputs and parent-indexed history for Ascend Beam stages."""

import os
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from vllm_gr.platforms.ascend.beam.base import BeamStagePlan

from .beam_state import capture_context, scoped_attention, xattention_decode_metadata
from .layout import DENSE_08


class HybridState:
    xattention_page_size = 128
    xattention_flag = "GR_QWEN3_5_XATTENTION"
    partition = None
    rank = 0
    size = 1

    def __init__(self, config, layout=DENSE_08):
        self.layout = layout
        self.expected_layers = layout.layers
        self.mask = None
        self.prefix_kv = {}
        self.suffix_kv = {}
        self.gdn = {}
        self.prefill_tokens: int | None = None
        self.parents = None
        self.seen = set()
        self.config = config
        self.layers = None

    def set_parents(self, tokens, parents=None):
        if self.prefill_tokens is None:
            raise RuntimeError("Beam parents require a completed Prefill")
        if parents is None:
            parents = torch.zeros_like(tokens, dtype=torch.int64)
        self.parents = parents.reshape(-1).to(dtype=torch.int64, copy=True).clamp_min_(0)

    def _configure_rows(self):
        self.rows = self.total_rows
        self.start = 0

    @contextmanager
    def forward(self, view, is_last):
        self.prefill = view.kind == "prefill"
        self.is_last = is_last
        self.step = view.stage_index
        length = view.num_prompt_tokens_by_request[0]
        if self.prefill:
            self.xattention = os.getenv(self.xattention_flag) == "1"
            if self.xattention and (length % self.xattention_page_size or view.beam_width != 128):
                raise ValueError("XAttention 128 requires a page-aligned prompt and Beam128")
            self.total_rows = self.prefill_tokens = length
            self.gdn.clear()
            self.prefix_kv.clear()
            self.suffix_kv.clear()
            self.parents = None
        else:
            if length != self.prefill_tokens or self.parents is None:
                raise RuntimeError("Decode requires matching Prefill and parent indices")
            self.total_rows = view.input_width
        self.use_xattention = not self.prefill and self.xattention
        self.seen.clear()
        self._configure_rows()
        yield
        actual = (len(self.seen), len(self.gdn), len(self.prefix_kv))
        if actual != self.expected_layers:
            raise RuntimeError(
                f"Missing hybrid layers in the Beam graph: got {actual}, expected {self.expected_layers}"
            )

    def _initialize_metadata(self, device):
        if self.prefill:
            from vllm_ascend.attention.gdn_attn_builder import (
                _build_non_spec_chunked_prefill_metadata,
            )

            cfg = self.config
            starts = torch.tensor([0, self.total_rows], dtype=torch.int32, device="cpu")
            self.query_start = starts.to(device)
            self.prefill_chunk = _build_non_spec_chunked_prefill_metadata(
                SimpleNamespace(vllm_config=cfg), starts, device
            )
            self.mask = torch.triu(
                torch.ones((2048, 2048), dtype=torch.bool, device=device), diagonal=1
            )
        else:
            self.query_start = torch.arange(self.total_rows + 1, dtype=torch.int32, device=device)
            self.slots = self.query_start[:-1]
            length = self.prefill_tokens
            if length is None:
                raise RuntimeError("Decode requires a completed Prefill")
            if self.use_xattention:
                self.xattention_metadata = xattention_decode_metadata(
                    length, self.xattention_page_size, self.step, device
                )

    def _attention_kernels(self):
        from . import gdn, gqa

        return gdn.forward, gqa.forward

    def _attention_layers(self, model):
        from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
        from vllm_ascend.patch.worker.patch_qwen3_5 import _GDN_PATCH_TARGET

        gdn, gqa = self._attention_kernels()
        for layer in model.modules():
            if isinstance(layer, _GDN_PATCH_TARGET):
                yield layer, gdn
            elif isinstance(layer, Qwen3NextAttention):
                yield layer, gqa

    def _selected_hidden(self, hidden):
        return hidden[-1:] if self.prefill else hidden

    def forward_hidden(self, model, ids, positions):
        from vllm.forward_context import get_forward_context

        if self.layers is None:
            self.layers = tuple(self._attention_layers(model))
        with capture_context(get_forward_context()), scoped_attention(self.layers, self):
            hidden = model(
                input_ids=ids,
                positions=positions,
                intermediate_tensors=None,
                inputs_embeds=None,
            )
        return self._selected_hidden(hidden)

    @contextmanager
    def prepare_stage(self, view, ids, positions, *, is_last, constrained):
        if view.batch_size != 1 or not constrained:
            raise ValueError("Qwen3.5 requires one constrained request")
        if view.stage_index not in (0, 1, 2) or is_last != (view.stage_index == 2):
            raise ValueError("Expected one Prefill followed by two Decode steps")
        if (
            view.output_width != view.beam_width
            or view.candidate_top_k != view.beam_width
            or any(w != view.beam_width for w in view.dynamic_beam_widths or ())
        ):
            raise ValueError("Qwen3.5 requires a fixed Beam width and matching candidate width")
        with self.forward(view, is_last):
            if ids.shape[0] != self.total_rows or positions.shape[-1] != self.total_rows:
                raise RuntimeError("Qwen requires unsharded token IDs and positions")
            if self.rows != self.total_rows:
                ids = ids.narrow(0, self.start, self.rows)
            # Decode reuses Prefill addresses, so key all stages by the Decode mode.
            mode = "xattention" if self.xattention else "reference"
            yield BeamStagePlan(view, ids, self.parents, mode, self, positions)

    def bind(self, positions, parents):
        device = positions.device
        self._initialize_metadata(device)
        self.static_slot = torch.zeros(1, dtype=torch.int32, device=device)
        self.no_initial_state = torch.zeros(1, dtype=torch.bool, device=device)
        self.full_pos = positions
        if not self.prefill:
            if parents is None:
                raise RuntimeError("Decode requires parent beam indices")
            self.all_parents = parents
            # Ascend GDN expects the initial offset followed by one length per beam.
            self.decode_lengths = torch.ones_like(self.query_start)
            self.decode_lengths[0].zero_()
        return (
            self.query_start,
            self.static_slot,
            self.no_initial_state,
            self.mask,
            self.prefill_chunk if self.prefill else (self.slots, self.decode_lengths),
            self.xattention_metadata if self.use_xattention else None,
        )

    def snapshot(self):
        return dict(self.gdn), dict(self.prefix_kv), dict(self.suffix_kv), set(self.seen)

    def restore(self, history):
        # Restore references, not device copies. A later stage may mutate the maps.
        gdn, prefix, suffix, seen = history
        self.gdn, self.prefix_kv, self.suffix_kv = dict(gdn), dict(prefix), dict(suffix)
        self.seen = set(seen)
