# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared single-device and TP graph banks for Prefill, Decode 1 and Decode 2."""

import os
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from vllm_gr.logger import init_logger

from .beam_state import capture_context, scoped_attention, xattention_decode_metadata
from .layout import DENSE_08

logger = init_logger(__name__)


class HybridState:
    xattention_page_size = 128
    xattention_flag = "GR_QWEN3_5_XATTENTION"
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
        self.entries = {}
        self.geometry = None

    def set_parents(self, tokens, parents=None):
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
            # A Decode graph captures addresses from its preceding stages.
            # Never reuse it across incompatible input/attention configurations.
            self.xattention = os.getenv(self.xattention_flag) == "1"
            if self.xattention and (length % self.xattention_page_size or view.beam_width != 128):
                raise ValueError("XAttention 128 requires a page-aligned prompt and Beam128")
            geometry = (length, view.beam_width, self.xattention)
            if self.geometry != geometry:
                # Keep a single capture set per worker, including when prompt lengths vary.
                self.entries.clear()
                self.geometry = geometry
            self.total_rows = length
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


@dataclass
class GraphEntry:
    graph: object
    input_ids: torch.Tensor
    positions: torch.Tensor
    parents: torch.Tensor | None
    output: torch.Tensor
    state: tuple
    seen: set
    metadata: tuple


class HybridGraph(HybridState):
    def __init__(self, config, layout=DENSE_08):
        super().__init__(config, layout)
        self.layers = None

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

    def _model_forward(self, model, ids, positions):
        if self.layers is None:
            self.layers = tuple(self._attention_layers(model))
        with scoped_attention(self.layers, self):
            return model(
                input_ids=ids,
                positions=positions,
                intermediate_tensors=None,
                inputs_embeds=None,
            )

    def run(self, model, input_ids, positions):
        if input_ids.shape[0] != self.total_rows or positions.shape[-1] != self.total_rows:
            raise RuntimeError("Qwen ACL graphs require unsharded token IDs and positions")
        if self.prefill:
            self.prefill_tokens = self.total_rows
        ids = (
            input_ids
            if self.rows == self.total_rows
            else input_ids.narrow(0, self.start, self.rows)
        )
        pos = positions
        if self.size == 1 and os.environ.get("GR_QWEN3_5_EAGER") == "1":
            self._initialize_metadata(pos.device)
            self.full_pos = pos
            self.static_slot = torch.zeros(1, dtype=torch.int32, device=ids.device)
            self.no_initial_state = torch.zeros(1, dtype=torch.bool, device=ids.device)
            if not self.prefill:
                self.all_parents = self.parents
                self.decode_lengths = torch.ones_like(self.query_start)
                self.decode_lengths[0].zero_()
            return self._selected_hidden(self._model_forward(model, ids, pos))
        first_replay = self.step not in self.entries
        if first_replay:
            self.entries[self.step] = self._capture(model, ids, pos)
        entry = self.entries[self.step]
        entry.input_ids.copy_(ids)
        entry.positions.copy_(pos)
        if entry.parents is not None:
            entry.parents.copy_(self.parents)
        profile = os.getenv("VLLM_GR_QWEN35_PROFILE_REPLAY")
        if profile:
            marker = f"QwenBeam/{profile}/step{self.step}/rank{self.rank}"
            with torch.profiler.record_function(marker):
                entry.graph.replay()
        else:
            entry.graph.replay()
        self.gdn, self.prefix_kv, self.suffix_kv = (dict(mapping) for mapping in entry.state)
        self.seen = set(entry.seen)
        log_replay = logger.info if first_replay else logger.debug
        log_replay(
            f"QWEN_ACL_GRAPH rank={self.rank} event=replay step={self.step} "
            f"global_rows={self.total_rows} local_rows={self.rows} "
            f"attention={'fia' if self.prefill else ('xattention' if self.use_xattention else 'reference')}",
        )
        return entry.output

    def _state(self):
        return dict(self.gdn), dict(self.prefix_kv), dict(self.suffix_kv)

    def _capture(self, model, ids, pos):
        self._initialize_metadata(pos.device)
        self.static_slot = torch.zeros(1, dtype=torch.int32, device=ids.device)
        self.no_initial_state = torch.zeros(1, dtype=torch.bool, device=ids.device)
        static_ids, static_pos = ids.clone(), pos.clone()
        self.full_pos = static_pos
        parent_buf = None
        if not self.prefill:
            if self.parents is None:
                raise RuntimeError("Decode capture requires parent beam indices")
            parent_buf = self.parents.clone()
            self.all_parents = parent_buf
            # Ascend GDN expects the initial offset followed by one length per beam.
            self.decode_lengths = torch.ones_like(self.query_start)
            self.decode_lengths[0].zero_()
        before = self._state()
        from vllm.forward_context import get_forward_context

        with capture_context(get_forward_context()) as rewind:
            self._model_forward(model, static_ids, static_pos)
            torch.npu.synchronize()
            rewind()
            self.gdn, self.prefix_kv, self.suffix_kv = (dict(mapping) for mapping in before)
            self.seen.clear()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                hidden = self._model_forward(model, static_ids, static_pos)
                output = self._selected_hidden(hidden)
        logger.debug(
            f"QWEN_ACL_GRAPH rank={self.rank} event=capture step={self.step} "
            f"global_rows={self.total_rows} local_rows={self.rows} "
            f"attention={'fia' if self.prefill else ('xattention' if self.use_xattention else 'reference')}",
        )
        metadata = (
            self.query_start,
            self.static_slot,
            self.no_initial_state,
            self.mask,
            self.prefill_chunk if self.prefill else (self.slots, self.decode_lengths),
            self.xattention_metadata if self.use_xattention else None,
        )
        return GraphEntry(
            graph,
            static_ids,
            static_pos,
            parent_buf,
            output,
            self._state(),
            set(self.seen),
            metadata,
        )
