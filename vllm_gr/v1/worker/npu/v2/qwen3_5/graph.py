# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-device graph banks for Prefill, Decode 1 and Decode 2."""

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from .beam_state import capture_context, scoped_attention
from .layout import DENSE_08

logger = logging.getLogger(__name__)


class DenseState:
    xattention_page_size = 128

    def __init__(self, config, layout=DENSE_08):
        self.layout = layout
        self.mask = None
        self.prefix_kv = {}
        self.suffix_kv = {}
        self.gdn = {}
        self.prefill_tokens: int | None = None
        self.parents = None
        self.seen = set()
        self.chunk_builder = SimpleNamespace(vllm_config=config)

    def set_parents(self, tokens, parents=None):
        if parents is None:
            parents = torch.zeros_like(tokens, dtype=torch.int64)
        self.parents = parents.reshape(-1).to(dtype=torch.int64, copy=True).clamp_min_(0)

    @contextmanager
    def forward(self, execution, is_last):
        if execution.batch_size != 1:
            raise ValueError("Single-device Beam requires one request per Beam session")
        self.prefill = execution.kind == "prefill"
        self.is_last = is_last
        self.step = execution.stage_index
        self.use_xattention = not self.prefill and os.getenv("GR_QWEN3_5_XATTENTION") == "1"
        self.seen.clear()
        if self.prefill:
            self.total_rows = execution.num_prompt_tokens_by_request[0]
            self.gdn.clear()
            self.prefix_kv.clear()
            self.suffix_kv.clear()
            self.parents = None
        else:
            self.total_rows = execution.input_width
        self.rows = self.total_rows
        yield
        if (len(self.seen), len(self.gdn), len(self.prefix_kv)) != self.layout.layers:
            raise RuntimeError("Single-device Beam did not visit all hybrid attention layers")

    def _initialize_metadata(self, device):
        if self.prefill:
            from vllm_ascend.attention.gdn_attn_builder import (
                _build_non_spec_chunked_prefill_metadata,
            )

            cfg = self.chunk_builder.vllm_config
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
            self.xattention_metadata = (
                torch.arange(length // 128, dtype=torch.int32, device=device).view(1, -1),
                torch.full((1,), length, dtype=torch.int32, device=device),
                torch.full((1,), self.step, dtype=torch.int32, device=device),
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


class DenseGraph(DenseState):
    def __init__(self, config, layout=DENSE_08):
        super().__init__(config, layout)
        self.entries = {}
        self.in_model_graph = False

        self.layers = None

    def _attention_layers(self, model):
        from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
        from vllm_ascend.patch.worker.patch_qwen3_5 import _GDN_PATCH_TARGET

        from . import gdn, gqa

        for layer in model.modules():
            if isinstance(layer, _GDN_PATCH_TARGET):
                yield layer, gdn.forward
            elif isinstance(layer, Qwen3NextAttention):
                yield layer, gqa.forward

    def run(
        self, model, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs
    ):
        def original(module, token_ids, pos, **kw):
            if self.layers is None:
                self.layers = tuple(self._attention_layers(module))
            with scoped_attention(self.layers, self):
                return module(
                    input_ids=token_ids,
                    positions=pos,
                    intermediate_tensors=None,
                    inputs_embeds=None,
                    **kw,
                )

        if intermediate_tensors is not None or input_ids is None or inputs_embeds is not None:
            raise RuntimeError(
                "Qwen ACL graphs require a text token input on a single pipeline stage"
            )
        if positions.shape[-1] != self.total_rows:
            raise RuntimeError("Qwen ACL graphs require unsharded runner positions")
        if self.prefill:
            self.prefill_tokens = self.total_rows
        key = (self.prefill_tokens, self.step, self.total_rows, self.is_last, self.use_xattention)
        ids = input_ids
        pos = positions
        if os.environ.get("GR_QWEN3_5_EAGER") == "1":
            self._initialize_metadata(pos.device)
            self.full_pos = pos
            self.static_slot = torch.zeros(1, dtype=torch.int32, device=ids.device)
            self.no_initial_state = torch.zeros(1, dtype=torch.bool, device=ids.device)
            if not self.prefill:
                self.all_parents = self.parents
                self.decode_lengths = torch.ones_like(self.query_start)
                self.decode_lengths[0].zero_()
            return original(model, ids, pos, **kwargs)
        if key not in self.entries:
            self.entries[key] = self._capture(key, original, model, ids, pos, kwargs)
        entry = self.entries[key]
        entry.input_ids.copy_(ids)
        entry.positions.copy_(pos)
        if entry.parents is not None:
            entry.parents.copy_(self.parents)
        entry.graph.replay()
        self.gdn, self.prefix_kv, self.suffix_kv = (dict(mapping) for mapping in entry.state)
        self.seen = set(entry.seen)
        logger.debug(
            f"QWEN_ACL_GRAPH event=replay step={self.step} "
            f"global_rows={self.total_rows} local_rows={self.rows} "
            f"attention={'fia' if self.prefill else ('xattention' if self.use_xattention else 'reference')}",
        )
        return entry.output

    def _state(self):
        return dict(self.gdn), dict(self.prefix_kv), dict(self.suffix_kv)

    def _capture(self, key, original, model, ids, pos, kwargs):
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
        if os.environ.get("GR_QWEN3_5_EAGER") == "1":
            raise RuntimeError("Eager execution must not enter capture")
        before = self._state()
        from vllm.forward_context import get_forward_context

        with capture_context(get_forward_context()) as rewind:
            original(model, static_ids, static_pos, **kwargs)
            torch.npu.synchronize()
            rewind()
            self.gdn, self.prefix_kv, self.suffix_kv = (dict(mapping) for mapping in before)
            self.seen.clear()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                hidden = original(model, static_ids, static_pos, **kwargs)
                output = hidden[-1:] if self.prefill else hidden
        logger.debug(
            f"QWEN_ACL_GRAPH event=capture step={key[1]} "
            f"global_rows={key[2]} local_rows={self.rows} "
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
