# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""TP attention heads with optional SP token rows on the configured communicator."""

import logging
import os
from contextlib import contextmanager
from types import SimpleNamespace

import torch
import torch.distributed as dist
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context

from ..parallel.layout import ParallelLayout
from ..qwen3_5.beam_state import capture_context, scoped_attention
from ..qwen3_5.graph import GraphEntry
from .partition import BeamPartition

logger = logging.getLogger(__name__)


class ShardedState:
    xattention_page_size = 128

    def __init__(self, config, size, sequence_parallel):
        self.group = get_pcp_group()
        self.rank = self.group.rank_in_group
        self.size = self.group.world_size
        if self.size != size:
            raise ValueError("NPU communicator size differs from configured TP degree")
        self.layout = ParallelLayout(size, self.rank, sequence_parallel)
        self.mask = None
        self.partition = None
        self.prefix_kv = {}
        self.suffix_kv = {}
        self.gdn = {}
        self.prefill_tokens: int | None = None
        self.parents = None
        self.seen = set()
        self.chunk_builder = SimpleNamespace(vllm_config=config)

    def gather(self, value):
        output = value.new_empty((value.shape[0] * self.size, *value.shape[1:]))
        dist.all_gather_into_tensor(output, value.contiguous(), group=self.group.device_group)
        return output

    def set_parents(self, tokens, parents=None):
        if parents is None:
            parents = torch.zeros_like(tokens, dtype=torch.int64)
        self.parents = parents.reshape(-1).to(dtype=torch.int64, copy=True).clamp_min_(0)

    @contextmanager
    def forward(self, execution, is_last):
        if execution.batch_size != 1:
            raise ValueError("Qwen TP requires one request per Beam session")
        self.prefill = execution.kind == "prefill"
        self.is_last = is_last
        self.step = execution.stage_index
        self.use_xattention = (
            not self.prefill and self.size == 4 and os.getenv("VLLM_GR_QWEN35_XATTENTION") == "1"
        )
        self.seen.clear()
        if self.prefill:
            self.total_rows = execution.num_prompt_tokens_by_request[0]
            self.partition = None
            self.gdn.clear()
            self.prefix_kv.clear()
            self.suffix_kv.clear()
            self.parents = None
        else:
            self.total_rows = execution.input_width
            self.partition = (
                BeamPartition(self.total_rows, self.group) if self.layout.split_rows else None
            )
        self.rows = self.layout.rows(self.total_rows)
        self.start = self.rank * self.rows if self.layout.split_rows else 0
        yield
        if (len(self.seen), len(self.gdn), len(self.prefix_kv)) != (40, 30, 10):
            raise RuntimeError("Missing hybrid layers in the TP graph")

    def _initialize_metadata(self, device):
        if self.prefill:
            from copy import copy

            from vllm_ascend.attention.gdn_attn_builder import (
                _build_non_spec_chunked_prefill_metadata,
            )

            cfg = copy(self.chunk_builder.vllm_config)
            cfg.parallel_config = copy(cfg.parallel_config)
            cfg.parallel_config.tensor_parallel_size = self.size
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


class ShardedGraph(ShardedState):
    def __init__(self, config, size, sequence_parallel):
        super().__init__(config, size, sequence_parallel)
        self.entries = {}

        self.layers = None
        self.shards = {}

    def _attention_layers(self, model):
        from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
        from vllm_ascend.patch.worker.patch_qwen3_5 import _GDN_PATCH_TARGET

        from . import gdn, gqa

        for layer in model.modules():
            if isinstance(layer, _GDN_PATCH_TARGET):
                yield layer, gdn.forward
            elif isinstance(layer, Qwen3NextAttention):
                yield layer, gqa.forward

    def run(self, model, input_ids, positions, **kwargs):
        def original(module, ids, pos, **kw):
            if self.layers is None:
                self.layers = tuple(self._attention_layers(module))
            with scoped_attention(self.layers, self):
                return module(
                    input_ids=ids,
                    positions=pos,
                    intermediate_tensors=None,
                    inputs_embeds=None,
                    **kw,
                )

        return self.model_forward(original, model, input_ids, positions, **kwargs)

    def model_forward(
        self,
        original,
        model,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        if intermediate_tensors is not None or input_ids is None or inputs_embeds is not None:
            raise RuntimeError(
                "Qwen ACL graphs require a text token input on a single pipeline stage"
            )
        if positions.shape[-1] != self.total_rows:
            raise RuntimeError("Qwen ACL graphs require unsharded runner positions")
        if self.prefill:
            self.prefill_tokens = self.total_rows
        key = (self.prefill_tokens, self.step, self.total_rows, self.is_last, self.use_xattention)
        ids = input_ids.narrow(0, self.start, self.rows)
        pos = positions
        if key not in self.entries:
            self.entries[key] = self._capture(key, original, model, ids, pos, kwargs)
        entry = self.entries[key]
        entry.input_ids.copy_(ids)
        entry.positions.copy_(pos)
        if entry.parents is not None:
            entry.parents.copy_(self.parents)
        profile_backend = os.getenv("VLLM_GR_QWEN35_PROFILE_REPLAY")
        if profile_backend:
            marker = f"QwenBeam/{profile_backend}/step{self.step}/rank{self.rank}"
            with torch.profiler.record_function(marker):
                entry.graph.replay()
        else:
            entry.graph.replay()
        self.gdn, self.prefix_kv, self.suffix_kv = (dict(mapping) for mapping in entry.state)
        self.seen = set(entry.seen)
        logger.debug(
            f"QWEN_ACL_GRAPH rank={self.rank} event=replay step={self.step} "
            f"global_rows={self.total_rows} local_rows={self.rows} "
            f"attention={'xattention' if self.use_xattention else ('fia' if self.prefill else 'reference')}",
        )
        return entry.output

    def _state(self):
        return dict(self.gdn), dict(self.prefix_kv), dict(self.suffix_kv)

    def _capture(self, key, original, model, ids, pos, kwargs):
        self._initialize_metadata(pos.device)
        context = get_forward_context()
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
        with capture_context(context, local_rows=self.rows) as rewind:
            # Warm one execution to prepare Triton specializations and HCCL resources.
            original(model, static_ids, static_pos, **kwargs)
            torch.npu.synchronize()
            rewind()
            self.gdn, self.prefix_kv, self.suffix_kv = (dict(mapping) for mapping in before)
            self.seen.clear()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                hidden = original(model, static_ids, static_pos, **kwargs)
                output = hidden
                if self.prefill:
                    output = hidden[-1:]
                    if self.layout.split_rows:
                        output = self.gather(output)[-1:]
        logger.debug(
            f"QWEN_ACL_GRAPH rank={self.rank} event=capture step={key[1]} "
            f"global_rows={key[2]} local_rows={self.rows} "
            f"attention={'xattention' if self.use_xattention else ('fia' if self.prefill else 'reference')}",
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
