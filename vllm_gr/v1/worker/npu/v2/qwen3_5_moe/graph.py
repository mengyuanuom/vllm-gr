# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""TP attention heads with optional SP token rows on the configured communicator."""

import torch.distributed as dist

from vllm_gr.logger import init_logger

from ..parallel.layout import ParallelLayout
from ..parallel.partition import BeamPartition
from ..qwen3_5.graph import HybridGraph
from ..qwen3_5.layout import MOE_35B
from .projections import NativeProjections, ReplicatedProjections

logger = init_logger(__name__)


class TPGraph(HybridGraph):
    """Share GDN and GQA histories independently of the collective owner."""

    xattention_flag = "VLLM_GR_QWEN35_XATTENTION"

    def __init__(self, config, size, sequence_parallel):
        from vllm.distributed import get_tp_group

        super().__init__(config, MOE_35B)
        self.group = get_tp_group()
        self.rank = self.group.rank_in_group
        self.size = self.group.world_size
        if self.size != size:
            raise ValueError("NPU communicator size differs from configured TP degree")
        self.layout = ParallelLayout(size, self.rank, sequence_parallel)
        self.partition = None
        self.shards = {}

    def _attention_kernels(self):
        from . import gdn, gqa

        return gdn.forward, gqa.forward


class NativeGraph(TPGraph):
    """Pass full rows at the model boundary. Ascend owns all TP/SP/EP operations."""

    projections = NativeProjections

    def _attention_layers(self, model):
        # Check the loaded decoder, not just the requested FlashComm flag.
        from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer

        layers = [layer for layer in model.modules() if isinstance(layer, Qwen3_5DecoderLayer)]
        self._validate_layers(layers)
        yield from super()._attention_layers(model)

    def _validate_layers(self, layers):
        sp = self.layout.split_rows
        ep = self.size if sp else 1
        if len(layers) != self.expected_layers[0]:
            raise RuntimeError("Missing native Qwen3.5 decoder layers")
        for layer in layers:
            moe = layer.mlp.experts.moe_config
            if (
                layer.use_attn_reduce_scatter_for_moe != sp
                or moe.is_sequence_parallel != sp
                or moe.ep_size != ep
            ):
                raise RuntimeError("Native Qwen3.5 SP/EP layout differs from the requested mode")
        logger.info(
            "Qwen3.5 native rank=%d TP=%d SP=%s EP=%d layers=%d",
            self.rank,
            self.size,
            sp,
            ep,
            len(layers),
        )


class ShardedGraph(TPGraph):
    """Keep rows local through the replicated experts, LM head and constraints."""

    projections = ReplicatedProjections

    def gather(self, value):
        output = value.new_empty((value.shape[0] * self.size, *value.shape[1:]))
        dist.all_gather_into_tensor(output, value.contiguous(), group=self.group.device_group)
        return output

    def _configure_rows(self):
        self.rows = self.layout.rows(self.total_rows)
        self.start = self.rank * self.rows if self.layout.split_rows else 0
        self.partition = (
            BeamPartition(self.total_rows, self.group)
            if self.layout.split_rows and not self.prefill
            else None
        )

    def _selected_hidden(self, hidden):
        selected = super()._selected_hidden(hidden)
        if self.prefill and self.layout.split_rows:
            return self.gather(selected)[-1:]
        return selected
