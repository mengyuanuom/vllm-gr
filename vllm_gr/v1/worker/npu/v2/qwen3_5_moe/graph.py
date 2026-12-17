# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""TP attention heads with optional SP token rows on the configured communicator."""

from copy import copy

import torch.distributed as dist

from ..parallel.layout import ParallelLayout
from ..parallel.partition import BeamPartition
from ..qwen3_5.graph import HybridGraph
from ..qwen3_5.layout import MOE_35B


class ShardedGraph(HybridGraph):
    """Only the layout, attention kernels and last-token ownership differ."""

    xattention_flag = "VLLM_GR_QWEN35_XATTENTION"

    def __init__(self, config, size, sequence_parallel):
        from vllm.distributed import get_pcp_group

        super().__init__(config, MOE_35B)
        self.group = get_pcp_group()
        self.rank = self.group.rank_in_group
        self.size = self.group.world_size
        if self.size != size:
            raise ValueError("NPU communicator size differs from configured TP degree")
        self.layout = ParallelLayout(size, self.rank, sequence_parallel)
        self.partition = None
        self.shards = {}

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

    def _chunk_config(self):
        cfg = copy(self.config)
        cfg.parallel_config = copy(cfg.parallel_config)
        cfg.parallel_config.tensor_parallel_size = self.size
        return cfg

    def _attention_kernels(self):
        from . import gdn, gqa

        return gdn.forward, gqa.forward

    def _selected_hidden(self, hidden):
        selected = super()._selected_hidden(hidden)
        if self.prefill and self.layout.split_rows:
            return self.gather(selected)[-1:]
        return selected
