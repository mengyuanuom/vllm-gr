# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 hybrid model graphs under the v0.34 Ascend V2 Beam protocol."""

from ..qwen3_5.adapter import Qwen35Adapter
from ..qwen3_5.layout import MOE_35B


class Qwen35MoEAdapter(Qwen35Adapter):
    """Select the projection and row owner once, before capturing any graph."""

    def __init__(self, size, sequence_parallel, *, native=False):
        self.native = native
        self.size = size
        self.sequence_parallel = sequence_parallel
        super().__init__(layout=MOE_35B)

    def _create_graph(self, config):
        from .graph import NativeGraph, ShardedGraph

        graph_cls = NativeGraph if self.native else ShardedGraph
        return graph_cls(config, self.size, self.sequence_parallel)

    @property
    def partition(self):
        return self.graph.partition if self.graph is not None else None

    @property
    def returns_output(self):
        if self.graph is None:
            raise RuntimeError("Output ownership requires a completed Prefill")
        return self.graph.rank == 0
