# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 hybrid model state under the v0.34 Ascend V2 Beam protocol."""

from ..qwen3_5.adapter import Qwen35Adapter
from ..qwen3_5.layout import MOE_35B


class Qwen35MoEAdapter(Qwen35Adapter):
    """Select the projection and row owner once, before capturing any graph."""

    def __init__(self, size, sequence_parallel, *, native=False):
        self.native = native
        self.size = size
        self.sequence_parallel = sequence_parallel
        super().__init__(layout=MOE_35B)

    def _create_state(self, config):
        from .state import NativeState, ShardedState

        state_cls = NativeState if self.native else ShardedState
        return state_cls(config, self.size, self.sequence_parallel)

    @property
    def partition(self):
        return self.state.partition if self.state is not None else None

    @property
    def returns_output(self):
        if self.state is None:
            raise RuntimeError("Output ownership requires a completed Prefill")
        return self.state.rank == 0
