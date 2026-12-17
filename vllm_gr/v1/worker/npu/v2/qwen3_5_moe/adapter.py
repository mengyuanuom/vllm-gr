# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 hybrid model state under the v0.34 Ascend V2 Beam protocol."""

from ..parallel.collectives import TensorParallelContext
from ..qwen3_5.adapter import Qwen35Adapter
from ..qwen3_5.layout import MOE_35B


class Qwen35MoEAdapter(Qwen35Adapter):
    """Select the projection and row owner once, before capturing any graph."""

    def __init__(self, parallel):
        super().__init__(layout=MOE_35B)
        self.parallel = parallel

    def _create_state(self, config):
        from .state import TPState

        return TPState(config, TensorParallelContext(self.parallel))

    @property
    def partition(self):
        return self.state.partition if self.state is not None else None

    @property
    def returns_output(self):
        if self.state is None:
            raise RuntimeError("Output ownership requires a completed Prefill")
        return self.state.rank == 0
