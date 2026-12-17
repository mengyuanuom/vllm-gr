# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 hybrid model state under the v0.34 Ascend V2 Beam protocol."""

import os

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

        tp = TensorParallelContext(
            self.parallel,
            fuse_gather=os.getenv("Q35_AG", "0") == "1",
            fuse_scatter=os.getenv("Q35_RS", "0") == "1",
            comm_mode=os.getenv("Q35_COMM_MODE", "ai_cpu"),
        )
        return TPState(config, tp, pack_decode=os.getenv("Q35_PACK_DECODE") == "1")

    @property
    def partition(self):
        return self.state.partition if self.state is not None else None

    @property
    def returns_output(self):
        if self.state is None:
            raise RuntimeError("Output ownership requires a completed Prefill")
        return self.state.rank == 0
