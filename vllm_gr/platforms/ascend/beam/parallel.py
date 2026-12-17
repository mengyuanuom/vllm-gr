# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Immutable MoE placement for the Ascend Beam scheduler and NPU workers."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class MoEParallelPolicy:
    """Select exactly one owner for token sharding and expert communication."""

    tp_size: int
    sequence_parallel: bool
    native: bool

    @property
    def replicated_experts(self) -> bool:
        return self.tp_size > 1 and not self.native

    @property
    def local_input_rows(self) -> bool:
        # Native FlashComm splits inside the decoder. Splitting at both
        # boundaries would drop rows and change the parent beam numbering.
        return self.replicated_experts and self.sequence_parallel

    @property
    def native_sp(self) -> bool:
        return self.tp_size > 1 and self.native and self.sequence_parallel

    @property
    def ep_size(self) -> int:
        # Ascend 0.34 requires EP for native MoE sequence parallelism.
        return self.tp_size if self.native_sp else 1

    def matches(self, pc: Any) -> bool:
        return (
            getattr(pc, "prefill_context_parallel_size", 1) == 1
            and getattr(pc, "tensor_parallel_size", None) == self.tp_size
            and getattr(pc, "world_size", self.tp_size) == self.tp_size
            and getattr(pc, "enable_expert_parallel", False) == (self.ep_size > 1)
        )
