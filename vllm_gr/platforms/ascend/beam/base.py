# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Static policy for the scheduler and per-worker Beam state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from vllm_gr.v1.beam.capabilities import BeamCapabilities

if TYPE_CHECKING:
    import torch

    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
    from vllm_gr.v1.worker.npu.v2.parallel.partition import BeamPartition


@dataclass(frozen=True, slots=True)
class BeamStageInputs:
    """Borrowed device inputs. The worker owns dispatch, sampling and Beam state."""

    view: BeamBatchExecutionView
    input_ids: torch.Tensor
    positions: torch.Tensor
    is_last: bool
    constrained: bool


class BeamModelAdapter(Protocol):
    """An adapter owns its stage forward and parent-dependent history."""

    @property
    def partition(self) -> BeamPartition | None: ...

    @property
    def returns_output(self) -> bool: ...

    def forward_stage(self, model: Any, config: Any, stage: BeamStageInputs) -> torch.Tensor:
        """Return local hidden rows to be projected by the worker."""
        ...

    def set_parents(self, tokens: torch.Tensor, parents: torch.Tensor) -> None: ...

    def reset(self) -> None:
        """Discard captured graphs and references before cache or weight replacement."""
        ...


@dataclass(frozen=True)
class AscendBeamCapabilities(BeamCapabilities):
    requires_beam_kv_allocation: bool = True
    manages_own_graph: bool = False
    supports_stage_projection: bool = True


class BeamAdapterSpec(Protocol):
    @property
    def capabilities(self) -> AscendBeamCapabilities: ...

    def model_load_context(self) -> Any: ...

    def cache_context(self, runner: Any) -> Any: ...

    def matches(self, config: Any) -> bool: ...

    def create(self) -> BeamModelAdapter: ...
