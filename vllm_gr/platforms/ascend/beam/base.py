# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Static policy for the scheduler and per-worker Beam state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from vllm_gr.v1.beam.capabilities import BeamCapabilities

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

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


class BeamStageState(Protocol):
    """Only the model knows which tensors its next forward must inherit."""

    rank: int

    def bind(self, positions: torch.Tensor, parents: torch.Tensor | None) -> Any:
        """Bind model inputs and return references needed for their lifetime."""
        ...

    def forward_hidden(
        self, model: Any, ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor: ...

    def snapshot(self) -> Any: ...

    def restore(self, history: Any) -> None: ...


@dataclass(frozen=True, slots=True)
class BeamStagePlan:
    """Model input rows and history for a single forward, without owning an ACL graph."""

    view: BeamBatchExecutionView
    ids: torch.Tensor
    parents: torch.Tensor | None
    decode_mode: str
    state: BeamStageState


class BeamModelAdapter(Protocol):
    """Prepare model-specific inputs and parent-dependent history."""

    @property
    def partition(self) -> BeamPartition | None: ...

    @property
    def returns_output(self) -> bool: ...

    def prepare_stage(
        self, config: Any, stage: BeamStageInputs
    ) -> AbstractContextManager[BeamStagePlan]: ...

    def set_parents(self, tokens: torch.Tensor, parents: torch.Tensor) -> None: ...

    def reset(self) -> None:
        """Discard model history before cache or weight replacement."""
        ...


@dataclass(frozen=True)
class AscendBeamCapabilities(BeamCapabilities):
    requires_beam_kv_allocation: bool = True
    supports_stage_projection: bool = True


class BeamAdapterSpec(Protocol):
    @property
    def capabilities(self) -> AscendBeamCapabilities: ...

    def model_load_context(self) -> Any: ...

    def matches(self, config: Any) -> bool: ...

    def create(self) -> BeamModelAdapter: ...
