# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Static policy for the scheduler and per-worker Beam state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from vllm_gr.v1.beam.capabilities import BeamCapabilities


class BeamModelAdapter(Protocol):
    """An adapter owns its stage forward and parent-dependent history."""

    @property
    def partition(self) -> Any | None: ...

    @property
    def returns_output(self) -> bool: ...

    def forward_stage(self, execution: Any, frame: Any, metadata: Any, view: Any) -> Any: ...

    def set_parents(self, tokens: Any, parents: Any) -> None: ...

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
