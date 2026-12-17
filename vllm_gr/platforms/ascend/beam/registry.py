# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve the same immutable policy on the scheduler and worker."""

from typing import Any

from .base import BeamAdapterSpec
from .qwen3_5 import Qwen35DenseSpec
from .qwen3_5_moe import Qwen35MoESpec

_SPECS: tuple[BeamAdapterSpec, ...] = (
    Qwen35DenseSpec(),
    *(Qwen35MoESpec(n, sp, native=True) for n in (2, 4, 8) for sp in (False, True)),
    *(Qwen35MoESpec(n, sp) for n in (1, 2, 4, 8) for sp in (False, True)),
)


def resolve_beam_adapter(config: Any) -> BeamAdapterSpec | None:
    """Only explicit opt-ins may divert the native Beam path."""
    return next((spec for spec in _SPECS if spec.matches(config)), None)
