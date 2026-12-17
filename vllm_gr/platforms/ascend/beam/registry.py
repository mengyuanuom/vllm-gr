# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve the same immutable policy on the scheduler and worker."""

from typing import Any

from .base import BeamAdapterSpec
from .qwen3_5 import Qwen35DenseSpec
from .qwen3_5_moe import Qwen35MoESpec

_DENSE = Qwen35DenseSpec()


def resolve_beam_adapter(config: Any) -> BeamAdapterSpec | None:
    """Resolve only explicitly enabled model adapters."""
    if _DENSE.matches(config):
        return _DENSE
    return Qwen35MoESpec.resolve(config)
