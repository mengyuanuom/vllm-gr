# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend Beam limits checked before allocation or dispatch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm_gr.config import GRConfig, resolve_candidate_width

if TYPE_CHECKING:
    from vllm.config import VllmConfig

NPU_UNCONSTRAINED_MAX_GENERATED_TOKENS = 6


def validate_qwen35_state_dtypes(config: VllmConfig) -> None:
    """Check native vLLM state dtypes before allocating Beam-owned GDN state."""
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    if config.model_config.dtype != torch.bfloat16:
        raise ValueError("Qwen3.5 MoE Beam requires BF16 execution")
    cache = config.cache_config
    # vLLM resolves the checkpoint's mamba_ssm_dtype before platform admission.
    conv, recurrent = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        config.model_config.dtype, cache.mamba_cache_dtype, cache.mamba_ssm_cache_dtype
    )
    if conv != torch.bfloat16 or recurrent != torch.bfloat16:
        raise ValueError(
            f"Qwen3.5 Beam requires BF16 convolution and recurrent state, got {conv} and "
            f"{recurrent}. Set mamba_cache_dtype='bfloat16' and mamba_ssm_cache_dtype='bfloat16'."
        )


def validate_unconstrained_steps(gr: GRConfig, max_tokens: int = 0) -> None:
    if max(gr.beam_max_decode_steps, max_tokens) > NPU_UNCONSTRAINED_MAX_GENERATED_TOKENS:
        raise ValueError(
            "NPU unconstrained beam_search supports "
            f"1..{NPU_UNCONSTRAINED_MAX_GENERATED_TOKENS} generated tokens"
        )


def candidate_capacity(gr: GRConfig) -> int:
    """The number of columns allocated for each Beam row."""
    assert gr.beam_max_width is not None
    return max(gr.beam_max_width, resolve_candidate_width(gr))
