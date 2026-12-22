# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 BF16 causal convolution with native CANN operators."""

import torch


def four_tap(
    x: torch.Tensor,
    weight: torch.Tensor,
    past: torch.Tensor,
    *,
    prefill: bool,
    own_history: bool = False,
):
    """Run SiLU depthwise convolution with a cold prompt or one token per beam.

    The default keeps the input history unchanged. Set own_history only
    when the caller transfers ownership of a fresh, private history.
    """
    from cann_ops_transformer.ops import causal_conv1d_fn, causal_conv1d_update

    if x.ndim != 2 or past.ndim != 3:
        raise ValueError("Expected flattened QKV rows and a [batch, 3, channels] history")
    rows, channels = x.shape
    batch = past.shape[0]
    if batch < 1 or rows < 1 or past.shape[1:] != (3, channels) or weight.shape != (4, channels):
        raise ValueError("Invalid Qwen3.5 four-tap convolution geometry")
    if x.dtype != torch.bfloat16 or past.dtype != x.dtype:
        raise TypeError("Qwen3.5 CANN convolution requires BF16 activations and history")
    if weight.device != x.device or past.device != x.device:
        raise ValueError("QKV, convolution weights and history must reside on the same device")

    kernel = weight.to(dtype=x.dtype).contiguous()
    state = past.contiguous() if own_history else past.clone(memory_format=torch.contiguous_format)
    if not prefill:
        if rows != batch:
            raise ValueError("Decode requires one token per beam")
        # The update operator accepts 2D inputs only for speculative decoding.
        y = causal_conv1d_update(
            x.contiguous().view(batch, 1, channels),
            state,
            kernel,
            activation="silu",
            max_query_len=1,
            null_block_id=-1,
        )
    else:
        if batch != 1:
            raise ValueError("Qwen3.5 Beam prefill requires one complete prompt")
        # Device-side creation avoids a host-to-device copy during ACL capture.
        starts = torch.arange(2, device=x.device, dtype=torch.int32) * rows
        y = causal_conv1d_fn(
            x.contiguous(),
            kernel,
            None,
            state,
            starts,
            activation="silu",
            null_block_id=-1,
        )
    return y.reshape_as(x), state
