# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shard packed GDN and gated attention weights before projection."""

import torch


def gdn_weights(m, layout):
    def shard(x, sizes, heads):
        # Split packed projections first: contiguous chunks of QKVZ would mix heads.
        parts = x.split(sizes, 0)
        return torch.cat([layout.shard(y, h) for y, h in zip(parts, heads, strict=True)], 0)

    if (
        m.gqa_interleaved_layout
        or m.conv1d.bias is not None
        or m.in_proj_qkvz.weight.shape != (12288, 2048)
        or m.in_proj_ba.weight.shape != (64, 2048)
        or m.out_proj.weight.shape != (2048, 4096)
    ):
        raise ValueError("Expected non-interleaved Qwen3.5 MoE GDN projections")
    return (
        shard(m.in_proj_qkvz.weight, [2048, 2048, 4096, 4096], [16, 16, 32, 32]),
        shard(m.in_proj_ba.weight, [32, 32], [32, 32]),
        shard(m.conv1d.weight.view(8192, 4), [2048, 2048, 4096], [16, 16, 32]).T.contiguous(),
        layout.shard(m.A_log, 32),
        layout.shard(m.dt_bias, 32),
        layout.shard(m.out_proj.weight, 32, axis=1),
    )


def gqa_weights(layer, layout):
    q, k, v = layer.qkv_proj.weight.split([8192, 512, 512], 0)
    return (
        torch.cat([layout.shard(q, 16), layout.shard(k, 2), layout.shard(v, 2)], 0),
        layout.shard(layer.o_proj.weight, 16, axis=1),
    )
