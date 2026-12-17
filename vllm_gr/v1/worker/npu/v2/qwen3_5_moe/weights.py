# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Consume native vLLM TP weights without partitioning local heads twice."""

import torch


def gdn_weights(m, layout):
    tp = layout.size
    if (
        m.gqa_interleaved_layout
        or m.conv1d.bias is not None
        or m.in_proj_qkvz.weight.shape != (12288 // tp, 2048)
        or m.out_proj.weight.shape != (2048, 4096 // tp)
        or m.conv1d.weight.numel() != 8192 * 4 // tp
        or m.A_log.shape != (32 // tp,)
        or m.dt_bias.shape != (32 // tp,)
    ):
        raise ValueError("Expected native Qwen3.5 GDN TP shards")

    # Some vLLM layouts replicate the small BA projection. B and A are packed
    # separately, so a contiguous slice of the combined matrix would be wrong.
    ba = m.in_proj_ba.weight
    if getattr(m, "disable_tp_for_ba_proj", False) and ba.shape == (64, 2048):
        ba = torch.cat([layout.shard(part, 32) for part in ba.chunk(2, 0)], 0)
    if ba.shape != (64 // tp, 2048):
        raise ValueError("Unexpected Qwen3.5 GDN BA projection layout")
    return (
        m.in_proj_qkvz.weight,
        ba,
        m.conv1d.weight.view(8192 // tp, 4).T.contiguous(),
        m.A_log,
        m.dt_bias,
        m.out_proj.weight,
    )


def gqa_weights(layer, layout):
    # QKVParallelLinear already replicates KV heads when TP exceeds two.
    qkv = layer.qkv_proj.weight
    out = layer.o_proj.weight
    rows = 8192 // layout.size + 512 * max(1, 2 // layout.size)
    if qkv.shape != (rows, 2048) or out.shape != (2048, 4096 // layout.size):
        raise ValueError("Expected native Qwen3.5 GQA TP shards")
    return qkv, out
