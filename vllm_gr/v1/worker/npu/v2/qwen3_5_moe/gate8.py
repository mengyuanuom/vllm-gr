# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shape-specialized 8-head gating for Qwen35 TP4. Packed gate inputs."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _gate8(GATES, A_LOG, DT, G, BETA, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    head = tl.arange(0, 8)
    offset = row[:, None] * 16 + head[None, :]
    b = tl.load(GATES + offset).to(tl.float32)
    a = tl.load(GATES + offset + 8).to(tl.float32)
    bias = tl.load(DT + head).to(tl.float32)
    log = tl.load(A_LOG + head).to(tl.float32)
    x = a + bias[None, :]
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    y = -tl.exp(log)[None, :] * softplus
    dst = row[:, None] * 8 + head[None, :]
    tl.store(G + dst, y)
    tl.store(BETA + dst, tl.sigmoid(b).to(BETA.dtype.element_ty))


def gate8(al, gates, dt):
    n = gates.shape[0]
    assert (
        n in (10240, 128)
        and gates.shape[1] == 16
        and gates.is_contiguous()
        and al.numel() == dt.numel() == 8
    )
    g = torch.empty((1, n, 8), device=gates.device, dtype=torch.float32)
    beta = torch.empty_like(g, dtype=gates.dtype)
    _gate8[(n // (256 if n == 10240 else 8),)](gates, al, dt, g, beta, 256 if n == 10240 else 8)
    return g, beta


@triton.jit
def _flat_gate(A, B, LOG, DT, G, BETA, BS: tl.constexpr):
    pos = tl.program_id(0) * BS + tl.arange(0, BS)
    a = tl.load(A + pos).to(tl.float32)
    b = tl.load(B + pos).to(tl.float32)
    log = tl.load(LOG + tl.arange(0, BS)).to(tl.float32)
    dt = tl.load(DT + tl.arange(0, BS)).to(tl.float32)
    x = a + dt
    y = -tl.exp(log) * tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    tl.store(G + pos, y)
    tl.store(BETA + pos, tl.sigmoid(b).to(BETA.dtype.element_ty))


def flat_gate(log, a, b, dt):
    n, h = a.shape
    block = 2048 if n == 10240 else 128
    assert h == 8 and n in (10240, 128) and a.is_contiguous() and b.is_contiguous()
    g = torch.empty((1, n, h), dtype=torch.float32, device=a.device)
    beta = torch.empty_like(g, dtype=b.dtype)
    _flat_gate[(n * h // block,)](a, b, log, dt, g, beta, block)
    return g, beta
