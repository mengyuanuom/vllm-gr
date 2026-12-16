# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright contributors to the vLLM project
# Adapted from the vLLM-Ascend Gated DeltaNet implementation.
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# mypy: ignore-errors
import os

import torch
from vllm_ascend.ops.triton.fla.chunk_delta_h import (  # noqa: F401
    chunk_gated_delta_rule_fwd_h,
)
from vllm_ascend.ops.triton.fla.chunk_o import chunk_fwd_o  # noqa: F401
from vllm_ascend.ops.triton.fla.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from vllm_ascend.ops.triton.fla.cumsum import chunk_local_cumsum
from vllm_ascend.ops.triton.fla.l2norm import l2norm_fwd
from vllm_ascend.ops.triton.fla.solve_tril import solve_tril
from vllm_ascend.ops.triton.fla.utils import input_guard
from vllm_ascend.ops.triton.fla.wy_fast import recompute_w_u_fwd

FAST_H = os.getenv("Q35_FAST_H", "0") == "1"


@torch.compiler.disable
@input_guard
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    prebuilt_meta=None,
):
    """Prefill only. One unpadded sequence, token-first Q/K/V and final state."""
    q, k = l2norm_fwd(q), l2norm_fwd(k)
    scale = k.shape[-1] ** -0.5
    chunk_size = 64
    block_indices_cumsum = None if prebuilt_meta is None else prebuilt_meta.block_indices_cumsum
    cu_seqlens_host = None if prebuilt_meta is None else prebuilt_meta.cu_seqlens_host
    chunk_indices_chunk64 = None if prebuilt_meta is None else prebuilt_meta.chunk_indices_chunk64
    chunk_indices_chunk64_host = (
        None if prebuilt_meta is None else prebuilt_meta.chunk_indices_chunk64_host
    )
    chunk_indices_large_block = (
        None if prebuilt_meta is None else prebuilt_meta.chunk_indices_large_block
    )
    g = chunk_local_cumsum(
        g,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        block_indices=block_indices_cumsum,
    )
    # obtain WY representation. u is actually the new v.
    A = chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g_cumsum=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_chunk64,
        output_dtype=torch.float32,
    )
    A = solve_tril(
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices_large_block=chunk_indices_large_block,
        chunk_indices_bt=chunk_indices_chunk64,
        output_dtype=k.dtype,
    )
    g_transpose = g.transpose(1, 2).contiguous()
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g_transpose,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_chunk64,
    )

    k_ascendc = k.to(torch.bfloat16).transpose(1, 2).contiguous()
    w_ascendc = w.to(torch.bfloat16).transpose(1, 2).contiguous()
    u_ascendc = u.to(torch.bfloat16).transpose(1, 2).contiguous()
    q_ascendc = q.to(torch.bfloat16).transpose(1, 2).contiguous()

    if cu_seqlens_host is None and cu_seqlens is not None:
        cu_seqlens_host = tuple(cu_seqlens.tolist())
    if chunk_indices_chunk64_host is None and chunk_indices_chunk64 is not None:
        chunk_indices_chunk64_host = tuple(chunk_indices_chunk64.flatten().tolist())
    # Compact zero-length segments for the AscendC kernels (see
    # _compact_empty_segments).  chunk_indices_chunk64 is already compact-
    # ranked and is reused as-is; only cu_seqlens / initial_state need
    # compacting.
    if prebuilt_meta is not None and hasattr(prebuilt_meta, "keep_meta"):
        cu_seqlens_kern = (
            cu_seqlens_host
            if prebuilt_meta.cu_seqlens_kern is None
            else prebuilt_meta.cu_seqlens_kern
        )
        keep_meta = prebuilt_meta.keep_meta
        initial_state_kern = (
            initial_state[keep_meta]
            if initial_state is not None and keep_meta is not None
            else initial_state
        )
    else:
        cu_seqlens_kern, initial_state_kern = cu_seqlens_host, initial_state
        keep_meta = None
    if FAST_H and k_ascendc.shape == (1, 4, 10240, 128) and u_ascendc.shape == (1, 8, 10240, 128):
        from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd_h as fast_chunk_h

        h, v_new, final_state = fast_chunk_h(
            k_ascendc,
            w_ascendc,
            u_ascendc,
            g=g_transpose,
            initial_state=initial_state_kern,
            output_final_state=True,
            chunk_size=64,
            cu_seqlens=cu_seqlens_kern,
            chunk_indices=chunk_indices_chunk64_host,
            state_v_first=False,
        )
    else:
        state_op = torch.ops._C_ascend.chunk_gated_delta_rule_fwd_h_vllm
        h, v_new, final_state = state_op(
            k_ascendc,
            w_ascendc,
            u_ascendc,
            g=g_transpose,
            gk=None,
            initial_state=initial_state_kern,
            output_final_state=True,
            chunk_size=64,
            save_new_value=True,
            cu_seqlens=cu_seqlens_kern,
            chunk_indices=chunk_indices_chunk64_host,
            use_exp2=False,
            transpose_state_layout=False,
        )
    if keep_meta is not None:
        # Scatter the compacted final_state back to the original [N, H, K, V]
        # layout the PCP state recursion expects; empty segments keep their
        # initial state.
        _fs_full = initial_state.clone()
        _fs_full[keep_meta] = final_state
        final_state = _fs_full

    o_ascendc = torch.ops._C_ascend.chunk_fwd_o_vllm(
        q_ascendc,
        k_ascendc,
        v_new,
        h,
        scale,
        g=g_transpose,
        g_gamma=None,
        cu_seqlens=cu_seqlens_host,
        chunk_indices=chunk_indices_chunk64_host,
        chunk_size=64,
        transpose_state_layout=False,
    )

    o = o_ascendc.to(torch.bfloat16).transpose(1, 2).contiguous()
    return o.to(q.dtype), final_state
