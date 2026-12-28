# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# SPDX-FileCopyrightText: Copyright (c) 2025 Huawei Technologies Co., Ltd.
"""Ascend SIMD QKV split, Q/K RMSNorm and full NeoX RoPE.

Adapted from vLLM-Ascend v0.30.0rc2, Apache-2.0:
vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_rope.py.
Only the Qwen3 no-norm-bias, full-head-128 path is used. The norm intermediate
and outputs retain the input scalar type (BF16 or FP16).
"""

from dataclasses import dataclass
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import (
    extract_slice,
    get_element,
    insert_slice,
)

from vllm_gr.platforms.npu.soc import (
    ASCEND_950_SOC,
    get_vector_core_count,
    is_a2_soc,
    needs_qkv_rsqrt_refinement,
)


@triton.jit
def _split_heads(
    x, TILE: tl.constexpr, Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr
):
    q = extract_slice(x, offsets=(0, 0, 0), sizes=(TILE, Q_HEADS, DIM), strides=(1, 1, 1))
    k = extract_slice(x, offsets=(0, Q_HEADS, 0), sizes=(TILE, KV_HEADS, DIM), strides=(1, 1, 1))
    return q, k


@triton.jit
def _store_rows(out_ptr, x, rows, valid, TILE: tl.constexpr, WIDTH: tl.constexpr):
    cols = tl.arange(0, WIDTH)
    tl.store(
        out_ptr + rows[:, None] * WIDTH + cols[None, :],
        x.reshape(TILE, WIDTH),
        mask=valid[:, None] & (cols[None, :] < WIDTH),
    )


@triton.jit
def _rotate_store(
    out_ptr,
    x,
    rows,
    valid,
    cos,
    sin,
    TILE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    STORE_HALVES: tl.constexpr,
    k_ptr=None,
    KV_HEADS: tl.constexpr = 0,
):
    HALF: tl.constexpr = DIM // 2
    WIDTH: tl.constexpr = HEADS * DIM
    left = extract_slice(x, offsets=(0, 0, 0), sizes=(TILE, HEADS, HALF), strides=(1, 1, 1))
    right = extract_slice(x, offsets=(0, 0, HALF), sizes=(TILE, HEADS, HALF), strides=(1, 1, 1))
    lo = (left * cos - right * sin).to(x.dtype)
    hi = (right * cos + left * sin).to(x.dtype)
    if STORE_HALVES:
        # Avoid a full-width temporary for the wider query projection.
        heads = tl.arange(0, HEADS)
        cols = tl.arange(0, HALF)
        offsets = rows[:, None, None] * WIDTH + heads[None, :, None] * DIM + cols[None, None, :]
        mask = valid[:, None, None]
        tl.store(out_ptr + offsets, lo, mask=mask)
        tl.store(out_ptr + offsets + HALF, hi, mask=mask)
    else:
        rotated = tl.zeros((TILE, HEADS, DIM), dtype=x.dtype)
        rotated = insert_slice(
            rotated, lo, offsets=(0, 0, 0), sizes=(TILE, HEADS, HALF), strides=(1, 1, 1)
        )
        rotated = insert_slice(
            rotated, hi, offsets=(0, 0, HALF), sizes=(TILE, HEADS, HALF), strides=(1, 1, 1)
        )
        if KV_HEADS:
            Q_HEADS: tl.constexpr = HEADS - KV_HEADS
            q, k = _split_heads(rotated, TILE, Q_HEADS, KV_HEADS, DIM)
            _store_rows(out_ptr, q, rows, valid, TILE, Q_HEADS * DIM)
            _store_rows(k_ptr, k, rows, valid, TILE, KV_HEADS * DIM)
        else:
            _store_rows(out_ptr, rotated, rows, valid, TILE, WIDTH)


@triton.jit
def _copy_v(
    input_ptr,
    v_ptr,
    rows,
    valid,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    TOTAL_SIZE: tl.constexpr,
):
    cols = tl.arange(0, KV_SIZE)
    mask = valid[:, None] & (cols[None, :] < KV_SIZE)
    values = tl.load(
        input_ptr + rows[:, None] * TOTAL_SIZE + Q_SIZE + KV_SIZE + cols[None, :],
        mask=mask,
        other=0,
    )
    tl.store(v_ptr + rows[:, None] * KV_SIZE + cols[None, :], values, mask=mask)


# Specializing a single token can unroll the wide projection past the UB limit.
@triton.jit(do_not_specialize=["num_tokens"])
def _split_qkv_norm_rope(
    input_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    q_weight_ptr,
    k_weight_ptr,
    positions_ptr,
    cache_ptr,
    num_tokens,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    TOTAL_SIZE: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    EPS: tl.constexpr,
    CORES: tl.constexpr,
    ROW_TILE: tl.constexpr,
    V_ROW_TILE: tl.constexpr,
    REFINE_RSQRT: tl.constexpr,
    TILED: tl.constexpr,
    DIRECT_POSITION: tl.constexpr,
    JOINT_ROPE: tl.constexpr,
    GROUPED: tl.constexpr,
):
    pid = tl.program_id(0)
    scalar_dtype: tl.constexpr = input_ptr.dtype.element_ty
    if GROUPED:
        # Keep consecutive tiles on one vector core. Bound the last program
        # by the actual tile count so every position lookup has a valid row.
        base = 0
        last_row = num_tokens
        num_blocks = tl.cdiv(num_tokens, ROW_TILE)
        count = tl.cdiv(num_blocks, CORES)
        start = pid * count
        stop = tl.minimum(start + count, num_blocks)
    else:
        rows_per_core = ROW_TILE if TILED else tl.cdiv(num_tokens, CORES)
        base = pid * rows_per_core
        last_row = num_tokens if TILED else min(base + rows_per_core, num_tokens)
        start = 0
        stop = 1 if TILED else tl.cdiv(rows_per_core, ROW_TILE)
    qk_cols = tl.arange(0, Q_SIZE + KV_SIZE)
    rotary_cols = tl.arange(0, HEAD_DIM)
    q_weight = tl.load(q_weight_ptr + rotary_cols)
    k_weight = tl.load(k_weight_ptr + rotary_cols)
    if JOINT_ROPE:
        heads = tl.arange(0, Q_HEADS + KV_HEADS)
        weights = tl.where(heads[:, None] < Q_HEADS, q_weight[None, :], k_weight[None, :])

    for block in tl.range(start, stop):
        first_row = base + block * ROW_TILE
        rows = first_row + tl.arange(0, ROW_TILE)
        valid = rows < last_row
        qk = tl.load(
            input_ptr + rows[:, None] * TOTAL_SIZE + qk_cols[None, :],
            mask=valid[:, None] & (qk_cols[None, :] < Q_SIZE + KV_SIZE),
            other=0,
        )
        if TILED:
            if JOINT_ROPE:
                qk = qk.reshape(ROW_TILE * (Q_HEADS + KV_HEADS), HEAD_DIM)
            else:
                qk = qk.reshape(ROW_TILE, Q_HEADS + KV_HEADS, HEAD_DIM)
            # Beam siblings often share one position. Load it once and replace
            # only rows whose position differs, including mixed prefill tiles.
            first_pos = tl.load(positions_ptr + first_row)
            first = tl.load(cache_ptr + first_pos * HEAD_DIM + rotary_cols)
            cache = tl.broadcast_to(first[None, :], (ROW_TILE, HEAD_DIM))
            for i in tl.static_range(1, ROW_TILE):
                pos = tl.load(positions_ptr + tl.minimum(first_row + i, num_tokens - 1))
                if pos != first_pos:
                    row = tl.load(cache_ptr + pos * HEAD_DIM + rotary_cols)
                    cache = insert_slice(
                        cache,
                        row.reshape(1, HEAD_DIM),
                        offsets=(i, 0),
                        sizes=(1, HEAD_DIM),
                        strides=(1, 1),
                    )
        elif DIRECT_POSITION:
            # A wide projection fits one row per iteration. Clamp inactive
            # cores to the last valid position, just as for partial tiles.
            qk = qk.reshape(Q_HEADS + KV_HEADS, HEAD_DIM)
            pos = tl.load(positions_ptr + tl.minimum(first_row, num_tokens - 1))
            cache = tl.load(cache_ptr + pos * HEAD_DIM + rotary_cols)
        else:
            qk = qk.reshape(ROW_TILE * (Q_HEADS + KV_HEADS), HEAD_DIM)
            positions = tl.load(positions_ptr + rows, mask=valid, other=0)
            cache = tl.zeros((ROW_TILE, HEAD_DIM), dtype=scalar_dtype)
            for i in tl.range(ROW_TILE):
                position = get_element(positions, (i,))
                row = tl.load(cache_ptr + position * HEAD_DIM + rotary_cols)
                cache = insert_slice(
                    cache,
                    row.reshape(1, HEAD_DIM),
                    offsets=(i, 0),
                    sizes=(1, HEAD_DIM),
                    strides=(1, 1),
                )
        cache = cache.reshape(ROW_TILE, 1, HEAD_DIM)
        # Native FP16 mRoPE multiplies and adds in FP32 after the RMSNorm
        # result has been rounded to FP16. Promote the shared coefficients
        # so neither product rounds before the rotation is complete.
        if scalar_dtype == tl.float16:
            cache = cache.to(tl.float32)
        cos = extract_slice(cache, offsets=(0, 0, 0), sizes=(ROW_TILE, 1, HALF), strides=(1, 1, 1))
        sin = extract_slice(
            cache, offsets=(0, 0, HALF), sizes=(ROW_TILE, 1, HALF), strides=(1, 1, 1)
        )

        # Reduce each head in FP32 and round the weighted norm before RoPE.
        qk_fp32 = qk.to(tl.float32)
        mean_eps = tl.sum(qk_fp32 * qk_fp32, axis=-1) / HEAD_DIM + EPS
        if REFINE_RSQRT:
            # Match native Ascend 950 RMSNorm before rounding to the model dtype.
            # Include the product's rounding error in the Newton correction.
            estimate = tl.rsqrt(mean_eps)
            product = mean_eps * estimate
            product_error = tl.fma(-mean_eps, estimate, product)
            one = tl.full(mean_eps.shape, 1.0, tl.float32)
            residual = tl.fma(-product, estimate, one)
            residual = tl.fma(product_error, estimate, residual)
            inv_rms = tl.fma(0.5 * estimate, residual, estimate)
        else:
            inv_rms = 1.0 / tl.sqrt(mean_eps)
        normalized = (qk_fp32 * tl.expand_dims(inv_rms, -1)).reshape(
            ROW_TILE, Q_HEADS + KV_HEADS, HEAD_DIM
        )
        if JOINT_ROPE:
            # Apply the two norm weights by head and rotate Q/K together on A2.
            # Split only at writeback so both projections share the RoPE work.
            weighted = (normalized * weights[None, :, :]).to(scalar_dtype)
            _rotate_store(
                q_ptr,
                weighted,
                rows,
                valid,
                cos,
                sin,
                ROW_TILE,
                Q_HEADS + KV_HEADS,
                HEAD_DIM,
                False,
                k_ptr,
                KV_HEADS,
            )
        else:
            q, k = _split_heads(normalized, ROW_TILE, Q_HEADS, KV_HEADS, HEAD_DIM)
            q = (q * q_weight).to(scalar_dtype)
            _rotate_store(q_ptr, q, rows, valid, cos, sin, ROW_TILE, Q_HEADS, HEAD_DIM, TILED)
            k = (k * k_weight).to(scalar_dtype)
            _rotate_store(k_ptr, k, rows, valid, cos, sin, ROW_TILE, KV_HEADS, HEAD_DIM, False)

        if GROUPED:
            _copy_v(input_ptr, v_ptr, rows, valid, Q_SIZE, KV_SIZE, TOTAL_SIZE)

    if not GROUPED:
        v_rows = base + tl.arange(0, V_ROW_TILE)
        v_iterations = 1 if TILED else tl.cdiv(rows_per_core, V_ROW_TILE)
        for _ in tl.range(v_iterations):
            _copy_v(input_ptr, v_ptr, v_rows, v_rows < last_row, Q_SIZE, KV_SIZE, TOTAL_SIZE)
            v_rows += V_ROW_TILE


@lru_cache(maxsize=None)
def _kernel_config(device_index: int) -> tuple[int, int]:
    return get_vector_core_count(device_index), torch.npu.get_soc_version()


@dataclass(frozen=True, slots=True)
class _Ascend950Tiling:
    """Select the number of token rows per Ascend 950 QKV program."""

    # Budgets for individual input and FP32 norm tiles, not total UB capacity.
    qkv_tile_bytes: int = 48 * 1024
    norm_tile_bytes: int = 72 * 1024
    max_tile_rows: int = 8

    # Narrow projections can trade parallelism for fewer short programs.
    short_rows_per_core: int = 2
    short_min_capacity: int = 6
    short_core_fraction: tuple[int, int] = (2, 3)

    # Each extra row unrolls a position lookup. Limit tile height for shorter waves.
    medium_tile_rows: int = 4
    long_rows_per_core: int = 24

    def tile_rows(self, tokens: int, cores: int, q_size: int, kv_size: int, fallback: int) -> int:
        # BF16 and FP16 inputs have the same element size.
        input_rows = self.qkv_tile_bytes // (torch.bfloat16.itemsize * (q_size + 2 * kv_size))
        norm_rows = self.norm_tile_bytes // (torch.float32.itemsize * (q_size + kv_size))
        capacity = min(input_rows, norm_rows, self.max_tile_rows)
        if not capacity:
            return 0

        rows_per_core = triton.cdiv(tokens, cores)
        if rows_per_core <= capacity:
            if rows_per_core <= self.short_rows_per_core and capacity >= self.short_min_capacity:
                numerator, denominator = self.short_core_fraction
                return triton.cdiv(tokens * denominator, cores * numerator)
            return rows_per_core

        # Balance the last wave without increasing the number of waves.
        limit = capacity
        # Keep the full budget for narrow projections when the original loop fits more rows.
        if rows_per_core < self.long_rows_per_core and fallback <= capacity:
            limit = min(limit, self.medium_tile_rows)
        waves = triton.cdiv(rows_per_core, limit)
        return triton.cdiv(rows_per_core, waves)


@dataclass(frozen=True, slots=True)
class _AscendA2Tiling:
    """Bound the combined Q/K rotation and full-width stores on A2."""

    # Separate budgets for the input and FP32 normalization tiles.
    qkv_tile_bytes: int = 32 * 1024
    norm_tile_bytes: int = 48 * 1024
    max_tile_rows: int = 4
    multi_wave_rows: int = 3
    narrow_tile_rows: int = 8
    short_tile_rows: int = 2
    short_group_waves: tuple[int, int] = (5, 8)
    long_group_waves: int = 32

    def tile_rows(self, tokens: int, cores: int, q_size: int, kv_size: int, fallback: int) -> int:
        input_bytes = torch.bfloat16.itemsize * (q_size + 2 * kv_size)
        norm_bytes = torch.float32.itemsize * (q_size + kv_size)
        capacity = min(self.qkv_tile_bytes // input_bytes, self.norm_tile_bytes // norm_bytes)
        rows_per_core = triton.cdiv(tokens, cores)
        if not capacity:
            return 0

        if capacity < self.max_tile_rows:
            # Wider projections leave less space for the combined rotation.
            # Use two rows only when both tiles have headroom after loading them.
            if (
                self.short_tile_rows * input_bytes < self.qkv_tile_bytes
                and self.short_tile_rows * norm_bytes < self.norm_tile_bytes
            ):
                return min(rows_per_core, self.short_tile_rows)
            return 1

        if fallback > self.max_tile_rows:
            # Limit position lookups and leave half of each budget for temporaries.
            return min(rows_per_core, capacity // 2, self.narrow_tile_rows)

        if rows_per_core <= self.max_tile_rows:
            return rows_per_core

        # Smaller reductions do not consistently offset the extra programs.
        # Only reconsider the tile when four FP32 rows fill the norm budget.
        if self.max_tile_rows * norm_bytes < self.norm_tile_bytes:
            return self.multi_wave_rows

        # Estimate one row of setup work per wave. Only shrink the tile if
        # the final two-row wave uses at least three quarters of its slots.
        short, large = self.short_tile_rows, self.multi_wave_rows
        short_waves = triton.cdiv(rows_per_core, short)
        large_waves = triton.cdiv(rows_per_core, large)
        unused = short_waves * short * cores - tokens
        if unused <= short * cores // 4 and short_waves * (short + 1) <= large_waves * (large + 1):
            return short
        return large

    def tiles_per_program(
        self, tokens: int, cores: int, q_size: int, kv_size: int, tile: int
    ) -> int:
        """Group adjacent two-row tiles only for the tested full-budget GQA layout."""
        norm_bytes = torch.float32.itemsize * (q_size + kv_size)
        if (
            tile != self.multi_wave_rows
            or q_size != 2 * kv_size
            or self.max_tile_rows * norm_bytes != self.norm_tile_bytes
        ):
            return 1

        waves = triton.cdiv(tokens, cores * tile)
        group = triton.cdiv(tokens, cores * self.short_tile_rows)
        saved_rows = waves * tile - group * self.short_tile_rows
        if waves >= self.long_group_waves:
            # Long inputs amortize the loop setup. Avoid adding padding.
            return group if saved_rows >= 0 else 1

        # On short inputs the loop only pays off for a partially filled wave.
        # A very short tail is cheaper as a separate masked tile.
        tail = tokens - (waves - 1) * cores * tile
        lower, upper = self.short_group_waves
        if lower <= waves <= upper and saved_rows == 1 and 4 * tail >= cores * tile:
            return group
        return 1


_ASCEND_A2_TILING = _AscendA2Tiling()
_ASCEND_950_TILING = _Ascend950Tiling()


def _tile_rows(soc: int, tokens: int, cores: int, q_size: int, kv_size: int, fallback: int) -> int:
    """Return rows per tile, or zero to keep the original per-core loop."""
    if tokens == 0:
        return 0
    if soc == ASCEND_950_SOC:
        return _ASCEND_950_TILING.tile_rows(tokens, cores, q_size, kv_size, fallback)
    if is_a2_soc(soc):
        return _ASCEND_A2_TILING.tile_rows(tokens, cores, q_size, kv_size, fallback)
    return 0


def fused_qkv_rmsnorm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    head_dim = 128
    tokens = qkv.shape[0]
    total_size = q_size + 2 * kv_size
    # Layout preconditions are also required by the FX replacement.
    assert qkv.ndim == 2 and qkv.shape[1] == total_size and qkv.is_contiguous()
    assert q_size % head_dim == 0 and kv_size % head_dim == 0 and q_size > 0 and kv_size > 0
    assert qkv.dtype in (torch.bfloat16, torch.float16)
    assert q_weight.shape == k_weight.shape == (head_dim,)
    assert q_weight.dtype == k_weight.dtype == cos_sin_cache.dtype == qkv.dtype
    assert cos_sin_cache.ndim == 2 and cos_sin_cache.shape[1] == head_dim
    assert positions.shape == (tokens,) and positions.dtype == torch.int64
    assert q_weight.is_contiguous() and k_weight.is_contiguous()
    assert cos_sin_cache.is_contiguous() and positions.is_contiguous()

    q = qkv.new_empty((tokens, q_size))
    k = qkv.new_empty((tokens, kv_size))
    v = qkv.new_empty((tokens, kv_size))
    if tokens == 0:
        return q, k, v
    cores, soc = _kernel_config(
        qkv.device.index if qkv.device.index is not None else torch.npu.current_device()
    )
    q_heads, kv_heads = q_size // head_dim, kv_size // head_dim
    # Preserve the original conservative A2 SIMD tile budget.
    ub_size = 87040
    factor = 5 * q_size + 3 * kv_size + head_dim * 2 + q_heads * head_dim // 2
    row_tile = max(1, ub_size // qkv.element_size() // factor)
    v_row_tile = max(1, ub_size // qkv.element_size() // (kv_size + 1))
    tile = _tile_rows(soc, tokens, cores, q_size, kv_size, row_tile)
    group = 1
    if tile and is_a2_soc(soc):
        group = _ASCEND_A2_TILING.tiles_per_program(tokens, cores, q_size, kv_size, tile)
        if group > 1:
            tile = _ASCEND_A2_TILING.short_tile_rows
    grid = triton.cdiv(tokens, tile * group) if tile else cores
    _split_qkv_norm_rope[(grid, 1, 1)](
        qkv,
        q,
        k,
        v,
        q_weight,
        k_weight,
        positions,
        cos_sin_cache,
        tokens,
        q_size,
        kv_size,
        total_size,
        q_heads,
        kv_heads,
        head_dim,
        head_dim // 2,
        eps,
        cores,
        tile or row_tile,
        tile or v_row_tile,
        needs_qkv_rsqrt_refinement(soc),
        bool(tile),
        soc == ASCEND_950_SOC and not tile and row_tile == 1,
        bool(tile) and is_a2_soc(soc),
        group > 1,
    )
    return q, k, v
