# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam history operations shared by the Qwen3.5 attention layers."""

from contextlib import contextmanager
from functools import partial

import torch


def xattention_decode_metadata(length: int, page_size: int, step: int, device: torch.device):
    """Build a shared prefix page table for the XAttention Decode graph."""
    pages, tail = divmod(length, page_size)
    if tail:
        raise ValueError("XAttention requires a page-aligned prompt")
    return (
        torch.arange(pages, dtype=torch.int32, device=device).view(1, -1),
        torch.full((1,), length, dtype=torch.int32, device=device),
        torch.full((1,), step, dtype=torch.int32, device=device),
    )


def select_parents(state: torch.Tensor, parents: torch.Tensor) -> torch.Tensor:
    """Give siblings independent rows even when a parent occurs more than once."""
    return state.index_select(0, parents)


@contextmanager
def scoped_attention(layers, state):
    """Bind only this request's layers. Restore existing instance overrides on exit."""
    saved = []
    try:
        for layer, forward in layers:
            saved.append((layer, "forward" in vars(layer), vars(layer).get("forward")))
            layer.forward = partial(forward, layer, state)
        yield
    finally:
        for layer, had_override, previous in reversed(saved):
            if had_override:
                layer.forward = previous
            else:
                del layer.forward


def reference_decode(q, pk, pv, k, v, scale):
    # Group queries sharing each KV head. Never replicate the prefix per beam.
    kv_heads = pk.size(1)
    group, remainder = divmod(q.size(1), kv_heads)
    if remainder or not group:
        raise ValueError("Query heads must be divisible by KV heads")
    query = q.float().reshape(q.size(0), kv_heads, group, q.size(-1)).transpose(0, 1)
    prefix = torch.bmm(query.flatten(1, 2), pk.float().permute(1, 2, 0))
    prefix = prefix.view(kv_heads, q.size(0), group, -1)
    suffix = query @ k.float().permute(2, 0, 3, 1)
    weights = (torch.cat((prefix, suffix), dim=-1) * scale).softmax(dim=-1)
    wp, ws = weights.split((pk.size(0), k.size(1)), dim=-1)
    out = torch.bmm(wp.flatten(1, 2), pv.float().transpose(0, 1)).view_as(query)
    out = out + ws @ v.float().permute(2, 0, 1, 3)
    return out.transpose(0, 1).reshape_as(q).to(q.dtype)


@contextmanager
def capture_context(context, *, local_rows=None):
    """Rewind MoE dispatch between warmup and capture, including failure paths."""
    missing = object()
    index = getattr(context, "moe_layer_index", missing)
    rows = getattr(context, "max_tokens_across_pcp", missing)

    def rewind():
        if index is not missing:
            context.moe_layer_index = index

    try:
        if local_rows is not None:
            context.max_tokens_across_pcp = local_rows
        yield rewind
    finally:
        rewind()
        if local_rows is not None:
            if rows is missing:
                del context.max_tokens_across_pcp
            else:
                context.max_tokens_across_pcp = rows
