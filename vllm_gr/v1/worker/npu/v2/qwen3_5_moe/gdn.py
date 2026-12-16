# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
import os

import torch
from torch.nn.functional import linear
from vllm_ascend.attention.gdn import (
    PAD_SLOT_ID,
    DeviceOperator,
    causal_conv1d_fn,
    causal_conv1d_update,
    l2norm_fwd,
    recurrent_gated_delta_rule,
)

from ..parallel.collectives import output_project, project
from .gate8 import flat_gate, gate8
from .local_chunk import chunk_gated_delta_rule
from .weights import gdn_weights

FAST_GATE = os.getenv("Q35_GATE8", "0")


def forward(self, st, hidden_states, output=None):
    name = self.prefix
    cache = st.shards.setdefault(name, {})
    st.seen.add(name)
    if "_tp_weights" not in cache:
        cache["_tp_weights"] = gdn_weights(self, st.layout)
    wq, wb, wc, al, dt, wo = cache["_tp_weights"]
    if not st.prefill and os.getenv("Q35_PACK_DECODE") == "1":
        if "_packed_qkvzba" not in cache:
            cache["_packed_qkvzba"] = torch.cat((wq, wb), 0)
        packed, x = project(st, hidden_states, cache["_packed_qkvzba"], True)
        qkvz, gates = packed.split([wq.shape[0], wb.shape[0]], -1)
    else:
        qkvz, x = project(st, hidden_states, wq, True)
        gates = linear(x, wb)
    n = x.shape[0]
    if n != st.total_rows:
        raise RuntimeError("GDN input does not contain all token rows")
    _, value_heads = st.layout.head_slice(32)
    k_width = 2048 // st.size
    v_width = value_heads * 128
    conv_width = 2 * k_width + v_width
    qkv, z = qkvz.split([conv_width, v_width], -1)
    if value_heads == 8 and FAST_GATE == "flat" and n in (10240, 128):
        if "_flat_constants" not in cache:
            cache["_flat_constants"] = (al.repeat(256), dt.repeat(256))
        la, da = cache["_flat_constants"]
        b, a = gates.chunk(2, -1)
        g, beta = flat_gate(la, a.contiguous(), b.contiguous(), da)
    elif value_heads == 8 and FAST_GATE == "1" and n in (10240, 128):
        g, beta = gate8(al, gates, dt)
    else:
        b, a = gates.chunk(2, -1)
        g, beta = DeviceOperator.fused_gdn_gating(al, a.contiguous(), b.contiguous(), dt)
    qkv = qkv.contiguous()
    if st.prefill:
        conv = x.new_zeros((1, 3, conv_width))
        state = x.new_zeros((1, value_heads, 128, 128), dtype=self.kv_cache[1].dtype)
    else:
        conv, state = (v.index_select(0, st.all_parents) for v in st.gdn[name])
    if st.prefill:
        y = causal_conv1d_fn(
            qkv,
            wc,
            None,
            conv_states=conv,
            query_start_loc=st.query_start,
            cache_indices=st.static_slot,
            has_initial_state=st.no_initial_state,
            activation="silu",
            pad_slot_id=PAD_SLOT_ID,
            null_block_id=-1,
        )
    else:
        y = causal_conv1d_update(
            qkv,
            conv,
            wc,
            bias=None,
            activation="silu",
            conv_state_indices=st.slots,
            query_start_loc=st.query_start,
            max_query_len=1,
            null_block_id=-1,
            out=torch.empty_like(qkv),
        )
    q, k, v = [
        u.reshape(1, n, -1, 128).contiguous() for u in y.split([k_width, k_width, v_width], -1)
    ]
    if st.prefill:
        o, h = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=state,
            cu_seqlens=st.query_start,
            prebuilt_meta=st.prefill_chunk,
        )
        state = h.transpose(-1, -2).contiguous().to(state.dtype)
    else:
        o = recurrent_gated_delta_rule(
            l2norm_fwd(q).squeeze(0),
            l2norm_fwd(k).squeeze(0),
            v.squeeze(0),
            state,
            g=g.squeeze(0),
            beta=beta.squeeze(0),
            scale=128**-0.5,
            actual_seq_lengths=st.decode_lengths,
            ssm_state_indices=st.slots,
        )
    if not st.is_last:
        st.gdn[name] = (conv, state)
    norm = self.norm(o.reshape(-1, 128), z.reshape(-1, 128)).reshape(n, v_width)
    if output is None:
        output = torch.empty_like(hidden_states)
    output_project(st, norm, wo, output)
    return output
