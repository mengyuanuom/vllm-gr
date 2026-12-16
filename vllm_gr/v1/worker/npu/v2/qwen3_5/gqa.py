# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Gated GQA with a shared prefix and parent-selected suffix."""

import torch
import torch_npu
from torch.nn.functional import linear

from .beam_state import reference_decode, select_parents


def forward(self, st, positions, hidden_states, output=None):
    n = st.total_rows
    name = self.attn.layer_name
    st.seen.add(name)
    heads = st.layout.q_heads
    if tuple(self.qkv_proj.weight.shape) != (st.layout.gated_qkv, st.layout.hidden):
        raise ValueError("Unexpected gated QKV shape")
    qkv = linear(hidden_states, self.qkv_proj.weight)
    pos = st.full_pos if st.full_pos.ndim == 2 else st.full_pos[None].expand(3, -1)
    cs = self.rotary_emb.cos_sin_cache[pos].to(qkv)
    q, k, v, gate = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
        qkv=qkv,
        q_weight=1.0 + self.q_norm.weight,
        k_weight=1.0 + self.k_norm.weight,
        cos_sin=cs,
        num_q_heads=heads,
        num_kv_heads=2,
        head_size=256,
        eps=self.config.rms_norm_eps,
        mrope_section=self.rotary_emb.mrope_section,
        is_interleaved=self.rotary_emb.mrope_interleaved,
        rope_dim=self.rotary_emb.rotary_dim,
        has_gate=True,
    )
    q = q.reshape(n, heads, 256)
    k = k.reshape(n, 2, 256)
    v = v.reshape(n, 2, 256)
    opts = {
        "input_layout": "TND",
        "num_query_heads": heads,
        "num_key_value_heads": 2,
        "softmax_scale": self.attn.impl.scale,
    }
    fia = torch_npu.npu_fused_infer_attention_score_v2
    if st.prefill:
        st.prefix_kv[name] = (k, v)
        o, _ = fia(
            q,
            k,
            v,
            actual_seq_qlen=[n],
            actual_seq_kvlen=[n],
            atten_mask=st.mask,
            sparse_mode=3,
            **opts,
        )
    else:
        pk, pv = st.prefix_kv[name]
        k, v = k.unsqueeze(1), v.unsqueeze(1)
        if st.step == 2:
            hk, hv = st.suffix_kv[name]
            k = torch.cat((select_parents(hk, st.all_parents), k), 1)
            v = torch.cat((select_parents(hv, st.all_parents), v), 1)
        else:
            st.suffix_kv[name] = (k, v)
        if st.use_xattention:
            from vllm_gr.ops.npu import beam_ops

            bt, pl, step = st.xattention_metadata
            keys, values = [u.view(-1, st.xattention_page_size, 2, 256) for u in (pk, pv)]
            o = beam_ops.x_attention(
                q.contiguous(),
                keys,
                values,
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                bt,
                pl,
                step,
                self.attn.impl.scale,
            )
        else:
            o = reference_decode(q, pk, pv, k, v, self.attn.impl.scale)
    result = linear(
        o.reshape(n, heads * 256) * gate.sigmoid().reshape(n, heads * 256), self.o_proj.weight
    )
    if output is None:
        return result
    output.copy_(result)
    return output
