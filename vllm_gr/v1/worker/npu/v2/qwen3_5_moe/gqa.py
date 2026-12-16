# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
import torch
import torch_npu

from ..qwen3_5.beam_state import reference_decode
from .weights import gqa_weights
from ..parallel.collectives import output_project, project


def forward(self, st, positions, hidden_states, output=None):
    layout = st.layout
    _, heads = layout.head_slice(16)
    _, kv_heads = layout.head_slice(2)
    n = st.total_rows
    name = self.attn.layer_name
    cache = st.shards.setdefault(name, {})
    st.seen.add(name)
    if "_gqaw" not in cache:
        cache["_gqaw"] = gqa_weights(self, layout)
    w, wo = cache["_gqaw"]
    qkv, _ = project(st, hidden_states, w, False)
    pos = st.full_pos if st.full_pos.ndim == 2 else st.full_pos[None].expand(3, -1)
    cs = self.rotary_emb.cos_sin_cache[pos].to(qkv)
    q, k, v, gate = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
        qkv=qkv,
        q_weight=1.0 + self.q_norm.weight,
        k_weight=1.0 + self.k_norm.weight,
        cos_sin=cs,
        num_q_heads=heads,
        num_kv_heads=kv_heads,
        head_size=256,
        eps=self.config.rms_norm_eps,
        mrope_section=self.rotary_emb.mrope_section,
        is_interleaved=self.rotary_emb.mrope_interleaved,
        rope_dim=self.rotary_emb.rotary_dim,
        has_gate=True,
    )
    q = q.reshape(n, heads, 256)
    k = k.reshape(n, kv_heads, 256)
    v = v.reshape(n, kv_heads, 256)
    opts = {
        "input_layout": "TND",
        "num_query_heads": heads,
        "num_key_value_heads": kv_heads,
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
            k = torch.cat((hk.index_select(0, st.all_parents), k), 1)
            v = torch.cat((hv.index_select(0, st.all_parents), v), 1)
        else:
            st.suffix_kv[name] = (k, v)
        if st.use_xattention:
            from vllm_gr.ops.npu import beam_ops

            bt, pl, step = st.xattention_metadata
            keys, values = [u.view(-1, st.xattention_page_size, kv_heads, 256) for u in (pk, pv)]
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
    if output is None:
        output = torch.empty_like(hidden_states)
    output_project(
        st, o.reshape(n, heads * 256) * gate.sigmoid().reshape(n, heads * 256), wo, output
    )
    return output
