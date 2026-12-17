# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Project Qwen3.5 attention inputs and outputs on the worker's TP group."""

import torch
from torch.nn.functional import linear

from .weights import gqa_weights


def gqa(layer, st, hidden):
    if st.prefill and st.tp.policy.local_input_rows:
        cache = st.shards.setdefault(layer.attn.layer_name, {})
        if "_gqaw" not in cache:
            cache["_gqaw"] = gqa_weights(layer, st.layout)
        return st.tp.gather_matmul(hidden, cache["_gqaw"][0], keep_input=False)[0]
    return layer.qkv_proj(st.tp.gather_input(hidden))[0]


def gdn(layer, st, hidden):
    if st.prefill and st.tp.policy.local_input_rows:
        wq, wb = st.shards[layer.prefix]["_tp_weights"][:2]
        qkvz, rows = st.tp.gather_matmul(hidden, wq, keep_input=True)
        return qkvz, linear(rows, wb)

    rows = st.tp.gather_input(hidden)
    if not st.prefill and st.tp.policy.replicated_experts:
        cache = st.shards[layer.prefix]
        wq, wb = cache["_tp_weights"][:2]
        if "_packed_qkvzba" not in cache:
            cache["_packed_qkvzba"] = torch.cat((wq, wb), 0)
        packed = linear(rows, cache["_packed_qkvzba"])
        return packed.split([wq.shape[0], wb.shape[0]], -1)

    qkvz, _ = layer.in_proj_qkvz(rows)
    ba, _ = layer.in_proj_ba(rows)
    if getattr(layer, "disable_tp_for_ba_proj", False):
        ba = torch.cat(layer._split_ba_for_tp(ba), dim=-1)
    return qkvz, ba


def output(projection, st, hidden, output):
    result = st.tp.project_output(projection, hidden)
    return result if output is None else output.copy_(result)
