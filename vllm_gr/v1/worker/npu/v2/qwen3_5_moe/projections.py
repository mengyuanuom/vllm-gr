# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Projection policies for the same Beam-aware attention kernels."""

import torch
from torch.nn.functional import linear

from .weights import gqa_weights


class NativeProjections:
    """The decoder gathers SP rows and reduces partial outputs outside Attention."""

    @staticmethod
    def gqa(layer, st, hidden):
        return layer.qkv_proj(hidden)[0]

    @staticmethod
    def gdn(layer, st, hidden):
        qkvz, _ = layer.in_proj_qkvz(hidden)
        ba, _ = layer.in_proj_ba(hidden)
        if getattr(layer, "disable_tp_for_ba_proj", False):
            ba = torch.cat(layer._split_ba_for_tp(ba), dim=-1)
        return qkvz, ba

    @staticmethod
    def output(projection, st, hidden, output):
        # Native row-parallel linears own the AllReduce in TP-only mode.
        result, _ = projection(hidden)
        return result if output is None else output.copy_(result)


class ReplicatedProjections:
    """Keep the native linears unless a fused projection or local SP sum is needed."""

    @staticmethod
    def gqa(layer, st, hidden):
        if not (st.prefill and st.tp.fuse_gather):
            return NativeProjections.gqa(layer, st, st.tp.gather_input(hidden))
        cache = st.shards.setdefault(layer.attn.layer_name, {})
        if "_gqaw" not in cache:
            cache["_gqaw"] = gqa_weights(layer, st.layout)
        return st.tp.gather_matmul(hidden, cache["_gqaw"][0], keep_input=False)[0]

    @staticmethod
    def gdn(layer, st, hidden):
        cache = st.shards[layer.prefix]
        wq, wb = cache["_tp_weights"][:2]
        if st.prefill and st.tp.fuse_gather:
            qkvz, rows = st.tp.gather_matmul(hidden, wq, keep_input=True)
            return qkvz, linear(rows, wb)
        rows = st.tp.gather_input(hidden)
        if st.prefill or not st.pack_decode:
            return NativeProjections.gdn(layer, st, rows)
        if "_packed_qkvzba" not in cache:
            cache["_packed_qkvzba"] = torch.cat((wq, wb), 0)
        packed = linear(rows, cache["_packed_qkvzba"])
        return packed.split([wq.shape[0], wb.shape[0]], -1)

    @staticmethod
    def output(projection, st, hidden, output):
        result = st.tp.project_output(projection, hidden, prefill=st.prefill)
        return result if output is None else output.copy_(result)
