# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Projection policies for the same Beam-aware attention kernels."""

import os

import torch
from torch.nn.functional import linear

from ..parallel.collectives import output_project, project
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
    """Optional GR collectives for the replicated-expert layout."""

    @staticmethod
    def gqa(layer, st, hidden):
        cache = st.shards.setdefault(layer.attn.layer_name, {})
        if "_gqaw" not in cache:
            cache["_gqaw"] = gqa_weights(layer, st.layout)
        return project(st, hidden, cache["_gqaw"][0], False)[0]

    @staticmethod
    def gdn(layer, st, hidden):
        cache = st.shards[layer.prefix]
        wq, wb = cache["_tp_weights"][:2]
        if not st.prefill and os.getenv("Q35_PACK_DECODE") == "1":
            if "_packed_qkvzba" not in cache:
                cache["_packed_qkvzba"] = torch.cat((wq, wb), 0)
            packed, _ = project(st, hidden, cache["_packed_qkvzba"], True)
            qkvz, gates = packed.split([wq.shape[0], wb.shape[0]], -1)
        else:
            qkvz, x = project(st, hidden, wq, True)
            gates = linear(x, wb)
        return qkvz, gates

    @staticmethod
    def output(projection, st, hidden, output):
        if output is None:
            output = hidden.new_empty((st.rows, projection.weight.shape[0]))
        output_project(st, hidden, projection.weight, output)
        return output
