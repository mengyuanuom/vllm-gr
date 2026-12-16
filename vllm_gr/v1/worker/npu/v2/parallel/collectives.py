# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""TP input and output projections with optional fused Prefill collectives."""

import os

import torch
import torch.distributed as dist
from torch.nn.functional import linear

AG = os.environ.get("Q35_AG", "0")
RS = os.environ.get("Q35_RS", "0")
MODE = os.environ.get("Q35_COMM_MODE", "ai_cpu")


def comm_name(st):
    if not hasattr(st, "_q35_hcom"):
        backend = st.group.device_group._get_backend(torch.device("npu"))
        st._q35_hcom = backend.get_hccl_comm_name(st.rank)
    return st._q35_hcom


def project(st, hidden, weight, keep_input):
    if not st.layout.split_rows:
        return linear(hidden, weight), hidden
    if st.prefill and st.size == 4 and AG == "1":
        import torch_npu

        return torch_npu.npu_all_gather_base_mm(
            hidden.contiguous(),
            weight.t(),
            comm_name(st),
            st.size,
            gather_output=keep_input,
            comm_mode=MODE,
        )
    x = st.gather(hidden)
    return linear(x, weight), x


def output_project(st, hidden, weight, output):
    if not st.layout.split_rows:
        partial = linear(hidden, weight)
        dist.all_reduce(partial, group=st.group.device_group)
        output.copy_(partial)
        return
    if st.prefill and st.size == 4 and RS == "1":
        import torch_npu

        part = torch_npu.npu_mm_reduce_scatter_base(
            hidden.contiguous(), weight.t(), comm_name(st), st.size, comm_mode=MODE
        )
        output.copy_(part)
    else:
        dist.reduce_scatter_tensor(output, linear(hidden, weight), group=st.group.device_group)
