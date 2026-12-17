# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker-local Ascend TP group and optional SP projection fusions."""

from functools import cached_property

import torch
from torch.nn.functional import linear

from vllm_gr.platforms.ascend.beam.parallel import MoEParallelPolicy

from .layout import ParallelLayout
from .partition import BeamPartition


class TensorParallelContext:
    """Bind one policy to the TP group created by vLLM for this worker."""

    def __init__(
        self,
        policy: MoEParallelPolicy,
        *,
        fuse_gather=False,
        fuse_scatter=False,
        comm_mode="ai_cpu",
    ):
        from vllm.distributed import get_tp_group

        self.group = get_tp_group()
        if self.group.world_size != policy.tp_size:
            raise ValueError("NPU communicator size differs from configured TP degree")
        self.policy = policy
        self.layout = ParallelLayout(
            policy.tp_size, self.group.rank_in_group, policy.sequence_parallel
        )
        self.fuse_gather = policy.local_input_rows and fuse_gather
        self.fuse_scatter = policy.local_input_rows and fuse_scatter and policy.tp_size == 4
        self.comm_mode = comm_mode

    def input_rows(self, total, *, prefill):
        if not self.policy.local_input_rows:
            return 0, total, None
        rows = self.layout.rows(total)
        partition = None if prefill else BeamPartition(total, self.group)
        return self.layout.rank * rows, rows, partition

    def final_prompt_row(self, local_last):
        if self.policy.local_input_rows:
            return self.group.all_gather(local_last.contiguous(), dim=0)[-1:]
        return local_last

    @cached_property
    def comm_name(self):
        # Fused CANN operators require the HCCL name rather than a process group.
        backend = self.group.device_group._get_backend(torch.device("npu"))
        return backend.get_hccl_comm_name(self.layout.rank)

    def gather_input(self, hidden):
        if not self.policy.local_input_rows:
            return hidden
        from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather

        return sp_all_gather(hidden.contiguous())

    def gather_matmul(self, hidden, weight, *, keep_input):
        """Use a single gather for the projection and any unfused side input."""
        if not self.fuse_gather:
            raise RuntimeError("Fused gather requires SP-local input rows")
        import torch_npu

        return torch_npu.npu_all_gather_base_mm(
            hidden.contiguous(),
            weight.t(),
            self.comm_name,
            self.layout.size,
            gather_output=keep_input,
            comm_mode=self.comm_mode,
        )

    def project_output(self, projection, hidden, *, prefill):
        # With full input rows the loaded row-parallel linear owns the sum.
        if not self.policy.local_input_rows:
            return projection(hidden)[0]
        if prefill and self.fuse_scatter:
            from vllm_ascend.device.device_op import DeviceOperator

            return DeviceOperator.npu_mm_reduce_scatter_base(
                hidden.contiguous(),
                projection.weight.t(),
                self.comm_name,
                self.layout.size,
                comm_mode=self.comm_mode,
            )
        from vllm_ascend.models.common.ops.sequence_parallel import sp_reduce_scatter

        # The native linear would sum across TP before SP reduces the same rows.
        return sp_reduce_scatter(linear(hidden, projection.weight))
