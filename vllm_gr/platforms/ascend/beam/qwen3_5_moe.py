# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Configurable head and row sharding for the Qwen3.5-35B-A3B text decoder."""

from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass
from typing import Any

from .base import AscendBeamCapabilities, BeamModelAdapter


@dataclass(frozen=True)
class Qwen35MoESpec:
    group_size: int
    sequence_parallel: bool

    @property
    def capabilities(self) -> AscendBeamCapabilities:
        return AscendBeamCapabilities(
            parallel_sizes=(("prefill_context_parallel_size", self.group_size),),
            supports_hybrid_text=True,
            supports_hybrid_cache=True,
            requires_beam_kv_allocation=False,
            manages_own_graph=True,
            supports_stage_projection=False,
        )

    def matches(self, config: Any) -> bool:
        model = getattr(config, "model_config", None)
        hf = getattr(model, "hf_config", None)
        mode = getattr(hf, "gr_qwen35_parallel", None)
        single = getattr(hf, "gr_qwen35_moe_single", False)
        four = getattr(hf, "qwen35_head_tp4", False)
        if mode is not None:
            if single or four or mode != ("tp_sp" if self.sequence_parallel else "tp"):
                return False
        elif single is True and not four:
            if self.group_size != 1 or self.sequence_parallel:
                return False
        elif four is True and not single:
            if self.group_size != 4 or not self.sequence_parallel:
                return False
        else:
            return False
        text = getattr(hf, "text_config", None)
        pc = getattr(config, "parallel_config", None)
        device = getattr(config, "device_config", None)
        cache = getattr(config, "cache_config", None)
        expected = {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
        }
        return (
            getattr(hf, "model_type", None) == "qwen3_5_moe"
            and all(getattr(text, key, None) == value for key, value in expected.items())
            and not getattr(model, "is_encoder_decoder", False)
            and getattr(pc, "prefill_context_parallel_size", None) == self.group_size
            and getattr(pc, "tensor_parallel_size", None) == 1
            and getattr(pc, "world_size", self.group_size) == self.group_size
            and not getattr(pc, "enable_expert_parallel", False)
            and getattr(device, "device_type", None) == "npu"
            and getattr(cache, "enable_prefix_caching", None) is False
        )

    def model_load_context(self):
        if self.group_size == 1:
            return nullcontext()
        from vllm_gr.v1.worker.npu.v2.qwen3_5_moe.experts import local_experts

        return local_experts()

    @contextmanager
    def cache_context(self, runner):
        if self.group_size == 1:
            yield
            return
        # Keep the model communicator, but allocate a local native KV layout.
        original = runner.vllm_config
        local = copy(original)
        local.parallel_config = copy(original.parallel_config)
        local.parallel_config.prefill_context_parallel_size = 1
        missing = object()
        saved = getattr(runner, "pcp_manager", missing)
        runner.vllm_config = local
        runner.pcp_manager = None
        try:
            yield
        finally:
            runner.vllm_config = original
            if saved is missing:
                del runner.pcp_manager
            else:
                runner.pcp_manager = saved

    def create(self) -> BeamModelAdapter:
        if self.group_size == 1:
            from vllm_gr.v1.worker.npu.v2.qwen3_5.adapter import Qwen35Adapter
            from vllm_gr.v1.worker.npu.v2.qwen3_5.layout import MOE_35B

            return Qwen35Adapter(layout=MOE_35B)
        from vllm_gr.v1.worker.npu.v2.qwen3_5_moe.adapter import Qwen35MoEAdapter

        return Qwen35MoEAdapter(self.group_size, self.sequence_parallel)
