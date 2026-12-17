# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Configurable head and row sharding for the Qwen3.5-35B-A3B text decoder."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from .base import AscendBeamCapabilities, BeamModelAdapter


@dataclass(frozen=True)
class Qwen35MoESpec:
    group_size: int
    sequence_parallel: bool
    native: bool = False

    @property
    def capabilities(self) -> AscendBeamCapabilities:
        return AscendBeamCapabilities(
            parallel_sizes=(("tensor_parallel_size", self.group_size),),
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
            expected_mode = "tp_sp" if self.sequence_parallel else "tp"
            if self.native:
                expected_mode = f"native_{expected_mode}"
            if single or four or mode != expected_mode:
                return False
        elif self.native:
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
            and getattr(pc, "prefill_context_parallel_size", 1) == 1
            and getattr(pc, "tensor_parallel_size", None) == self.group_size
            and getattr(pc, "world_size", self.group_size) == self.group_size
            and getattr(pc, "enable_expert_parallel", False)
            == (self.native and self.sequence_parallel)
            and getattr(device, "device_type", None) == "npu"
            and getattr(cache, "enable_prefix_caching", None) is False
        )

    def model_load_context(self):
        if self.native or self.group_size == 1:
            return nullcontext()
        from vllm_gr.v1.worker.npu.v2.qwen3_5_moe.experts import replicated_layers

        return replicated_layers()

    def create(self) -> BeamModelAdapter:
        if self.group_size == 1:
            from vllm_gr.v1.worker.npu.v2.qwen3_5.adapter import Qwen35Adapter
            from vllm_gr.v1.worker.npu.v2.qwen3_5.layout import MOE_35B

            return Qwen35Adapter(layout=MOE_35B)
        from vllm_gr.v1.worker.npu.v2.qwen3_5_moe.adapter import Qwen35MoEAdapter

        return Qwen35MoEAdapter(self.group_size, self.sequence_parallel, native=self.native)
