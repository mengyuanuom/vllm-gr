# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR platform integration for the independently owned Ascend V2 runner."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace

import torch

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.config.beam_widths import stage_candidate_width
from vllm_gr.config.models import (
    CONSTRAINT_TABLE_MAX_DECODE_STEPS,
    ConstraintBackendKind,
    runtime_constraint_table,
)
from vllm_gr.models import is_qwen35_moe_text
from vllm_gr.platforms.attention import requested_ascend_decode_mode
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.interface import GRPlatform

from .admission import (
    candidate_capacity,
    validate_qwen35_state_dtypes,
    validate_unconstrained_steps,
)
from .platform import AscendPlatform, require_v2_model_runner
from .runtime import check_runtime

OPTIONS_KEY = "ascend_gr"


def resolve_options(config, *, model=None):
    """Resolve Ascend-only options from native additional_config."""
    gr = GRConfig.from_vllm_config(config)
    if gr.npu_decode_execution == "cascade":
        raise ValueError("Native Ascend V2 does not support cascade Decode")
    options = (config.additional_config or {}).get(OPTIONS_KEY, {})
    if not isinstance(options, Mapping) or options.keys() - {
        "stage_lm_head",
        "enable_static_kernel",
        "enable_super_kernel",
    }:
        raise ValueError("Unknown Ascend GR backend option")
    for key in ("stage_lm_head", "enable_static_kernel", "enable_super_kernel"):
        if type(options.get(key, False)) is not bool:
            raise ValueError(f"Ascend {key} must be a boolean")
    # Schedules already validate W[0] == K[0]. Their maxima can differ.
    if (
        gr.deployment.beam_width is None
        and gr.beam_max_width is not None
        and gr.beam_candidate_width not in (None, gr.beam_max_width)
    ):
        raise ValueError("For fixed-width Prefill, beam_candidate_width must equal beam_max_width")
    table = runtime_constraint_table(gr)
    canonical = table is not None and table.enabled
    if not canonical:
        validate_unconstrained_steps(gr)
    else:
        assert table is not None
        if table.backend not in (ConstraintBackendKind.AUTO, ConstraintBackendKind.PLATFORM):
            raise ValueError("Native Ascend constraints require backend: auto or platform")
        assert table.max_top_k is not None
        candidate_width = resolve_candidate_width(gr)
        if candidate_width > table.max_top_k:
            raise ValueError(
                f"candidate_width={candidate_width} exceeds constraint_table.max_top_k={table.max_top_k}"
            )
    if options.get("stage_lm_head") and not (canonical or gr.beam_sid_stage_vocab):
        raise ValueError("Stage LM Head needs a constraint or SID vocabulary")
    resolved = dict(options)
    if canonical or gr.beam_sid_stage_vocab:
        enabled = gr.deployment.npu_stage_lm_head and options.get("stage_lm_head", True)
        if model is not None and enabled:
            from .candidates import StageProjection

            enabled = StageProjection.supports(model)
        resolved["stage_lm_head"] = enabled
    return resolved


def _validate_qwen35_deployment(config, gr: GRConfig) -> None:
    """Admit one complete prompt and the exact graph plan used by the hybrid decoder."""
    if requested_ascend_decode_mode(gr) is not None:
        raise ValueError("Qwen3.5 uses CANN FIA for Decode. Leave gr.npu_decode_execution unset")
    deployment = gr.deployment
    if 1 not in deployment.beam_batch_sizes:
        raise ValueError("Qwen3.5 MoE Beam requires 1 in gr.beam_batch_sizes")
    if gr.user_kv.enabled:
        raise ValueError("Qwen3.5 MoE Beam does not support gr.user_kv")
    if config.model_config.enforce_eager:
        return
    if not (gr.beam_graph_active and deployment.prefill_graph_enabled):
        raise ValueError("Qwen3.5 requires both Prefill and Beam graphs or enforce_eager=True")
    if deployment.beam_batch_sizes != (1,):
        raise ValueError("Qwen3.5 graphs require gr.beam_batch_sizes=[1]")
    buckets = deployment.prefill_token_buckets
    if (
        not buckets
        or len(buckets) != 1
        or deployment.prefill_kv_bound is not None
        or deployment.npu_bsnd_capture_specs
    ):
        raise ValueError("Qwen3.5 graphs require one exact TND gr.prefill_token_buckets entry")
    steps = gr.beam_max_decode_steps
    if steps != CONSTRAINT_TABLE_MAX_DECODE_STEPS:
        raise ValueError("Qwen3.5 graphs require three generation stages")
    width = gr.beam_max_width
    assert width is not None
    if (deployment.beam_width is not None and deployment.beam_width != (width,) * steps) or any(
        w != width for w in gr.beam_graph_widths or ()
    ):
        raise ValueError("Qwen3.5 graphs require a single fixed Beam width across all stages")
    if max(buckets[0], width) > config.scheduler_config.max_num_batched_tokens:
        raise ValueError("Qwen3.5 graph shape exceeds max_num_batched_tokens")
    if buckets[0] + steps > config.model_config.max_model_len:
        raise ValueError("Qwen3.5 graph prompt plus generation exceeds max_model_len")


def _validate_qwen35_request(config, gr: GRConfig, request) -> None:
    if len(request.items) != 1:
        raise GRDeviceRequestError("Qwen3.5 MoE Beam supports one prompt per request")
    if config.model_config.enforce_eager:
        return
    # The Beam frontend has already appended any SID begin token and removed
    # the boundary tokens from max_tokens before building the request.
    buckets = gr.deployment.prefill_token_buckets
    assert buckets and len(buckets) == 1
    tokens = request.items[0].request.prompt_token_ids
    if tokens is None or len(tokens) != buckets[0]:
        raise GRDeviceRequestError(
            f"Qwen3.5 graph requires exactly {buckets[0]} prompt tokens including any SID begin token"
        )
    params = request.beam_params
    if params.max_tokens != gr.beam_max_decode_steps:
        raise GRDeviceRequestError("Qwen3.5 graph requires three generation stages")
    if params.beam_width != gr.beam_max_width or (
        params.dynamic_beam_widths is not None
        and params.dynamic_beam_widths != (gr.beam_max_width,) * gr.beam_max_decode_steps
    ):
        raise GRDeviceRequestError(
            f"Qwen3.5 graph requires fixed Beam width {gr.beam_max_width} at every stage"
        )


class AscendGRPlatform(GRPlatform, AscendPlatform):
    native_platform_type = AscendPlatform
    backend_id = "ascend"
    canonical_constraint_backend = "platform"
    beam_attention_backend_cls = "vllm_gr.platforms.npu.attention.AscendAttentionBackend"
    default_use_v2_model_runner = True
    default_worker_decision = True
    requires_beam_only = True
    requires_custom_beam_attention = True
    supports_unconstrained = True
    supports_dynamic_width = True
    supports_sid_stage_vocab = True
    requested_decode_mode = staticmethod(requested_ascend_decode_mode)
    supports_online_trie_reload = True

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.platforms.npu.worker.AscendWorker"

    def check_and_update_gr_config(self, config) -> None:
        require_v2_model_runner(config)
        resolve_options(config)
        if is_qwen35_moe_text(getattr(config, "model_config", None)):
            _validate_qwen35_deployment(config, GRConfig.from_vllm_config(config))

    def validate_user_kv_startup(self, config) -> None:
        from .user_kv import validate_ascend_user_kv_startup

        validate_ascend_user_kv_startup(config)

    def get_user_kv_graph_policy(self, executor):
        from .user_kv import load_ascend_user_kv_graph_policy

        return load_ascend_user_kv_graph_policy(executor)

    def validate_gr_request(self, config, request) -> None:
        if request is None:
            return  # Deployment capacity is validated by resolve_options.
        gr = GRConfig.from_vllm_config(config)
        if is_qwen35_moe_text(getattr(config, "model_config", None)):
            _validate_qwen35_request(config, gr, request)
        params = request.beam_params
        widths = params.per_parent_beam_widths
        if (
            widths is None
            and params.dynamic_beam_widths is None
            and params.candidate_width not in (None, params.beam_width)
        ):
            raise GRDeviceRequestError(
                "For fixed-width Prefill, candidate_width must equal beam_width"
            )
        table = runtime_constraint_table(gr)
        constrained = table is not None and table.enabled
        if not constrained:
            validate_unconstrained_steps(gr, params.max_tokens)
        capacity = candidate_capacity(gr)
        retained = params.dynamic_beam_widths or (params.beam_width,) * (
            len(widths) if widths else 1
        )
        for stage, width in enumerate(retained):
            k = stage_candidate_width(width, params.candidate_width, widths, stage)
            if k > capacity:
                raise GRDeviceRequestError(
                    f"Stage {stage} candidate_width={k} exceeds Beam workspace capacity {capacity}"
                )
        if not constrained:
            return
        assert table is not None
        if widths is None:
            widths = (
                (params.candidate_width,)
                if params.candidate_width is not None
                else params.dynamic_beam_widths or (params.beam_width,)
            )
        assert table.max_top_k is not None
        if max(widths) > table.max_top_k:
            raise GRDeviceRequestError(
                f"candidate_width={max(widths)} exceeds constraint_table.max_top_k={table.max_top_k}"
            )

    def get_beam_limits(self, config):
        model = config.model_config
        hybrid = is_qwen35_moe_text(model)
        if hybrid:
            if (
                config.device_config.device_type != self.device_type
                or config.parallel_config.worker_cls != self.get_gr_worker_cls()
            ):
                raise ValueError("Qwen3.5 MoE Beam requires the native Ascend Worker")
            validate_qwen35_state_dtypes(config)
            if config.scheduler_config.max_num_seqs != 1:
                raise ValueError("Qwen3.5 MoE Beam requires max_num_seqs=1")
            if config.cache_config.enable_prefix_caching:
                raise ValueError("Qwen3.5 MoE Beam requires enable_prefix_caching=False")
        elif getattr(model, "is_hybrid", False):
            raise ValueError("Asynchronous scheduling requires a uniform text decoder model")
        heads, size = self.beam_kv_geometry(config)
        return replace(
            super().get_beam_limits(config),
            runner_generation="v2",
            retain_candidate_widths=True,
            supports_hybrid_decoder=hybrid,
            max_decode_rows=config.scheduler_config.max_num_batched_tokens,
            local_kv_heads=heads,
            head_size=size,
        )

    def check_environment(self):
        from .ops.xllm import REQUIRED_OPS, require_ops

        report = check_runtime()
        require_ops(*REQUIRED_OPS)
        return report

    def check_cli_environment(self):
        from vllm_gr.platforms.compat import (
            SUPPORTED_TRITON_ASCEND_VERSION,
            require_runtime_version,
        )

        report = self.check_environment()
        try:
            from vllm.triton_utils.importing import HAS_TRITON, backends
        except ImportError as error:
            raise RuntimeError("Install the native Triton-Ascend overlay after Triton") from error
        report["triton-ascend"] = require_runtime_version(
            "triton-ascend", SUPPORTED_TRITON_ASCEND_VERSION
        )
        backend = backends.get("ascend")
        if backend is None:
            raise RuntimeError("The active Triton installation lacks the Ascend backend")
        if not HAS_TRITON or backend.driver is None or not backend.driver.is_active():
            raise RuntimeError("Triton requires an active Ascend driver")
        report["triton-torch-launcher"] = (
            "Manual installs require docker/ascend/triton-torch-cxx20.patch "
            "for Torch 2.14 headers (not checked)"
        )
        return report

    def prepare_gr_engine(self) -> int:
        from .runtime import install_npu_allocator_compat
        from .spawn_patch import apply_npu_spawn_patch

        # A zero request drain timeout still needs a process cleanup window.
        # The API server reads this override before joining EngineCore.
        key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
        value = os.environ.get(key, "").strip() or "15"
        if not value.isdecimal():
            raise ValueError(f"{key} must be a non-negative integer")
        os.environ[key] = value
        self.worker_shutdown_timeout = int(value)
        return int(apply_npu_spawn_patch()) + int(install_npu_allocator_compat())

    def get_attention_execution(self, head_size: int = 128):
        from .attention import decode_execution

        return decode_execution(head_size)

    def beam_kv_geometry(self, config):
        model = config.model_config
        hf = getattr(model, "hf_text_config", None) or model.hf_config
        return hf.num_key_value_heads, hf.head_dim

    def validate_constraint_backend(self, *, device, dtype, max_rows, max_top_k):
        if device.type != "npu" or dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Ascend constraints require NPU FP16/BF16")
        if not 1 <= max_top_k <= 256:
            raise ValueError("Ascend Constraint Top-K supports at most 256 candidates")

    def create_constraint_backend(self, table, *, device, dtype, max_rows, max_top_k):
        from .candidates import AscendConstraintBackend

        self.validate_constraint_backend(
            device=device, dtype=dtype, max_rows=max_rows, max_top_k=max_top_k
        )
        return AscendConstraintBackend(
            table,
            device=device,
            dtype=dtype,
            max_rows=max_rows,
            max_top_k=max_top_k,
        )

    def release_accelerator_memory(self):
        if torch.npu.is_initialized():
            torch.npu.synchronize()
            torch.npu.empty_cache()
