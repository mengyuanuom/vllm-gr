# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bind replicated Qwen3.5 experts only while constructing the worker model."""

from contextlib import contextmanager
from functools import cache, wraps
from threading import RLock, get_ident

_FACTORY_LOCK = RLock()


@contextmanager
def replicated_layers():
    """Keep SP-local token rows independent through embedding, MoE and logits."""
    from vllm.model_executor.models import qwen3_5, qwen3_next

    with (
        _FACTORY_LOCK,
        _replicate(qwen3_5, "VocabParallelEmbedding"),
        _replicate(qwen3_5, "ParallelLMHead"),
        _replicate(qwen3_next, "Qwen3NextMLP", shared_only=True),
        _bind_factory(qwen3_next),
    ):
        yield


@contextmanager
def _replicate(module, name, *, shared_only=False):
    owner = get_ident()
    original = getattr(module, name)

    @wraps(original)
    def create(*args, **kwargs):
        if get_ident() == owner and (
            not shared_only or kwargs.get("prefix", "").endswith(".shared_expert")
        ):
            kwargs["disable_tp"] = True
            if shared_only:
                # Ascend 0.34 ignores disable_tp for shared_expert prefixes
                # unless EP is enabled. Use the ordinary local linear policy.
                # The module attribute and checkpoint key remain shared_expert.
                parent = kwargs["prefix"].removesuffix(".shared_expert")
                kwargs["prefix"] = f"{parent}.local_mlp"
        return original(*args, **kwargs)

    setattr(module, name, create)
    try:
        yield
    finally:
        setattr(module, name, original)


@cache
def _local_runner_cls():
    from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner

    class LocalMoERunner(AscendMoERunner):
        # Ascend 0.34 reduces on the global TP group even when reduce_results
        # is false. These experts are replicated and SP ranks own distinct rows.
        def _maybe_reduce_final_output(self, states, trunc_size, output_is_reduced=None):
            if trunc_size is not None and trunc_size > 0:
                return states[..., :trunc_size]
            return states

    return LocalMoERunner


@contextmanager
def _bind_factory(module):
    owner = get_ident()
    original = module.FusedMoEFactory

    def local_factory(*args, **kwargs):
        if get_ident() != owner:
            return original(*args, **kwargs)
        if kwargs.get("hidden_size") == 2048 and kwargs.get("num_experts") == 256:
            from vllm_ascend.ops.fused_moe.router.router_factory import (
                create_ascend_fused_moe_router,
            )

            if kwargs.get("fuse_shared_experts") or kwargs.get("enable_eplb"):
                raise ValueError(
                    "Replicated experts require an independent shared branch and no EPLB"
                )
            shared = kwargs.get("shared_experts")
            if shared is None or any(
                proj.tp_size != 1 for proj in (shared.gate_up_proj, shared.down_proj)
            ):
                raise ValueError("Expected both shared expert projections to be replicated")
            kwargs["runner_cls"] = _local_runner_cls()
            kwargs["tp_size"] = 1
            kwargs["reduce_results"] = False
            kwargs["router"] = create_ascend_fused_moe_router(
                top_k=kwargs["top_k"],
                global_num_experts=kwargs["num_experts"],
                renormalize=kwargs["renormalize"],
                num_logical_experts=kwargs["num_experts"],
            )
            runner = original(*args, **kwargs)
            config = runner.moe_config
            if config.tp_size != 1 or config.ep_size != 1 or not config.skip_final_all_reduce:
                raise ValueError("Expected replicated experts without TP or EP reduction")
            return runner

        return original(*args, **kwargs)

    module.FusedMoEFactory = local_factory
    try:
        yield
    finally:
        module.FusedMoEFactory = original
