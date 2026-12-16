# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bind local expert routing only during construction of this Worker model."""

from contextlib import contextmanager
from threading import RLock, get_ident

_FACTORY_LOCK = RLock()


@contextmanager
def local_experts():
    from vllm.model_executor.models import qwen3_next as module

    with _FACTORY_LOCK, _bind_factory(module):
        yield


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
            kwargs["pcp_size"] = 1
            kwargs["router"] = create_ascend_fused_moe_router(
                top_k=kwargs["top_k"],
                global_num_experts=kwargs["num_experts"],
                renormalize=kwargs["renormalize"],
                num_logical_experts=kwargs["num_experts"],
            )

        return original(*args, **kwargs)

    module.FusedMoEFactory = local_factory
    try:
        yield
    finally:
        module.FusedMoEFactory = original
