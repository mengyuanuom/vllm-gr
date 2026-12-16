# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host tests for Qwen3.5 Beam state and shared-prefix attention."""

import pytest
import torch

from vllm_gr.v1.worker.npu.v2.qwen3_5.beam_state import (
    reference_decode,
    scoped_attention,
    select_parents,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("n", [1, 128])  # type: ignore[misc]
@pytest.mark.parametrize("steps", [1, 2])  # type: ignore[misc]
def test_shared_prefix(n: int, steps: int) -> None:
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(n, 8, 256, generator=rng)
    pk, pv = torch.randn(2, 17, 2, 256, generator=rng)
    k, v = torch.randn(2, n, steps, 2, 256, generator=rng)

    def dense(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.cat((x.expand(n, -1, -1, -1), y), 1).repeat_interleave(4, 2).transpose(1, 2)

    ref = torch.nn.functional.scaled_dot_product_attention(
        q.unsqueeze(2), dense(pk, k), dense(pv, v), scale=1 / 16
    ).squeeze(2)
    actual = reference_decode(q, pk, pv, k, v, 1 / 16)
    torch.testing.assert_close(actual, ref, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("shape", [(3, 6144), (16, 128, 128), (1, 2, 256)])  # type: ignore[misc]
def test_duplicate_parents(shape: tuple[int, ...]) -> None:
    parents = torch.tensor([2, 2, 0, 1])
    state = torch.randn(4, *shape)
    reordered = select_parents(state, parents)
    torch.testing.assert_close(reordered, torch.stack([state[i] for i in [2, 2, 0, 1]]))
    reordered[0].zero_()
    torch.testing.assert_close(reordered[1], state[2])


@pytest.mark.parametrize("override", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("fail", [False, True])  # type: ignore[misc]
def test_scoped_attention(override: bool, fail: bool) -> None:
    layer, other = torch.nn.Identity(), torch.nn.Identity()
    if override:
        layer.forward = lambda x: x + 1
    expected = layer(3)
    try:
        with scoped_attention([(layer, lambda module, state, x: x + state)], 5):
            assert layer(3) == 8
            assert other(3) == 3
            if fail:
                raise ValueError("stop")
    except ValueError as exc:
        assert fail and str(exc) == "stop"
    assert layer(3) == expected
    assert ("forward" in vars(layer)) == override
