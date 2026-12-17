# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host tests for Qwen3.5 Beam state and shared-prefix attention."""

from types import SimpleNamespace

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


@pytest.mark.parametrize("size", [1, 2, 4, 8])  # type: ignore[misc]
@pytest.mark.parametrize("split", [False, True])  # type: ignore[misc]
def test_graph_stage_ownership(size: int, split: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.ascend.beam.parallel import MoEParallelPolicy
    from vllm_gr.v1.worker.npu.v2.parallel.collectives import TensorParallelContext
    from vllm_gr.v1.worker.npu.v2.qwen3_5.layout import MOE_35B
    from vllm_gr.v1.worker.npu.v2.qwen3_5.state import HybridState

    if size == 1:
        graph = HybridState(None, MOE_35B)
    else:
        group = SimpleNamespace(
            world_size=size,
            rank_in_group=size - 1,
            all_gather=lambda value, dim: torch.arange(size).view(-1, 1),
        )
        monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: group)
        graph = HybridState(
            None,
            MOE_35B,
            tp=TensorParallelContext(MoEParallelPolicy(size, split, replicated_experts=True)),
        )
    assert graph.layout.q_heads == 16 // size
    assert graph.layout.kv_heads == max(1, 2 // size)
    assert graph.layout.k_heads == 16 // size and graph.layout.v_heads == 32 // size
    assert graph.layout.conv_dim == 8192 // size
    graph.expected_layers = (0, 0, 0)
    monkeypatch.setenv(graph.xattention_flag, "1")
    factor = size if split else 1
    for step in range(3):
        view = SimpleNamespace(
            kind="decode" if step else "prefill",
            stage_index=step,
            num_prompt_tokens_by_request=(10240,),
            beam_width=128,
            input_width=128 if step else 1,
        )
        with graph.forward(view, step == 2):
            count = 128 if step else 10240
            assert graph.rows == count // factor
            assert graph.start == count - graph.rows
            assert graph.use_xattention == (step > 0)
            if factor > 1:
                if step:
                    assert graph.partition.rows == 128 // size
                else:
                    assert graph.partition is None
                    assert graph._selected_hidden(torch.zeros(3, 1)).item() == size - 1
        graph.set_parents(torch.zeros(128, dtype=torch.long))
    view.kind, view.stage_index = "prefill", 0
    with graph.forward(view, False):
        assert graph.parents is None
    view.num_prompt_tokens_by_request = (1024,)
    with graph.forward(view, False):
        assert graph.prefill_tokens == graph.total_rows == 1024
    view.num_prompt_tokens_by_request = (1023,)
    with pytest.raises(ValueError, match="page-aligned"), graph.forward(view, False):
        pass
    view.beam_width = 32
    view.num_prompt_tokens_by_request = (1024,)
    with pytest.raises(ValueError, match="Beam128"), graph.forward(view, False):
        pass
    monkeypatch.setenv(graph.xattention_flag, "0")
    with graph.forward(view, False):
        assert not graph.use_xattention
