# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host checks for the NPU MoE adapter without a vendor runtime."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.config.execution import validate_gr_execution_runtime
from vllm_gr.platforms.ascend.beam.registry import resolve_beam_adapter
from vllm_gr.v1.beam.capabilities import BeamCapabilities
from vllm_gr.v1.worker.npu.v2.parallel import collectives
from vllm_gr.v1.worker.npu.v2.parallel.layout import ParallelLayout
from vllm_gr.v1.worker.npu.v2.qwen3_5.beam_state import (
    scoped_attention,
    xattention_decode_metadata,
)
from vllm_gr.v1.worker.npu.v2.qwen3_5_moe.partition import BeamPartition

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def config(monkeypatch: pytest.MonkeyPatch) -> NS:
    def capabilities(config: NS) -> BeamCapabilities | None:
        spec = resolve_beam_adapter(config)
        return spec.capabilities if spec else None

    platform = NS(get_beam_capabilities=capabilities)
    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", lambda **kwargs: platform)

    text = NS(
        model_type="qwen3_5_moe_text",
        hidden_size=2048,
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=256,
        num_experts_per_tok=8,
    )
    hf = NS(model_type="qwen3_5_moe", text_config=text, qwen35_head_tp4=True)
    return NS(
        model_config=NS(hf_config=hf, is_hybrid=True),
        scheduler_config=NS(async_scheduling=True),
        parallel_config=NS(tensor_parallel_size=1, prefill_context_parallel_size=4),
        device_config=NS(device_type="npu"),
        cache_config=NS(enable_prefix_caching=False),
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    ("path", "value"),
    [
        ("model_config.hf_config.qwen35_head_tp4", False),
        ("model_config.hf_config.text_config.num_key_value_heads", 4),
        ("model_config.hf_config.text_config.num_experts", 128),
        ("parallel_config.tensor_parallel_size", 4),
        ("parallel_config.prefill_context_parallel_size", 2),
        ("parallel_config.enable_expert_parallel", True),
        ("cache_config.enable_prefix_caching", True),
        ("device_config.device_type", "cuda"),
    ],
)
def test_reject_incompatible_config(config: NS, path: str, value: object) -> None:
    *keys, attr = path.split(".")
    obj = config
    for key in keys:
        obj = getattr(obj, key)
    setattr(obj, attr, value)
    assert resolve_beam_adapter(config) is None
    with pytest.raises(ValueError):
        validate_gr_execution_runtime(config)


def test_local_cache_restores_group(config: NS) -> None:
    validate_gr_execution_runtime(config)
    spec = resolve_beam_adapter(config)
    assert spec is not None
    manager = object()
    runner = NS(vllm_config=config, pcp_manager=manager)
    with pytest.raises(RuntimeError, match="abort"), spec.cache_context(runner):
        assert runner.vllm_config.parallel_config.prefill_context_parallel_size == 1
        assert config.parallel_config.prefill_context_parallel_size == 4
        assert runner.pcp_manager is None
        raise RuntimeError("abort")
    assert runner.vllm_config is config and runner.pcp_manager is manager


@pytest.mark.parametrize("rank", range(4))  # type: ignore[misc]
def test_partition_and_owner(config: NS, rank: int) -> None:
    spec = resolve_beam_adapter(config)
    adapter = spec.create()
    part = BeamPartition(128, NS(world_size=4, rank_in_group=rank))
    adapter.graph = NS(rank=rank, partition=part)
    assert adapter.returns_output == (rank == 0)
    torch.testing.assert_close(
        adapter.partition.narrow(torch.arange(128)), torch.arange(32) + rank * 32
    )
    adapter.reset()
    assert adapter.graph is None


def test_binding_is_scoped() -> None:
    a, b = torch.nn.Identity(), torch.nn.Identity()
    with (
        pytest.raises(RuntimeError, match="abort"),
        scoped_attention([(a, lambda module, state, x: state + x)], 3),
    ):
        assert a(1) == 4 and b(1) == 1
        raise RuntimeError("abort")
    assert a(1) == 1 and "forward" not in vars(a)


def test_candidate_gather_keeps_score_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    part = BeamPartition(128, NS(world_size=4, rank_in_group=0))
    monkeypatch.setattr(BeamPartition, "gather", lambda self, x: torch.cat([x] * 4))
    ids = torch.arange(64).reshape(32, 2)
    scores = -ids.float() / 7
    c = NS(token_ids=ids, logprobs=scores, valid_mask=ids % 3 == 0)
    result = part.gather_candidates(c)
    for k, v in vars(c).items():
        assert torch.equal(getattr(result, k), v.repeat(4, 1))


@pytest.mark.parametrize(  # type: ignore[misc]
    "world,pcp,dual,valid",
    [(1, 1, False, True), (4, 1, False, False), (1, 4, False, False), (1, 1, True, False)],
)
def test_single_moe(config: NS, world: int, pcp: int, dual: bool, valid: bool) -> None:
    config.model_config.hf_config.gr_qwen35_moe_single = True
    config.model_config.hf_config.qwen35_head_tp4 = dual
    config.parallel_config.world_size = world
    config.parallel_config.prefill_context_parallel_size = pcp
    spec = resolve_beam_adapter(config)
    assert (spec is not None) == valid
    if valid:
        validate_gr_execution_runtime(config)
        adapter = spec.create()
        assert adapter.partition is None and adapter.returns_output
        assert adapter.layout.layers == (40, 30, 10)
        assert adapter.layout.gated_qkv == 9216
        assert adapter.layout.conv_dim == 8192
        assert adapter.layout.value_dim == 4096


@pytest.mark.parametrize("heads", [8, 16])  # type: ignore[misc]
def test_reference_attention_groups(heads: int) -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5.beam_state import reference_decode

    q = torch.randn(3, heads, 256)
    pk, pv = torch.randn(2, 7, 2, 256)
    k, v = torch.randn(2, 3, 2, 2, 256)
    actual = reference_decode(q, pk, pv, k, v, 1 / 16)

    def expand(p: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return torch.cat([p.expand(3, -1, -1, -1), s], 1).repeat_interleave(heads // 2, dim=2)

    logits = torch.einsum("bhd,bthd->bht", q, expand(pk, k)) / 16
    expected = torch.einsum("bht,bthd->bhd", logits.softmax(-1), expand(pv, v))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("rows", [None, 2560, 32])  # type: ignore[misc]
@pytest.mark.parametrize("existing", [False, True])  # type: ignore[misc]
def test_capture_rewinds_moe_index_on_failure(rows: int | None, existing: bool) -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5.beam_state import capture_context

    ctx = NS(moe_layer_index=7)
    if existing:
        ctx.max_tokens_across_pcp = 4096
    before = vars(ctx).copy()
    with (
        pytest.raises(RuntimeError, match="abort"),
        capture_context(ctx, local_rows=rows) as rewind,
    ):
        if rows is not None:
            assert ctx.max_tokens_across_pcp == rows
        ctx.moe_layer_index += 40
        rewind()
        assert ctx.moe_layer_index == 7
        ctx.moe_layer_index += 12
        raise RuntimeError("abort")
    assert vars(ctx) == before


def test_factory_restores_after_load_failure() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from vllm_gr.v1.worker.npu.v2.qwen3_5_moe.experts import _bind_factory

    def factory(**kwargs: object) -> dict[str, object]:
        return kwargs

    module = NS(FusedMoEFactory=factory)
    with pytest.raises(RuntimeError, match="abort"), _bind_factory(module):
        assert module.FusedMoEFactory(hidden_size=1) == {"hidden_size": 1}
        with ThreadPoolExecutor(max_workers=1) as pool:
            values = {"hidden_size": 2048, "num_experts": 256}
            assert pool.submit(module.FusedMoEFactory, **values).result() == values
        raise RuntimeError("abort")
    assert module.FusedMoEFactory is factory


def test_cache_context_does_not_invent_manager(config: NS) -> None:
    runner = NS(vllm_config=config)
    with resolve_beam_adapter(config).cache_context(runner):
        assert runner.pcp_manager is None
    assert not hasattr(runner, "pcp_manager")


@pytest.mark.parametrize("rank", [-1, 4])  # type: ignore[misc]
def test_invalid_partition_rank(rank: int) -> None:
    with pytest.raises(ValueError, match="rank"):
        BeamPartition(128, NS(world_size=4, rank_in_group=rank))


@pytest.mark.parametrize("size", [1, 2, 4, 8])  # type: ignore[misc]
@pytest.mark.parametrize("mode", ["tp", "tp_sp"])  # type: ignore[misc]
def test_parallel_modes(config: NS, size: int, mode: str) -> None:
    hf = config.model_config.hf_config
    del hf.qwen35_head_tp4
    hf.gr_qwen35_parallel = mode
    config.parallel_config.prefill_context_parallel_size = size
    config.parallel_config.world_size = size
    validate_gr_execution_runtime(config)
    spec = resolve_beam_adapter(config)
    assert dict(spec.capabilities.parallel_sizes)["prefill_context_parallel_size"] == size
    adapter = spec.create()
    assert adapter.partition is None
    if size > 1:
        assert adapter.size == size
        assert adapter.sequence_parallel == (mode == "tp_sp")
    for rank in range(size):
        layout = ParallelLayout(size, rank, mode == "tp_sp")
        for n in (10240, 128):
            assert layout.rows(n) == (n // size if mode == "tp_sp" else n)
        assert layout.head_slice(16) == (rank * (16 // size), 16 // size)
        assert layout.head_slice(32) == (rank * (32 // size), 32 // size)
        assert layout.head_slice(2) == (rank * 2 // size, max(1, 2 // size))


@pytest.mark.parametrize("size,mode", [(3, "tp"), (16, "tp_sp"), (2, "sp"), (4, True)])  # type: ignore[misc]
def test_invalid_parallel_mode(config: NS, size: int, mode: str | bool) -> None:
    hf = config.model_config.hf_config
    del hf.qwen35_head_tp4
    hf.gr_qwen35_parallel = mode
    config.parallel_config.prefill_context_parallel_size = size
    assert resolve_beam_adapter(config) is None
    with pytest.raises(ValueError):
        validate_gr_execution_runtime(config)


def test_legacy_and_explicit_mode_are_mutually_exclusive(config: NS) -> None:
    config.model_config.hf_config.gr_qwen35_parallel = "tp"
    assert resolve_beam_adapter(config) is None


@pytest.mark.parametrize("size", [2, 4, 8])  # type: ignore[misc]
def test_replica_mapping_matches_unsharded_gqa(size: int) -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5.beam_state import reference_decode

    q = torch.randn(3, 16, 16)
    pk, pv = torch.randn(2, 7, 2, 16)
    k, v = torch.randn(2, 3, 2, 2, 16)
    actual = []
    for rank in range(size):
        layout = ParallelLayout(size, rank, True)
        actual.append(
            reference_decode(
                layout.shard(q, 16, 1),
                layout.shard(pk, 2, 1),
                layout.shard(pv, 2, 1),
                layout.shard(k, 2, 2),
                layout.shard(v, 2, 2),
                0.25,
            )
        )
    torch.testing.assert_close(torch.cat(actual, 1), reference_decode(q, pk, pv, k, v, 0.25))


def test_bad_shards() -> None:
    layout = ParallelLayout(8, 1, True)
    with pytest.raises(ValueError, match="row"):
        layout.rows(127)
    with pytest.raises(ValueError, match="Head"):
        layout.head_slice(6)
    with pytest.raises(ValueError, match="Projection"):
        layout.shard(torch.ones(3), 16)


@pytest.mark.parametrize("size", [2, 4, 8])  # type: ignore[misc]
def test_packed_gdn_and_gqa_weight_slices(size: int) -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5_moe.weights import gdn_weights, gqa_weights

    def rows(n: int) -> torch.Tensor:
        return torch.arange(n, dtype=torch.int16)[:, None].expand(n, 2048)

    layer = NS(
        gqa_interleaved_layout=False,
        in_proj_qkvz=NS(weight=rows(12288)),
        in_proj_ba=NS(weight=rows(64)),
        conv1d=NS(weight=torch.arange(8192)[:, None].expand(8192, 4), bias=None),
        A_log=torch.arange(32),
        dt_bias=torch.arange(32),
        out_proj=NS(weight=rows(4096).T),
        qkv_proj=NS(weight=rows(9216)),
        o_proj=NS(weight=rows(4096).T),
    )
    for rank in range(size):
        layout = ParallelLayout(size, rank, True)
        qkvz, gates, conv, al, dt, wo = gdn_weights(layer, layout)

        def expected(counts: list[int]) -> torch.Tensor:
            pieces = torch.arange(sum(counts)).split(counts)
            return torch.cat([x.chunk(size)[rank] for x in pieces])

        assert torch.equal(qkvz[:, 0], expected([2048, 2048, 4096, 4096]))
        assert torch.equal(gates[:, 0], expected([32, 32]))
        assert torch.equal(conv[0], expected([2048, 2048, 4096]))
        assert torch.equal(al, dt) and torch.equal(dt, expected([32]))
        assert torch.equal(wo[0], expected([4096]))
        qkv, out = gqa_weights(layer, layout)
        kv = torch.arange(512).chunk(2)[rank // (size // 2)]
        assert torch.equal(qkv[:, 0], torch.cat([expected([8192]), kv + 8192, kv + 8704]))
        assert torch.equal(out[0], wo[0])


def test_shared_xattention_pages() -> None:
    device = torch.device("cpu")
    pages, lengths, steps = xattention_decode_metadata(10240, 128, 2, device)
    assert pages.tolist() == [list(range(80))]
    assert lengths.tolist() == [10240]
    assert steps.tolist() == [2]
    with pytest.raises(ValueError, match="page-aligned"):
        xattention_decode_metadata(10239, 128, 1, device)


def _launch_plan(*args: str) -> subprocess.CompletedProcess[str]:
    root = Path(__file__).resolve().parents[3]
    script = root / "benchmarks/qwen/run_qwen3_5_moe_a5.sh"
    return subprocess.run(
        ["bash", str(script), "--plan", *args],
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


@pytest.mark.parametrize("size", [1, 2, 4, 8])  # type: ignore[misc]
def test_launcher_operator_policy(size: int) -> None:
    devices = ",".join(map(str, range(size)))
    result = _launch_plan("--devices", devices)
    assert result.returncode == 0, result.stderr
    mode = "tp_sp" if size > 1 else "tp"
    assert f"cards={size} parallel={mode} xa=1 ag={int(size > 1)}" in result.stdout
    pure_tp = _launch_plan("--devices", devices, "--disable-sp")
    assert pure_tp.returncode == 0, pure_tp.stderr
    assert "parallel=tp xa=1 ag=0" in pure_tp.stdout


@pytest.mark.parametrize(  # type: ignore[misc]
    "args",
    [
        ("--devices", "0,0"),
        ("--devices", "0,1,2"),
        ("--devices", "0", "--enable-sp"),
        ("--devices", "0,1", "--tp", "4"),
    ],
)
def test_launcher_rejects_invalid_layout(args: tuple[str, ...]) -> None:
    assert _launch_plan(*args).returncode == 2


@pytest.mark.parametrize("size", [2, 4, 8])  # type: ignore[misc]
def test_fuse_only_sp_prefill(size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    hidden = torch.ones(2, 3)
    weight = torch.ones(4, 3)
    gathered = hidden.repeat(size, 1)
    expected = gathered @ weight.t()
    fused = Mock(return_value=(expected, gathered))
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu_all_gather_base_mm=fused))
    monkeypatch.setattr(collectives, "AG", "1")
    state = NS(
        layout=NS(split_rows=True),
        size=size,
        prefill=True,
        _q35_hcom="group",
        gather=Mock(return_value=gathered),
    )
    result, rows = collectives.project(state, hidden, weight, True)
    assert result is expected and rows is gathered
    assert fused.call_args.args[2:] == ("group", size)
    state.gather.assert_not_called()

    state.prefill = False
    result, _ = collectives.project(state, hidden, weight, True)
    torch.testing.assert_close(result, expected)
    state.gather.assert_called_once_with(hidden)

    state.layout.split_rows = False
    state.prefill = True
    result, _ = collectives.project(state, hidden, weight, True)
    torch.testing.assert_close(result, hidden @ weight.t())
    fused.assert_called_once()
    state.gather.assert_called_once()
