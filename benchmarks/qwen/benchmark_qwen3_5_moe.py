# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
import importlib.metadata as im
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

import vllm
from vllm.inputs import tokens_input

import vllm_gr
from vllm_gr.entrypoints.gr import GRLLM
from vllm_gr.platforms.ascend.beam.parallel import MoEParallelPolicy
from vllm_gr.sampling_params import BeamSearchParams


def main():
    print("RUNTIME", vllm.__version__, im.version("vllm-ascend"), vllm_gr.__file__, sys.executable)
    cards = int(os.environ.get("Q35_CARDS", "4"))
    mode = os.environ.get("Q35_PARALLEL", "tp" if cards == 1 else "tp_sp")
    if cards not in (1, 2, 4, 8) or mode not in ("tp", "tp_sp"):
        raise ValueError("Expected Q35_CARDS=1/2/4/8 and Q35_PARALLEL=tp/tp_sp")
    backend = os.environ.get("Q35_BACKEND", "native")
    if backend not in ("native", "replicated") or (cards == 1 and mode != "tp"):
        raise ValueError("Expected native or replicated backend; SP requires multiple NPUs")
    parallel = MoEParallelPolicy(cards, mode == "tp_sp", backend == "native" and cards > 1)
    policy = f"native_{mode}" if parallel.native else mode
    print(
        "Q35_CONFIG",
        "TP",
        cards,
        "SP",
        cards if mode == "tp_sp" else 1,
        "EP",
        parallel.ep_size,
        "policy",
        policy,
    )
    length = int(os.environ.get("Q35_INPUT_LEN", "10240"))
    width = int(os.environ.get("Q35_BEAM_WIDTH", "128"))
    if not 2 <= length <= 10240 or not 1 <= width <= 128:
        raise ValueError("Expected 2..10240 input tokens and a fixed width of 1..128")
    if mode == "tp_sp" and (length % cards or width % cards):
        raise ValueError("SP needs equal nonempty prompt and Beam shards")
    xa_flag = "GR_QWEN3_5_XATTENTION" if cards == 1 else "VLLM_GR_QWEN35_XATTENTION"
    if os.environ.get(xa_flag) == "1" and (length % 128 or width != 128):
        raise ValueError("XAttention 128 requires a page-aligned prompt and Beam128")
    print("Q35_INPUT", length, "BEAM", width)
    art = Path(os.environ["Q35_ARTIFACT"]).resolve()
    m = json.loads((art / "qwen-sid-map.json").read_text())
    table = {
        "path": str(art / "qwen-sid-table.safetensors"),
        "format": "constraint_table_v1",
        "backend": "npu",
        "max_top_k": 128,
        "digests": {"artifact": m["artifact_digest"], "tokenizer": m["tokenizer_digest"]},
    }
    gr = {
        "beam_graph_enabled": True,
        "prefill_graph_enabled": True,
        "worker_decision": True,
        "beam_width": [width] * 3,
        "candidate_width": [width] * 3,
        "max_decode_steps": 3,
        "constraint_mode": "table",
        "constraint_table": table,
        "beam_batch_sizes": [1],
    }
    params = BeamSearchParams(
        beam_width=width,
        max_tokens=5,
        temperature=0.0,
        ignore_eos=True,
        include_stop_str_in_output=True,
        begin_token=m["begin_token"],
        end_token=m["end_token"],
    )
    prompt = random.Random(42).choices(range(1000, 100000), k=length - 1)
    with GRLLM(
        additional_config={
            "multistream_overlap_shared_expert": True,
            "enable_flashcomm1": parallel.native_sp,
        },
        enable_expert_parallel=parallel.ep_size > 1,
        model=os.environ["Q35_MODEL"],
        gr=gr,
        attention_config={"backend": "CUSTOM"},
        hf_overrides={"gr_qwen35_parallel": policy},
        tensor_parallel_size=cards,
        dtype="bfloat16",
        language_model_only=True,
        enforce_eager=False,
        async_scheduling=True,
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        mamba_cache_mode="none",
        max_model_len=10248,
        max_num_batched_tokens=10248,
        max_num_seqs=128,
        max_logprobs=128,
        gpu_memory_utilization=0.76,
        kv_cache_memory_bytes=4294967296,
    ) as llm:
        times = []
        for i in range(-5, 30):
            t = time.perf_counter()
            out = llm.beam_search([tokens_input(prompt.copy())], params, output_mode="full")[
                0
            ].sequences
            ms = (time.perf_counter() - t) * 1000
            beams = [(list(s.tokens[-5:]), float(s.cum_logprob)) for s in out]
            assert len({tuple(x) for x, y in beams if y > -1e10}) == width
            print("Q34_RESULT", json.dumps({"run": i, "e2e_ms": ms, "beams": beams}))
            if i >= 0:
                times.append(ms)
        print(
            "PERF",
            statistics.median(times),
            statistics.quantiles(times, n=100, method="inclusive")[94],
        )
        stats = llm.llm_engine.collective_rpc("get_gr_beam_graph_runtime_stats")
        for rank, report in enumerate(stats):
            print("Q35_GRAPH", rank, json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
