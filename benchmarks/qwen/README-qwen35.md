# Qwen3.5 hybrid Beam on Ascend A5

These offline examples require an installed vLLM 0.34 and matching Ascend
runtime. Use local text weights and a tokenizer-matched SID directory with
`qwen-sid-map.json` and `qwen-sid-table.safetensors`. The scripts do not
download weights or install vendor operators.

## Dense 0.8B

Set `GR_QWEN3_5_MODEL`, `GR_QWEN3_5_ARTIFACT` and `GR_QWEN3_5_OPP` (the
custom_transformer vendor directory). Run from the repository root.

```bash
GR_QWEN3_5_DEVICE=0 GR_QWEN3_5_EAGER=0 bash benchmarks/qwen/run_qwen3_5_a5.sh
```

## MoE 35B-A3B

Set `Q35_MODEL`, `Q35_ARTIFACT` and `Q35_OPS_ROOT`. The latter contains
`opp-v034-a5/vendors/custom_transformer`, `qwen/native` and, for XAttention,
`qwen/xa128/opp-xa256/vendors/custom_xllm_math`. The one- and four-device paths
also require FLA NPU. Set `Q35_CANN_ENV`, `Q35_ATB_ENV` or `Q35_HCCL_ROOT` if the
installed environment scripts or local HCCL topology file differ from the defaults.

```bash
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --tp 1 --devices 0
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --tp 2 --devices 0,1 --disable-sp
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --tp 4 --devices 0,1,2,3 --enable-sp
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --tp 8 --devices 0,1,2,3,4,5,6,7 --enable-sp
```

Run one command at a time. CLI flags override `Q35_CARDS`, `Q35_DEVICES` and
`Q35_PARALLEL=tp|tp_sp`. Without overrides the launcher uses four cards and SP.
Single-device execution treats both modes identically. Set `Q35_SINGLE_XA=0`
for single-device reference Decode. For each degree, the native TP size stays
at one so the loader keeps every expert on every device. The Python entrypoint
sets `hf_overrides={"gr_qwen35_parallel": mode}` and uses a PCP group of size
`cards` for model-owned collectives. Keep EP, PP, DP and DCP disabled.

| TP | GQA Q/KV heads per rank | GDN K/V heads | SP Prefill/Decode rows |
| --- | --- | --- | --- |
| 1 | 16/2 | 16/32 | 10240/128 |
| 2 | 8/1 | 8/16 | 5120/64 |
| 4 | 4/1 | 4/8 | 2560/32 |
| 8 | 2/1 | 2/4 | 1280/16 |

TP keeps all rows on each device and sums the partial output projections with
AllReduce. TP with SP gathers input rows for head-parallel projection and
reduce-scatters partial outputs before the replicated experts. Only SP gathers
rank-local Decode candidates. Adjacent TP ranks share a KV head when TP exceeds
two. The four-card fast path retains fused Prefill AllGather/MatMul with SP,
GDN gating, FLA state updates, packed Decode projections and XAttention.
Two and eight cards use standard collectives, native GDN gating and state
updates, and reference shared-prefix Decode. Validate on the target hardware
before drawing performance or quality conclusions.

The adapter accepts one cold request with 10,240 input tokens, a fixed width
of 128 and three SID selections. The driver uses a synthetic prompt. Read
`PERF` as P50 and P95 in milliseconds after five warmup calls and 30 measured
calls. These timings do not measure recommendation quality. The model captures
its own Prefill and two Decode graphs. Enable debug logging to inspect replay.
