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
`qwen/xa128/opp-xa256/vendors/custom_xllm_math`. FLA NPU is optional.
The matching xLLM `custom_ops_lib` Python extension must be importable by
the active interpreter and expose `x_attention`. If installed outside the
environment, add its directory to `PYTHONPATH`. Use `Q35_CANN_ENV`,
`Q35_ATB_ENV` or `Q35_HCCL_ROOT` to override the runtime script paths or
the local HCCL topology file.

```bash
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 0
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 0,1
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 0,1,2,3
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 0,1,2,3,4,5,6,7
```

Run one command at a time. Use `--plan` to print the operator policy without
loading weights or initializing an NPU. The launcher infers the degree from
`--devices`. An explicit `--tp N` must match the number of distinct IDs. With
neither option it uses four devices. Single-device runs use TP1. Multi-device
runs default to TP+SP. Use `--disable-sp` for pure TP or `--enable-sp` to
override `Q35_PARALLEL=tp`. The corresponding environment variables are
`Q35_CARDS`, `Q35_DEVICES` and `Q35_PARALLEL`.

The driver passes the device count as `tensor_parallel_size` and leaves PCP,
DCP, PP and DP at one with EP disabled. The native TP group owns the collectives.
vLLM loads rank-local GQA and GDN weights. The model retains full BF16 experts,
embeddings and LM heads on each rank to keep different SP rows independent.
Older launchers that set TP1 with PCP greater than one are incompatible.

In TP4+SP4 Decode, local row 0 corresponds to global beam rows 0, 32, 64
and 96 on the four ranks. Concatenating vocabulary shards at that point
would combine scores from different beams. Each rank projects its own 32
rows against the complete vocabulary and applies the constraint locally.
Ranks then gather the candidates in beam order for a single global search.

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
two. SP splits rows within the block. It does not partition the Beam search.

All degrees use XAttention for both GQA Decode steps. The shared prompt must
fill whole 128-token pages. Multi-device runs pack the GDN Decode projections
and use native GDN state updates by default. The shared expert can overlap
with routed experts. TP+SP fuses AllGather and MatMul during Prefill on
2, 4 and 8 devices. Set `Q35_AG=0` for a same-layout comparison with separate
operations. Decode gathers rows before the projection. Pure TP and single
device runs skip the input gather.

### Beam execution and shape constraints

Both Qwen adapters use the OneRec GR dispatch, constraint backend, Beam
advance and terminal output. The NPU worker prepares stage inputs and
projects the selected hidden rows. Only the adapter owns hybrid attention,
its parent-indexed GDN and GQA history, and model graph capture. This path
does not use OneRec's paged suffix reorder or xLLM Beam decision kernel.
Single-device and sharded models share one graph implementation. A change
to the prompt length, fixed width or attention mode replaces the capture set.

The MoE driver defaults to one cold request, 10,240 input tokens (including
the SID begin token), fixed Beam128 and three SID selections. Set
`Q35_INPUT_LEN` (2..10240) and `Q35_BEAM_WIDTH` (1..128) to select another
fixed shape. Both dimensions must divide evenly across SP ranks. XAttention
128 requires Beam128 and a prompt length divisible by 128. Use
`VLLM_GR_QWEN35_XATTENTION=0` for reference Decode with other shapes.
These options do not enable dynamic Beam schedules.

The driver uses a synthetic prompt. Read `PERF` as P50 and P95 in milliseconds
after five warmup calls and 30 measured calls. These timings do not measure
recommendation quality. Enable debug logging to inspect graph replay.
