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

Run one command at a time. Add `--plan` to inspect the policy without
initializing the NPU. The launcher infers TP from `--devices`. An explicit
`--tp N` must match the number of distinct IDs. With neither option it uses
four devices. Use explicit device IDs on shared hosts.

### Choose who owns parallelism

| Launcher options (multi-device) | Model parallelism | Routed expert weights | Decode rows at the LM head |
| --- | --- | --- | --- |
| `--backend native` (default) | Ascend TP + FlashComm1 SP + EP | Sharded by expert | All beams on each rank, sharded vocabulary |
| `--backend native --disable-sp` | Native TP only | TP-sharded matrices | All beams on each rank, sharded vocabulary |
| `--backend replicated` | Native TP weights, GR row split and Ascend SP collectives | All experts local | Local beam rows, full vocabulary |
| `--backend replicated --disable-sp` | Native TP projections | All experts local | All beams, full vocabulary |

`--enable-sp` and `--disable-sp` override `Q35_PARALLEL=tp_sp` or `tp`.
`--backend` overrides `Q35_BACKEND`. The single-device path stays TP1 without
SP or EP. PCP, DCP, PP and DP remain one. Do not allocate a PCP group for TP.

```bash
# Native FlashComm1 + expert parallelism
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 4,5,6,7
# Native tensor parallelism without SP or EP
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 4,5,6,7 --disable-sp
# Opt back into the replicated-expert and fused projection path
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 4,5,6,7 --backend replicated
```

With native SP, the launcher enables expert parallelism and FlashComm1
together. Ascend owns the entry row split, per-layer gathers and reductions,
expert dispatch and final row restoration. The GR adapter passes complete
inputs into the model, calls the loaded parallel projections and receives
complete hidden rows. It does not gather candidates a second time. The worker
checks the loaded decoder and expert layout before capture. A mismatch stops
the run instead of silently falling back to a different policy.

For direct Python callers, pass the device count as `tensor_parallel_size`
and set `hf_overrides["gr_qwen35_parallel"]` to `native_tp_sp` with
`enable_expert_parallel=True` and `additional_config["enable_flashcomm1"]=True`,
or `native_tp` with both disabled. The previous `tp` and `tp_sp` overrides
continue to select the replicated implementation on multiple devices.

Ascend 0.34.0rc1 requires EP for FlashComm1 on MoE models. When all experts
are local, keep FlashComm1 off. With replicated SP, GR splits rows once
at the model input. On four ranks, the first local Decode rows correspond
to global beams 0, 32, 64 and 96. Each rank projects its own 32 rows
against the full vocabulary and applies the constraint locally. GR packs
candidate IDs, score bits and masks, then gathers them in beam order on
the vLLM TP group before advancing the global search.

The launcher and model spec use `MoEParallelPolicy` to decide who splits
rows and whether to enable EP. On the worker, `TensorParallelContext`
binds the policy to `get_tp_group()`. Replicated SP uses Ascend's
`sp_all_gather` before unfused projections and `sp_reduce_scatter` after
the local output matrix multiply. In TP-only mode the loaded row-parallel
linear performs the reduction. Do not add another sum after that linear.
The optional fused Prefill operations use the same TP group.

| TP | GQA Q/KV heads per rank | GDN K/V heads | SP Prefill/Decode rows |
| --- | --- | --- | --- |
| 1 | 16/2 | 16/32 | 10240/128 |
| 2 | 8/1 | 8/16 | 5120/64 |
| 4 | 4/1 | 4/8 | 2560/32 |
| 8 | 2/1 | 2/4 | 1280/16 |

The SP counts describe rows at normalization and MoE. Attention operates on
all rows for each rank's heads. Neighboring ranks share a KV head when TP
exceeds two. SP does not create independent Beam searches.

Both policies use XAttention for GQA Decode by default and retain the GDN
and GQA parent histories. The replicated TP+SP option additionally enables
fused Prefill AllGather + MatMul (`Q35_AG=1`) and packs GDN Decode projections
(`Q35_PACK_DECODE=1`). Set either to zero to disable it. The native backend
disables GR's explicit communication fusions and projection packing. The
vendor parallel linears and decoder own these operations.

### Beam execution and shape constraints

Both Qwen adapters use the OneRec GR dispatch, constraint backend, Beam
advance and terminal output. The NPU worker prepares stage inputs and
projects the selected hidden rows. The adapter binds hybrid attention and
parent-indexed GDN and GQA history. This path does not use OneRec's paged
suffix reorder or xLLM Beam decision kernel.

The worker's AscendGraphManager owns warmup, ACL capture, static inputs,
replay and teardown for both paged Beam and hybrid models. Paged Beam uses
startup capture. Hybrid graphs are captured in order on the first real
request because Decode reads its predecessors' device addresses. The worker
copies new parent indices into stable buffers on every Decode. Changing the
prompt length, fixed width or attention mode invalidates the whole set.
Weight or cache replacement also releases all three graphs.

The examples use the GR Prefill and Beam graph flags. Enable both for
graph execution or disable both for eager forwards. Decode graph replay
requires a captured Prefill. LM head, constraints and Beam selection remain
outside the model graphs.

The MoE driver defaults to one cold request, 10,240 input tokens (including
the SID begin token), fixed Beam128 and three SID selections. Set
`Q35_INPUT_LEN` (2..10240) and `Q35_BEAM_WIDTH` (1..128) to select another
fixed shape. Both dimensions must divide evenly across SP ranks. XAttention
128 requires Beam128 and a prompt length divisible by 128. Use
`VLLM_GR_QWEN35_XATTENTION=0` for reference Decode with other shapes.
These options do not enable dynamic Beam schedules.

The driver uses a synthetic prompt. Read `PERF` as P50 and P95 in milliseconds
after five warmup calls and 30 measured calls. These timings do not measure
recommendation quality. Check the native layout log for TP, SP, EP and the
number of validated layers on each rank. The first ACL graph replay of each
stage is logged at INFO. Its local row count is the model input size. Native
SP splits rows *inside* the model, so all 128 Decode rows appear at its
boundary. The replicated SP path splits them before model entry. Enable
debug logging to inspect subsequent replays. After timing, the MoE driver
prints one `Q35_GRAPH` report per worker. With five warmups and 30 timed calls,
expect 35 replays for each of stages 0, 1 and 2, and 60 timed Decode replays
per worker (70 including warmup).
