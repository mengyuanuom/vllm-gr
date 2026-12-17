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
`qwen/xa128/opp-xa256/vendors/custom_xllm_math`.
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

### Parallel execution

The device list sets the TP degree. Multiple devices enable sequence
parallelism and expert parallelism by default. Use `--disable-sp` for
tensor parallelism alone. To keep all experts on each rank, pass
`--replicate-experts`. This requires enough memory on every selected
NPU to store the full expert weights. Use `--plan` to check placement
without loading weights.

```bash
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 4,5,6,7 --replicate-experts
```

For Python callers, pass the device count as `tensor_parallel_size` and
set `hf_overrides["gr_qwen35_parallel"]` to `tp` or `tp_sp`. Set
`hf_overrides["gr_replicate_experts"]` to `True` for local experts.
Enable both `enable_expert_parallel` and `additional_config["enable_flashcomm1"]`
only for `tp_sp` with sharded experts. FlashComm1 splits rows inside the
decoder. When experts are replicated, GR partitions the input rows and
gathers the constrained candidates on the TP group before Beam selection.

| TP | GQA Q/KV heads per rank | GDN K/V heads | SP Prefill/Decode rows |
| --- | --- | --- | --- |
| 1 | 16/2 | 16/32 | 10240/128 |
| 2 | 8/1 | 8/16 | 5120/64 |
| 4 | 4/1 | 4/8 | 2560/32 |
| 8 | 2/1 | 2/4 | 1280/16 |

The SP counts describe rows at normalization and MoE. Attention operates on
all rows for each rank's heads. Neighboring ranks share a KV head when TP
exceeds two. SP does not create independent Beam searches.

Dense and MoE models use the same GDN and GQA kernels on one or more ranks.
The Qwen3.5 layout records the local head counts. The projection helpers
choose local linear operations, native TP layers or fused collectives.
A single NPU needs no distributed group.

GQA Decode on the MoE launcher uses XAttention by default. With replicated experts, GDN packs
the Decode projections. With SP enabled as well, Prefill fuses AllGather
with the input projection.

The local expert policy selects a worker-specific vLLM loader before weights
are read. The native model owns the checkpoint keys and parameter storage.
The Beam decoder references its norms, projections, caches and MLPs. It uses
the Ascend decoder forward with Beam-aware attention modules, leaving the
original model and its forward methods available for ordinary execution.

### Beam execution and shape constraints

Qwen3.5 and OneRec run Prefill and every Decode through the same NPU
`execute_step()` and `_forward()`. They share graph dispatch, logits
projection, constraint selection, Beam advance and terminal output.
The worker prepares paged KV metadata for OneRec. For Qwen3.5 it binds
parent-indexed GDN and GQA history and checks rank-local output rows.
Hybrid history does not use paged suffix reorder or the xLLM Beam
decision kernel.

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
`GR_QWEN3_5_XATTENTION=0` for reference Decode with other shapes.
These options do not enable dynamic Beam schedules.

The driver uses a synthetic prompt. Read `PERF` as P50 and P95 in milliseconds
after five warmup calls and 30 measured calls. These timings do not measure
recommendation quality.
