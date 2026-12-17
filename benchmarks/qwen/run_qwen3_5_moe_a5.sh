#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
set -eo pipefail
cd "$(dirname "$0")/../.."
r=$PWD
die() { echo "$*" >&2; exit 2; }
plan=0
while (( $# )); do
    case "$1" in
        --backend) Q35_BACKEND=${2:?Missing parallel backend}; shift 2 ;;
        --tp) Q35_CARDS=${2:?Missing TP degree}; shift 2 ;;
        --devices) Q35_DEVICES=${2:?Missing device list}; shift 2 ;;
        --enable-sp) Q35_PARALLEL=tp_sp; shift ;;
        --disable-sp) Q35_PARALLEL=tp; shift ;;
        --plan) plan=1; shift ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
if [[ -n ${Q35_DEVICES:-} ]]; then
    [[ $Q35_DEVICES =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] || die "Invalid NPU IDs"
    IFS=, read -ra ids <<< "$Q35_DEVICES"
    seen=,
    for id in "${ids[@]}"; do
        [[ $seen != *",$id,"* ]] || die "Repeated NPU ID: $id"
        seen+="$id,"
    done
    [[ ${Q35_CARDS:-${#ids[@]}} == "${#ids[@]}" ]] || die "TP degree and device count differ"
    Q35_CARDS=${#ids[@]}
fi
export Q35_CARDS=${Q35_CARDS:-4}
case "$Q35_CARDS" in
    1) devices=${Q35_DEVICE:-0}; default_mode=tp ;;
    2) devices=0,1; default_mode=tp_sp ;;
    4) devices=0,1,2,3; default_mode=tp_sp ;;
    8) devices=0,1,2,3,4,5,6,7; default_mode=tp_sp ;;
    *) echo "Q35_CARDS must be 1, 2, 4 or 8" >&2; exit 2 ;;
esac
export Q35_PARALLEL=${Q35_PARALLEL:-$default_mode}
case "$Q35_PARALLEL" in
    tp|tp_sp) ;;
    *) echo "Q35_PARALLEL must be tp or tp_sp" >&2; exit 2 ;;
esac
export ASCEND_RT_VISIBLE_DEVICES=${Q35_DEVICES:-$devices}
if [[ $Q35_CARDS == 1 ]]; then
    [[ $Q35_PARALLEL == tp ]] || die "SP needs at least two NPUs"
    [[ $ASCEND_RT_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || die "Expected one NPU ID"
    unset RANK_TABLE_FILE
fi

export Q35_BACKEND=${Q35_BACKEND:-native}
case "$Q35_BACKEND" in
    native|replicated) ;;
    *) die "Q35_BACKEND must be native or replicated" ;;
esac
flashcomm=0
if [[ $Q35_BACKEND == native && $Q35_PARALLEL == tp_sp ]]; then flashcomm=1; fi
export VLLM_ASCEND_ENABLE_FLASHCOMM1=$flashcomm

# Select operators by execution mode. Single-device and sharded adapters
# currently consume different XAttention flags.
xa=${VLLM_GR_QWEN35_XATTENTION:-1}
if [[ $Q35_CARDS == 1 ]]; then xa=${Q35_SINGLE_XA:-$xa}; fi
export VLLM_GR_QWEN35_XATTENTION=$xa GR_QWEN3_5_XATTENTION=$xa GR_QWEN3_5_EAGER=0
export Q35_FAST_H=${Q35_FAST_H:-0} Q35_GATE8=${Q35_GATE8:-0}
export Q35_RS=${Q35_RS:-0} Q35_PACK_DECODE=${Q35_PACK_DECODE:-1}
export Q35_AG=${Q35_AG:-1}
if [[ $Q35_BACKEND == native ]]; then
    export Q35_AG=0 Q35_RS=0 Q35_PACK_DECODE=0
elif [[ $Q35_PARALLEL == tp ]]; then
    Q35_AG=0
fi
[[ $xa =~ ^[01]$ && $Q35_AG =~ ^[01]$ ]] || die "Expected 0 or 1 for XAttention and Q35_AG"
echo "Q35_PLAN devices=$ASCEND_RT_VISIBLE_DEVICES cards=$Q35_CARDS parallel=$Q35_PARALLEL xa=$xa ag=$Q35_AG backend=$Q35_BACKEND ep=$flashcomm flashcomm=$flashcomm"
if (( plan )); then exit 0; fi

: "${Q35_MODEL:?Set Q35_MODEL to the 35B checkpoint}"
: "${Q35_ARTIFACT:?Set Q35_ARTIFACT to the video table directory}"
runtime=${CONDA_PREFIX:?Activate the A5 environment}
ops=${Q35_OPS_ROOT:-$runtime/opt/qwen35}
assets=$ops/qwen
# shellcheck source=/dev/null
source "${Q35_CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
ir_env=${Q35_IR_ENV:-$ASCEND_TOOLKIT_HOME/share/info/ascendnpu-ir/bin/set_env.sh}
# shellcheck source=/dev/null
if [[ -r $ir_env ]]; then source "$ir_env"; fi
# shellcheck source=/dev/null
source "${Q35_ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}" --cxx_abi=1
export PATH="$runtime/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$assets/native:$runtime/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$r:${PYTHONPATH:-}"
vendors=()
if [[ $xa == 1 ]]; then
    vendors+=("$assets/xa128/opp-xa256/vendors/custom_xllm_math")
fi
if [[ $Q35_CARDS != 1 && $Q35_FAST_H == 1 ]]; then
    fla=$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("fla_npu").origin).parent / "opp/vendors/fla_npu_transformer")')
    vendors+=("$fla")
fi
vendors+=("$ops/opp-v034-a5/vendors/custom_transformer")
for vendor in "${vendors[@]}"; do
    [[ -d "$vendor/op_api/lib" ]] || { echo "Missing operator library directory: $vendor" >&2; exit 2; }
    export LD_LIBRARY_PATH="$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
    export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
done
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 VLLM_ENABLE_V1_MULTIPROCESSING=0
export HCCL_CONNECT_TIMEOUT=180 HCCL_OP_EXPANSION_MODE=CCU_MS
if [[ "$Q35_CARDS" != 1 ]]; then
    rank_dir=$(mktemp -d)
    export RANK_TABLE_FILE="$rank_dir/rank.json"
    trap 'rm -f -- "$rank_dir/rank.json"; rmdir -- "$rank_dir"' EXIT
    python - <<'PY'
import json
import os
from pathlib import Path

root = json.loads(Path(os.getenv("Q35_HCCL_ROOT", "/etc/hccl_rootinfo.json")).read_text())
ids = [int(x) for x in os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")]
size = int(os.environ["Q35_CARDS"])
if size not in (2, 4, 8) or len(ids) != size or len(set(ids)) != size or min(ids) < 0:
    raise ValueError(f"Q35_DEVICES must select {size} distinct NPU IDs")
ranks = [x for x in root["rank_list"] if int(x["device_id"]) in ids]
by_id = {int(x["device_id"]): x for x in ranks}
if len(ranks) != size or set(by_id) != set(ids):
    raise ValueError("HCCL root must list each selected local device exactly once")
ranks = [by_id[i] for i in ids]
for rank, entry in enumerate(ranks):
    entry["rank_id"] = rank
    entry["level_list"] = [v for v in entry["level_list"] if v["net_layer"] == 0]
    if not entry["level_list"]:
        raise ValueError(f"Missing local link for rank {rank}")
root.update(rank_list=ranks, rank_count=size)
Path(os.environ["RANK_TABLE_FILE"]).write_text(json.dumps(root))
PY
fi
python -u benchmarks/qwen/benchmark_qwen3_5_moe.py
