#!/usr/bin/env bash
# One dataset, one selected physical GPU, one fresh run directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
ds=${1:?dataset}
gpu=${2:?physical GPU index}
workers=${3:-2}
work=${4:-/root/autodl-tmp/graphcpf-v15-runs/$ds}
raw=/root/autodl-tmp/datasets/$ds
unset PYTHONPATH
runner=(/root/miniconda3/envs/gda/bin/python -B -m src.pipeline_v15)
common=(--dataset "$ds" --raw-dir "$raw" --work-dir "$work")
"${runner[@]}" preflight "${common[@]}"
"${runner[@]}" prepare-sources "${common[@]}"
"${runner[@]}" adapt "${common[@]}" --gpu-index "$gpu" --sources 0,1,2,3 --seeds 0,1,2,3,4 --workers "$workers"
"${runner[@]}" freeze --work-dir "$work"
"${runner[@]}" score "${common[@]}"
"${runner[@]}" verify "${common[@]}"
