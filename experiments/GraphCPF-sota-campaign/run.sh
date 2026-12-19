#!/usr/bin/env bash
# One dataset, one selected physical GPU, one fresh run directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
ds=${1:?dataset}
gpu=${2:?physical GPU index}
workers=${3:-2}
work=${4:-/root/autodl-tmp/graphcpf-sota-runs/$ds}
raw=/root/autodl-tmp/datasets/$ds
export PYTHONPATH=/root/autodl-tmp/graphcpf-sota-deps
runner=(/root/miniconda3/envs/gda/bin/python -B -m src.pipeline_sota)
common=(--dataset "$ds" --raw-dir "$raw" --work-dir "$work")
"${runner[@]}" preflight "${common[@]}"
"${runner[@]}" prepare-sources "${common[@]}"
"${runner[@]}" run "${common[@]}" --gpu-index "$gpu" --sources 0,1,2,3 --workers "$workers"
"${runner[@]}" freeze --work-dir "$work"
"${runner[@]}" score "${common[@]}"
"${runner[@]}" verify "${common[@]}"
