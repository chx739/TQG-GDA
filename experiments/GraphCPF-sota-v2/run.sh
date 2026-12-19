#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PYTHONPATH=/root/autodl-tmp/graphcpf-sota-deps
runner=(/root/miniconda3/envs/gda/bin/python -B -m src.pipeline_v2)
case "${1:-}" in
  preflight|prepare-sources|run|freeze|score|verify|-h|--help) exec "${runner[@]}" "$@" ;;
esac
ds=${1:?dataset}
gpu=${2:?physical GPU index}
workers=${3:-4}
work=${4:-/root/autodl-tmp/graphcpf-sota-v2-runs/$ds}
common=(--dataset "$ds" --raw-dir "/root/autodl-tmp/datasets/$ds" --work-dir "$work")
"${runner[@]}" preflight "${common[@]}"
"${runner[@]}" prepare-sources "${common[@]}"
"${runner[@]}" run "${common[@]}" --gpu-index "$gpu" --sources 0,1,2,3 --workers "$workers"
"${runner[@]}" freeze --work-dir "$work"
