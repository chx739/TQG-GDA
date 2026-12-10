#!/usr/bin/env bash
set -euo pipefail

exp_root="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

if [[ ${1:-} == formal ]]; then
  shift
  exec bash "$exp_root/scripts/formal.sh" "$@"
fi
exec "${GRAPHCPF_PYTHON:-/home/hxchen/anaconda3/envs/bfn4jet/bin/python}" -IB "$exp_root/src/graphcpf_entry.py" "$@"
