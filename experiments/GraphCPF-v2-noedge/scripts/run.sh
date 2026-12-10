#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

if [[ ${1:-} == formal ]]; then
  shift
  exec "$EXP_ROOT/scripts/formal.sh" "$@"
fi

exec "${GRAPHCPF_PYTHON:-/home/hxchen/anaconda3/envs/bfn4jet/bin/python}" -IB "$EXP_ROOT/src/graphcpf_entry.py" "$@"
