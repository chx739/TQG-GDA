#!/usr/bin/env bash
set -euo pipefail

SCDA_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "${SCDA_PYTHON:-/home/hxchen/anaconda3/envs/bfn4jet/bin/python}" -IB "$SCDA_ROOT/scripts/scda_entry.py" "$@"
