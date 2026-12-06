#!/usr/bin/env bash
set -euo pipefail
s8b_dir=$(cd -- "$(dirname -- "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec /home/hxchen/anaconda3/bin/python -B -u "$s8b_dir/scripts/s8b_run.py" "$@"
