#!/usr/bin/env bash
set -euo pipefail
s9_dir=$(cd -- "$(dirname -- "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec /home/hxchen/anaconda3/bin/python -B -u "$s9_dir/scripts/s9_run.py" "$@"
