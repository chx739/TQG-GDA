#!/usr/bin/env bash
set -euo pipefail
exp_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPYCACHEPREFIX=/dev/null
export CUDA_VISIBLE_DEVICES=""
exec /home/hxchen/anaconda3/bin/python -B -u "$exp_dir/scripts/s13b_run.py" "$@"
