#!/usr/bin/env bash
set -euo pipefail
experiment=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$experiment/../.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "${S5_PYTHON:-/home/hxchen/anaconda3/envs/bfn4jet/bin/python}" -B -u -m "experiments.${experiment##*/}.scripts.runner" "$@"
