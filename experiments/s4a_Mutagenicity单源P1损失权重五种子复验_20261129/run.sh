#!/usr/bin/env bash
set -euo pipefail
experiment=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$experiment/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "${S4A_PYTHON:-/home/hxchen/anaconda3/envs/bfn4jet/bin/python}" -u -m "experiments.${experiment##*/}.scripts.runner" "$@"
