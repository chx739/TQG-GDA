#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ ${1:-} == check-design ]]; then shift; exec python3 -I -B src/check_design.py "$@"; fi
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1
unset PYTHONPATH PYTEST_ADDOPTS PYTEST_PLUGINS MKL_THREADING_LAYER
umask 077
exec /home/hxchen/anaconda3/envs/bfn4jet/bin/python -B -u src/entry.py "$@"
