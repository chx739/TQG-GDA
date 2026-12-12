#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
case "${1:-check}" in
  check) python -B src/report.py ;;
  test) python -B -m pytest -p no:cacheprovider -v tests ;;
  replay)
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv
    python -B src/replay.py 2>&1 | diff -u reports/snapshot.txt -
    echo 'Snapshot matched (36 units)' ;;
  *) echo 'Usage: scripts/run.sh [check|test|replay]' >&2; exit 2 ;;
esac
