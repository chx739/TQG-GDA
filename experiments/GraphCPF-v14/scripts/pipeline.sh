#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export PYTHON=/root/miniconda3/envs/gda/bin/python PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_CACHE_DISABLE=1
if [[ $1 == automatic ]]; then
    mkdir -p logs/Mutagenicity
    log=logs/Mutagenicity/run.log
    (set -C; : > "$log")
    { "$PYTHON" -B -m src.pipeline14 "$@" && code=0 || code=$?
      echo "exit=$code"; exit "$code"; } 2>&1 | tee -a "$log"
else
    exec "$PYTHON" -B -m src.pipeline14 "$@"
fi
