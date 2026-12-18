#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
export PYTHON=${PYTHON:-/root/miniconda3/envs/gda/bin/python} PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_CACHE_DISABLE=1
case "${GRAPHCPF_DATASET:?}" in
    NCI1) index=0 ;;
    PROTEINS) index=1 ;;
    *) exit 2 ;;
esac
if [[ $1 == automatic || $1 == train-source || $1 == gpu ]]; then
    if [[ " $* " != *" --gpu-index "* && " $* " != *" --gpu-index="* ]]; then
        set -- "$@" --gpu-index "$index"
    fi
fi
if [[ $1 == automatic ]]; then
    mkdir -p logs/$GRAPHCPF_DATASET
    log=logs/$GRAPHCPF_DATASET/run.log
    (set -C; : > "$log")
    { "$PYTHON" -B datasets/ext/pipeline_ext.py "$@" && code=0 || code=$?
      echo "exit=$code"; exit "$code"; } 2>&1 | tee -a "$log"
else
    exec "$PYTHON" -B datasets/ext/pipeline_ext.py "$@"
fi
