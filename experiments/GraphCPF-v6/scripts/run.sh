#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset PYTHONPATH PYTEST_ADDOPTS PYTEST_PLUGINS

runner="${GRAPHCPF_V6_PYTHON:-/home/hxchen/anaconda3/envs/bfn4jet/bin/python}"
if [[ "$#" -eq 0 ]]; then
    printf 'Usage: %s {pre-release|preflight|benchmark|formal|score|verify} [arguments]\n' "$0" >&2
    exit 2
fi
cd -- "$EXP_ROOT/../.."
case "$1" in
    pre-release) shift; exec "$runner" -sB "$EXP_ROOT/src/acceptance.py" "$@" ;;
    preflight) exec "$runner" -sB "$EXP_ROOT/src/preflight.py" "$@" ;;
    benchmark) exec "$runner" -sB "$EXP_ROOT/src/worker_entry.py" "$@" ;;
    formal) exec "$runner" -sB "$EXP_ROOT/src/launch.py" "$@" ;;
    score|verify) exec "$runner" -sB "$EXP_ROOT/src/worker_entry.py" "$@" ;;
    *) printf 'Unknown GraphCPF-v6 command %s\n' "$1" >&2; exit 2 ;;
esac
