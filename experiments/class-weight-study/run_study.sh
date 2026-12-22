#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export REPO="${REPO:-$(cd -- "$here/../.." && pwd -P)}"
export DATA="${DATA:-/root/autodl-tmp/datasets}"
export OUT="${OUT:-/root/autodl-tmp/class-weight-study}"
if [[ -z "${PY:-}" ]]; then
  if [[ -x /root/miniconda3/envs/gda/bin/python ]]; then PY=/root/miniconda3/envs/gda/bin/python; else PY=$(command -v python3); fi
fi
if [[ -z "${DEPS:-}" && -d /root/autodl-tmp/graphcpf-sota-deps ]]; then DEPS=/root/autodl-tmp/graphcpf-sota-deps; fi
export PROFILE="${PROFILE-study}"
export PY DEPS="${DEPS:-}" PYTHONPATH="${DEPS:-}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPYCACHEPREFIX=/dev/null/class-weight-study
export JOBLIB_MULTIPROCESSING=0 LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_CACHE_DISABLE=1 NVIDIA_TF32_OVERRIDE=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ -d /root/autodl-tmp ]]; then export TMPDIR=/root/autodl-tmp; fi
unset PYTHONHOME PYTEST_ADDOPTS
exec "$PY" -B -s "$here/src/v20_cli.py" "$@"
