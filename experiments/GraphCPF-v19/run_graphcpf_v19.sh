#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export REPO="${REPO:-$(cd -- "$here/../.." && pwd -P)}"
export DATA="${DATA:-/root/autodl-tmp/datasets}" OUT="${OUT:-/root/autodl-tmp/graphcpf-v19}"
if [[ -z "${PY:-}" ]]; then
  if [[ -x /root/miniconda3/envs/gda/bin/python ]]; then PY=/root/miniconda3/envs/gda/bin/python; else PY=$(command -v python3); fi
fi
export PY DEPS="${DEPS:-/root/autodl-tmp/graphcpf-sota-deps}"
export PYTHONPATH="$DEPS" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
# -B suppresses writes only. A character device cannot contain a cache tree.
export PYTHONPYCACHEPREFIX=/dev/null/graphcpf-v19
export JOBLIB_MULTIPROCESSING=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ -d /root/autodl-tmp ]]; then export TMPDIR=/root/autodl-tmp; fi
unset PYTHONHOME PYTEST_ADDOPTS
exec "$PY" -B -s "$here/src/cli.py" "$@"
