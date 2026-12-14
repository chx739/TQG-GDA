#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
umask 077
for phase in stage0 stage05; do
  (cd "$phase" && "${PYTHON:-python3}" -B -m pytest -v -p no:cacheprovider probe_cases.py stats0_cases.py)
done
