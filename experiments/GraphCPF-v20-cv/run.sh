#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /root/autodl-tmp/gcpf_cv_code
export DEPS=/root/autodl-tmp/graphcpf-sota-deps
export PYTHONPATH="/root/autodl-tmp/TQG-GDA-v19/experiments/GraphCPF-v19/src:$DEPS"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPYCACHEPREFIX=/dev/null/gcpf-cv TMPDIR=/root/autodl-tmp/gcpf_cv_runs
export JOBLIB_MULTIPROCESSING=0 LOKY_MAX_CPU_COUNT=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_CACHE_DISABLE=1 NVIDIA_TF32_OVERRIDE=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=''
unset PYTHONHOME PYTEST_ADDOPTS
py=/root/miniconda3/envs/gda/bin/python
if [[ ${1:-} == test ]]; then
    "$py" -B -s -m unittest discover -v -s . -p test_curves.py
    exec "$py" -B -s report.py --self-test
fi
exec "$py" -B -s -u entry.py "$@"
