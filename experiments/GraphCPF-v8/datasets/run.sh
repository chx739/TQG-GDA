#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1
export MKL_THREADING_LAYER=SEQUENTIAL
unset PYTHONPATH PYTEST_ADDOPTS PYTEST_PLUGINS V8_SNAPSHOT
py=/home/hxchen/anaconda3/envs/bfn4jet/bin/python
case "$GRAPHCPF_DATASET" in NCI1|PROTEINS) ;; *) exit 2;; esac
case "$1" in
automatic)
    [[ $# == 5 && $2 == --snapshot && $4 == --digest-dir ]]
    dir=logs/$GRAPHCPF_DATASET
    mkdir -p -- "$dir"
    [[ $(realpath "$dir") == "$PWD/$dir" ]]
    set -C
    exec 3>"$dir/run.log"
    set +e
    "$py" -B -u datasets/entry.py "$@" 2>&1 | tee -a /dev/fd/3
    status=$?
    echo "exit=$status" | tee -a /dev/fd/3
    exit "$status";;
preflight) [[ $# == 1 ]];;
verify) [[ $# == 7 && $2 == --snapshot && $4 == --digest-dir && $6 == --blind-sha256 ]];;
*) exit 2;;
esac
exec "$py" -B -u datasets/entry.py "$@"
