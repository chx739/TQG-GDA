#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."
case "$1" in NCI1|PROTEINS) ;; *) exit 2;; esac
export GRAPHCPF_DATASET="$1" GRAPHCPF_PLAN="$PWD/datasets/$1/plan.json"
shift
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1
export MKL_THREADING_LAYER=SEQUENTIAL PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTHONPATH PYTEST_ADDOPTS PYTEST_PLUGINS V8_SNAPSHOT
py=/home/hxchen/anaconda3/envs/bfn4jet/bin/python
tmp=$(mktemp -d /tmp/v8-external.XXXXXXXX)
export TMPDIR="$tmp"
echo "Private workspace $tmp"
# Append only for the test driver. Workers start from a clean interpreter.
"$py" -B -c 'import sys; sys.path.append("/home/hxchen/anaconda3/lib/python3.12/site-packages"); import pytest; assert pytest.__version__=="7.4.4"; sys.exit(pytest.main(sys.argv[1:]))' -v -s -p no:cacheprovider --basetemp "$tmp/test" datasets/test_external.py "$@"
rm -rf -- "$tmp"
