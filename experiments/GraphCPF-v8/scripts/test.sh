#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTHONPATH PYTEST_ADDOPTS PYTEST_PLUGINS MKL_THREADING_LAYER
PY=/home/hxchen/anaconda3/envs/bfn4jet/bin/python
root=$(mktemp -d /tmp/graphcpf8.XXXXXXXX)
export TMPDIR=$root
echo "Synthetic workspace $root"
"$PY" -m pip install --no-compile --no-deps --target "$root/deps" pytest==8.4.2 iniconfig==2.3.1 pluggy==1.7.0 pygments==2.21.0
export PYTHONPATH="$root/deps:$PWD/src"
"$PY" -m pytest -v -s -p no:cacheprovider --basetemp "$root/test" tests/test_graphcpf_v8.py "$@"
rm -rf -- "$root"
