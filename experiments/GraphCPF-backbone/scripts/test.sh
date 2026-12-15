#!/usr/bin/env bash
set -euo pipefail
umask 077
export PATH=/home/hxchen/anaconda3/envs/bfn4jet/bin:$PATH
export GRAPHCPF_PROTEINS_RAW="${GRAPHCPF_PROTEINS_RAW:-/home/hxchen/research/GDA/TQG/data/PROTEINS_official_20261023/PROTEINS/raw}"
export PYTHONNOUSERSITE=1
cd "$(dirname "$0")/.."
export GRAPHCPF_MUTAGENICITY_RAW="${GRAPHCPF_MUTAGENICITY_RAW:-/home/hxchen/research/GDA/TQG/data/Mutagenicity_official_20261026/Mutagenicity/raw}"
export GRAPHCPF_NCI1_RAW="${GRAPHCPF_NCI1_RAW:-/home/hxchen/research/GDA/CELA/datasets/NCI1/NCI1}"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONPATH
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONNOUSERSITE=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS
mkdir -p results
export TMPDIR=$(mktemp -d "$PWD/results/test.XXXXXXXX")
export GRAPHCPF_DATASET=${GRAPHCPF_DATASET:?}
echo "workspace $TMPDIR"
echo "GRAPHCPF_DATASET=$GRAPHCPF_DATASET bash scripts/test.sh $*"
set -x
trap 'echo exit=$?' EXIT
python -B -c 'import sys; sys.path.insert(0,"src"); sys.path.append("/home/hxchen/anaconda3/lib/python3.12/site-packages"); import pytest; sys.path.pop(); assert pytest.__version__=="7.4.4"; sys.exit(pytest.main())' -v -s -p no:cacheprovider --basetemp "$TMPDIR/tests" "$@"
