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
export CUDA_CACHE_DISABLE=1 PYTHONHASHSEED=0
exec python -B -u src/main10.py "$@"
