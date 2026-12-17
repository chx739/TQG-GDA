set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH=/home/hxchen/anaconda3/envs/bfn4jet/bin:$PATH
export PYTHON=/home/hxchen/anaconda3/envs/bfn4jet/bin/python
export GRAPHCPF_MUTAGENICITY_RAW="${GRAPHCPF_MUTAGENICITY_RAW:-/home/hxchen/research/GDA/TQG/data/Mutagenicity_official_20261026/Mutagenicity/raw}"
export GRAPHCPF_NCI1_RAW="${GRAPHCPF_NCI1_RAW:-/home/hxchen/research/GDA/CELA/datasets/NCI1/NCI1}"
export GRAPHCPF_PROTEINS_RAW="${GRAPHCPF_PROTEINS_RAW:-/home/hxchen/research/GDA/TQG/data/PROTEINS_official_20261023/PROTEINS/raw}"
export GRAPHCPF_MOLHIV_RAW="${GRAPHCPF_MOLHIV_RAW:-/home/hxchen/research/GDA/CELA/datasets/ogbg-molhiv/hiv/raw}"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONPATH MKL_THREADING_LAYER
export CUDA_CACHE_DISABLE=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
