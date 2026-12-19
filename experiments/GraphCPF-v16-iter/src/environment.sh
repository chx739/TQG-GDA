cd /root/autodl-tmp/v16_iter_lab/trackB_v16_iter/round5
export PATH=/root/miniconda3/envs/gda/bin:$PATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_CACHE_DISABLE=1 XDG_CACHE_HOME=$PWD/tmp TMPDIR=$PWD/tmp
export PYTHONPATH=$PWD:$PWD/../round4:$PWD/../round3:$PWD/../round2:$PWD/..:/root/autodl-tmp/graphcpf-sota-deps
mkdir -p tmp logs seals results
