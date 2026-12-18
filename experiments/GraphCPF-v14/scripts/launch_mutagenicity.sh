#!/usr/bin/env bash
# tmux new -s v14 'bash scripts/launch_mutagenicity.sh'
# nohup bash scripts/launch_mutagenicity.sh > /root/autodl-tmp/v14.out 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export PYTHON=/root/miniconda3/envs/gda/bin/python GRAPHCPF_MUTAGENICITY_RAW=/root/autodl-tmp/datasets/Mutagenicity
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_CACHE_DISABLE=1
unset PYTHONPATH
export GPU_WORKERS=12 CPU_WORKERS=8
id=$(date -u +%Y%m%dT%H%M%SZ)
dry=0
while (($#)); do
    case "$1" in
        --gpu-workers) GPU_WORKERS=$2; shift 2;;
        --cpu-workers) CPU_WORKERS=$2; shift 2;;
        --run-id) id=$2; shift 2;;
        --dry-run) dry=1; shift;;
        *) exit 2;;
    esac
done
[[ $GPU_WORKERS =~ ^[1-9][0-9]*$ && $CPU_WORKERS =~ ^[1-9][0-9]*$ && $id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || exit 2
base=/root/autodl-tmp/v14_receipts
receipt=$base/Mutagenicity_$id
review=$receipt.review.json
[[ ! -e $receipt && ! -e $review && ! -e results/Mutagenicity/$id ]] || exit 1
bash scripts/pipeline.sh gpu
snapshot=$(cat scripts/snapshot.sha256)
echo "snapshot=$snapshot GPU_WORKERS=$GPU_WORKERS CPU_WORKERS=$CPU_WORKERS digest_dir=$receipt"
if ((dry)); then echo "dry-run bash scripts/formal.sh --datasets Mutagenicity --review $review"; exit 0; fi
mkdir -p "$base"
(set -C; printf '{"Mutagenicity":{"snapshot":"%s","digest_dir":"%s"}}\n' "$snapshot" "$receipt" > "$review")
exec bash scripts/formal.sh --datasets Mutagenicity --review "$review"
