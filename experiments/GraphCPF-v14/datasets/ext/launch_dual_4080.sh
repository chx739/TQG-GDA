#!/usr/bin/env bash
# Usage: bash datasets/ext/launch_dual_4080.sh /absolute/external/review.json
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
review=${1:?external review JSON required}
export PYTHON=${PYTHON:-/root/miniconda3/envs/gda/bin/python} GPU_WORKERS=12
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run() {
    "$PYTHON" -B ../../scripts/experiment.py GraphCPF-v14 "$@"
}
run check --datasets NCI1,PROTEINS
run preflight --datasets NCI1,PROTEINS
nvidia-smi
GRAPHCPF_DATASET=NCI1 bash datasets/ext/pipeline_ext.sh gpu --gpu-index 0
GRAPHCPF_DATASET=PROTEINS bash datasets/ext/pipeline_ext.sh gpu --gpu-index 1
run formal --dataset NCI1 --review "$review" &
nci=$!
run formal --dataset PROTEINS --review "$review" &
proteins=$!
status=0
wait "$nci" || status=1
wait "$proteins" || status=1
exit "$status"
