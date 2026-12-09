#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
python_bin=${GRAPHCPF_PYTHON:-/home/hxchen/anaconda3/envs/bfn4jet/bin/python}

capture=$(mktemp)
trap 'rm -f -- "$capture"' EXIT
# Pass --phase1-sha256 from PHASE1 READONLY SEAL in the Phase 1 blind log.
# Training verifies the unlabeled seal before the scorer uses the verified Phase 1 reports.
"$python_bin" -B src/diag_phase2_train.py --device "${GRAPHCPF_DEVICE:-cuda}" "$@" | tee "$capture"
digest=$(awk '$1=="PHASE2" && $2=="BLIND" && $3=="FREEZE" && NF==4 {print $4}' "$capture")
[[ "$digest" =~ ^[0-9a-f]{64}$ ]]
score_scope=()
for arg in "$@"; do
    if [[ "$arg" == --full ]]; then
        score_scope=(--full)
    fi
done
"$python_bin" -B src/diag_phase2_score.py --phase2-sha256 "$digest" "${score_scope[@]}"
"$python_bin" -B src/diag_phase2_score.py --phase2-sha256 "$digest" "${score_scope[@]}" --verify
