#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
python_bin=${GRAPHCPF_PYTHON:-/home/hxchen/anaconda3/envs/bfn4jet/bin/python}

capture=$(mktemp)
trap 'rm -f -- "$capture"' EXIT
"$python_bin" -B src/diag_phase1_readonly.py --device "${GRAPHCPF_DEVICE:-cuda}" "$@" | tee "$capture"
digest=$(awk '$1=="PHASE1" && $2=="READONLY" && $3=="SEAL" && NF==4 {print $4}' "$capture")
[[ "$digest" =~ ^[0-9a-f]{64}$ ]]
"$python_bin" -B src/diag_phase1_score.py --phase1-sha256 "$digest"
"$python_bin" -B src/diag_phase1_score.py --phase1-sha256 "$digest" --verify
