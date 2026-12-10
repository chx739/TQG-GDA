#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON="${GRAPHCPF_PYTHON:-/home/hxchen/anaconda3/envs/bfn4jet/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

usage() {
  echo "Usage: $0 --dry-run | --approved --blind-sha256-file /absolute/external/file" >&2
  exit 2
}

if [[ ${1:-} == --dry-run && $# == 1 ]]; then
  printf '%s\n' "DRY RUN GraphCPF-v2-noedge" \
    "Preflight historical blind assets, scored reports, and the registered gate" \
    "Stage 1 prepare-source M0 M1 M2 M3" \
    "Stage 2 blind --device cuda (GPU 0, original replay device)" \
    "Stage 3 record BLIND FREEZE SHA-256 externally; score --blind-sha256" \
    "Stage 4 verify --blind-sha256; require rescored=True"
  exit 0
fi

[[ $# == 3 && $1 == --approved && $2 == --blind-sha256-file ]] || usage
digest_file="$3"
[[ "$digest_file" == /* && ! -e "$digest_file" && ! -L "$digest_file" ]] || usage
digest_file="$(realpath -m -- "$digest_file")"
repo="$(cd -P -- "$EXP_ROOT/../.." && pwd -P)"
[[ "$digest_file" != "$repo/"* && "$digest_file" != "$repo" && -d "$(dirname -- "$digest_file")" ]] || usage

export CUDA_VISIBLE_DEVICES=0
log="$EXP_ROOT/logs/run.log"
set -o noclobber
: > "$log"
exec > >(tee -a "$log") 2>&1
trap 'status=$?; printf "FORMAL EXIT status=%s wall_seconds=%s\n" "$status" "$SECONDS"' EXIT

printf '[Environment]\nTimestamp %s\n' "$(date -Iseconds)"
printf 'Git commit %s\n' "$(git -C "$EXP_ROOT" rev-parse HEAD)"
gpu="$(nvidia-smi -i 0 --query-gpu=index,name,utilization.gpu,memory.used,driver_version --format=csv,noheader,nounits)"
printf 'GPU %s\nCUDA_VISIBLE_DEVICES=%s\n' "$gpu" "$CUDA_VISIBLE_DEVICES"
active_gpu_processes="$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)"
[[ -z "$active_gpu_processes" ]] || { echo "GPU 0 has active compute processes"; exit 1; }
"$PYTHON" -IB -c 'import sys, torch, torch_geometric; print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | PyG {torch_geometric.__version__}")'
uname -sr

stage() {
  local label="$1"
  shift
  local start="$SECONDS" status=0
  printf '\n[%s]\n' "$label"
  "$@" || status=$?
  printf '%s exit=%s wall_seconds=%s\n' "$label" "$status" "$((SECONDS - start))"
  return "$status"
}

stage preflight "$EXP_ROOT/scripts/run.sh" preflight
for source in 0 1 2 3; do
  stage "prepare-source M$source" "$EXP_ROOT/scripts/run.sh" prepare-source --source "$source"
done
blind_marker="$(mktemp)"
record_tmp=""
cleanup() {
  local status=$?
  rm -f -- "$blind_marker"
  if [[ -n "$record_tmp" ]]; then
    rm -f -- "$record_tmp"
  fi
  printf 'FORMAL EXIT status=%s wall_seconds=%s\n' "$status" "$SECONDS"
}
trap cleanup EXIT
run_blind() {
  "$EXP_ROOT/scripts/run.sh" blind --device cuda | tee -a "$blind_marker"
}
stage blind run_blind
digest="$(sed -nE 's/^BLIND FREEZE ([a-f0-9]{64})$/\1/p' "$blind_marker")"
[[ "$digest" =~ ^[a-f0-9]{64}$ ]]
record_tmp="$(mktemp -- "${digest_file}.XXXXXXXX")"
printf '%s\n' "$digest" >| "$record_tmp"
ln -T -- "$record_tmp" "$digest_file"
rm -- "$record_tmp"
record_tmp=""
IFS= read -r replay_digest < "$digest_file"
[[ "$digest" == "$replay_digest" ]]
printf 'EXTERNAL BLIND SHA-256 %s\n' "$digest_file"
stage score "$EXP_ROOT/scripts/run.sh" score --blind-sha256 "$replay_digest"
stage verify "$EXP_ROOT/scripts/run.sh" verify --blind-sha256 "$replay_digest"

