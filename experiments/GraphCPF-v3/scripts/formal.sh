#!/usr/bin/env bash
set -euo pipefail

exp_root="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
repo="$(cd -P -- "$exp_root/../.." && pwd -P)"
run="$exp_root/scripts/run.sh"
python="${GRAPHCPF_PYTHON:-/home/hxchen/anaconda3/envs/bfn4jet/bin/python}"

usage() {
  echo "Usage: run.sh formal --dry-run | --approved --digest-dir /new/absolute/external/directory" >&2
  exit 2
}

if [[ $# == 1 && $1 == --dry-run ]]; then
  printf '%s\n' 'preflight → prepare-graphs and prepare-source M0–M3 → Stage S → Stage A → external blind digest → score → verify'
  exit 0
fi
[[ $# == 3 && $1 == --approved && $2 == --digest-dir && $3 == /* && ! -e $3 && ! -L $3 ]] || usage
digest_dir="$(realpath -m -- "$3")"
[[ "$digest_dir" != "$repo" && "$digest_dir" != "$repo/"* && -d "$(dirname -- "$digest_dir")" ]] || usage

gpu_activity="$(nvidia-smi -i 0,1,2,3 --query-compute-apps=pid --format=csv,noheader,nounits)"
[[ -z "$gpu_activity" ]]
log="$exp_root/logs/run.log"
set -o noclobber
: > "$log"
mkdir -m 700 -- "$digest_dir"
exec > >(tee -a "$log") 2>&1
trap 'status=$?; printf "FORMAL EXIT status=%s wall_seconds=%s\n" "$status" "$SECONDS"' EXIT

stage() {
  local name="$1" start="$SECONDS" status=0
  shift
  printf '\n[%s]\n' "$name"
  "$@" || status=$?
  printf '%s exit=%s wall_seconds=%s\n' "$name" "$status" "$((SECONDS - start))"
  return "$status"
}

freeze() {
  local digest
  "$run" blind | tee "$digest_dir/blind.stdout" || return
  digest="$(sed -nE 's/^BLIND FREEZE ([a-f0-9]{64})$/\1/p' "$digest_dir/blind.stdout")" || return
  [[ "$digest" =~ ^[a-f0-9]{64}$ ]] || return 1
  printf '%s\n' "$digest" > "$digest_dir/blind.sha256" || return
  printf 'EXTERNAL SHA-256 %s\n' "$digest_dir/blind.sha256"
}

printf '[Environment]\nTimestamp %s\nGit commit %s\n' "$(date -Iseconds)" "$(git -C "$repo" rev-parse HEAD)"
uname -sr
"$python" -IB -c 'import sys, torch, torch_geometric; print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | PyG {torch_geometric.__version__}")'
nvidia-smi -i 0,1,2,3 --query-gpu=index,name,utilization.gpu,memory.used,driver_version --format=csv

stage preflight "$run" preflight
for source in 0 1 2 3; do
  stage "prepare-graphs M$source" "$run" prepare-graphs --source "$source"
  stage "prepare-source M$source" "$run" prepare-source --source "$source"
done
stage blind freeze
read -r digest < "$digest_dir/blind.sha256"
stage score "$run" score --blind-sha256 "$digest"
stage verify "$run" verify --blind-sha256 "$digest"
