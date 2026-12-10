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
  printf '%s\n' 'preflight → prepare-graphs and prepare-source M0–M3 → stage1a-cv → stage1b → stage2 → stage3' \
    'Record the CV lock and three blind digests externally. Score and independently verify each blind stage.'
  exit 0
fi
[[ $# == 3 && $1 == --approved && $2 == --digest-dir && $3 == /* && ! -e $3 && ! -L $3 ]] || usage
digest_dir="$(realpath -m -- "$3")"
[[ "$digest_dir" != "$repo" && "$digest_dir" != "$repo/"* && -d "$(dirname -- "$digest_dir")" ]] || usage
log="$exp_root/logs/run.log"
set -o noclobber
: > "$log"
mkdir -m 700 -- "$digest_dir"
exec > >(tee -a "$log") 2>&1
trap 'status=$?; printf "FORMAL EXIT status=%s wall_seconds=%s\n" "$status" "$SECONDS"' EXIT

stage() {
  local label="$1" start="$SECONDS" status=0
  shift
  printf '\n[%s]\n' "$label"
  "$@" || status=$?
  printf '%s exit=%s wall_seconds=%s\n' "$label" "$status" "$((SECONDS - start))"
  return "$status"
}

freeze() {
  local label="$1" marker="$2" output digest
  shift 2
  output="$digest_dir/$label.stdout"
  "$@" | tee "$output" || return
  digest="$(sed -nE "s/^$marker $label ([a-f0-9]{64})$/\1/p" "$output")" || return
  [[ "$digest" =~ ^[a-f0-9]{64}$ ]] || return 1
  printf '%s\n' "$digest" > "$digest_dir/$label.sha256" || return
  printf 'EXTERNAL SHA-256 %s %s\n' "$label" "$digest_dir/$label.sha256"
}

printf '[Environment]\nTimestamp %s\nGit commit %s\n' "$(date -Iseconds)" "$(git -C "$repo" rev-parse HEAD)"
uname -sr
"$python" -IB -c 'import sys, torch, torch_geometric; print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | PyG {torch_geometric.__version__}")'
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,driver_version --format=csv
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]]

stage preflight "$run" preflight
for source in 0 1 2 3; do
  stage "prepare-graphs M$source" "$run" prepare-graphs --source "$source"
  stage "prepare-source M$source" "$run" prepare-source --source "$source"
done
stage stage1a-cv freeze stage1a 'CV LOCK' "$run" stage1a-cv
read -r cv < "$digest_dir/stage1a.sha256"
stage stage1b freeze stage1b 'BLIND FREEZE' "$run" stage1b --cv-sha256 "$cv"
read -r one < "$digest_dir/stage1b.sha256"
stage stage2 freeze stage2 'BLIND FREEZE' "$run" stage2
read -r two < "$digest_dir/stage2.sha256"
stage stage3 freeze stage3 'BLIND FREEZE' "$run" stage3 --cv-sha256 "$cv" --stage2-sha256 "$two"
read -r three < "$digest_dir/stage3.sha256"

for action in score verify; do
  stage "$action stage1b" "$run" "$action" --stage stage1b --blind-sha256 "$one" --cv-sha256 "$cv"
  stage "$action stage2" "$run" "$action" --stage stage2 --blind-sha256 "$two"
  stage "$action stage3" "$run" "$action" --stage stage3 --blind-sha256 "$three" --cv-sha256 "$cv" \
    --stage1b-sha256 "$one" --stage2-sha256 "$two"
done
