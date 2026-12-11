#!/usr/bin/env bash
set -euo pipefail

exp_root="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ ${1:-} == --dry-run && $# == 1 ]]; then
  printf '%s\n' 'preflight → 4 graph shards → 4 private label shards → four-GPU blind freeze → independent score → independent verify'
  exit 0
fi
if [[ $# != 3 || $1 != --approved || $2 != --digest-dir || $3 != /* ]]; then
  printf '%s\n' 'Usage: run.sh formal --approved --digest-dir /absolute/new/external/path' >&2
  exit 2
fi
repo="$(cd -P -- "$exp_root/../.." && pwd -P)"
digest_dir="$(realpath -m -- "$3")"
if [[ $digest_dir != "$3" || $digest_dir == "$repo" || $digest_dir == "$repo/"* || -e $digest_dir || -L $digest_dir ]]; then
  printf '%s\n' 'Digest directory must be a new canonical absolute path outside the repository' >&2
  exit 2
fi
run="$exp_root/scripts/run.sh"
log="$exp_root/logs/run.log"
if [[ -e $log || -L $log || -e $exp_root/reports/blind_manifest.json ]]; then
  printf '%s\n' 'Formal run output already exists' >&2
  exit 2
fi
mkdir -m 700 -- "$digest_dir"

run_stage() {
  local stage="$1" start="$SECONDS"
  shift
  "$@"
  printf 'STAGE %s COMPLETE wall_seconds=%s\n' "$stage" "$((SECONDS - start))"
}

{
  date -u
  uname -sr
  nvidia-smi --query-gpu=index,name,driver_version,utilization.gpu,memory.used --format=csv
  "${GRAPHCPF_PYTHON:-/home/hxchen/anaconda3/envs/bfn4jet/bin/python}" -B -c 'import sys,numpy,scipy,torch; print(sys.version); print(numpy.__version__,scipy.__version__,torch.__version__,torch.version.cuda)'
  run_stage preflight "$run" preflight
  for source in 0 1 2 3; do
    run_stage "prepare-graphs M$source" "$run" prepare-graphs --source "$source"
  done
  for source in 0 1 2 3; do
    run_stage "prepare-source M$source" "$run" prepare-source --source "$source" --approved
  done
  run_stage blind "$run" blind --approved | tee "$digest_dir/blind.stdout"
  awk '/^BLIND FREEZE [a-f0-9]+$/ {print $3}' "$digest_dir/blind.stdout" > "$digest_dir/blind.sha256"
  read -r digest < "$digest_dir/blind.sha256"
  [[ $digest =~ ^[a-f0-9]{64}$ && $(wc -l < "$digest_dir/blind.sha256") == 1 ]]
  run_stage score "$run" score --approved --blind-sha256 "$digest"
  run_stage verify "$run" verify --approved --blind-sha256 "$digest"
  date -u
} |& tee "$log"
