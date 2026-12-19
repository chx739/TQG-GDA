#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PYTHONPATH=/root/autodl-tmp/graphcpf-sota-deps
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python=/root/miniconda3/envs/gda/bin/python
runner=("$python" -B -m src.pipeline_v3)

# An outer process-group watchdog shares the absolute deadline of every child.
case "${1:-}" in
  -h|--help) exec "${runner[@]}" "$@" ;;
  preflight) export GRAPHCPF_START=${GRAPHCPF_START:-$(date -u +%s.%N)} ;;
  prepare-sources|run|freeze|score|verify)
    for arg in "$@"; do
      if [[ $arg == -h || $arg == --help ]]; then exec "${runner[@]}" "$@"; fi
    done
    GRAPHCPF_START=$("$python" -BS - "$@" <<'PY'
import argparse, json, pathlib
p = argparse.ArgumentParser(add_help=False)
p.add_argument("--work-dir", type=pathlib.Path, required=True)
w = p.parse_known_args()[0].work_dir.resolve()
print(json.loads(w.with_name(w.name + ".preflight.json").read_bytes())["start"])
PY
)
    export GRAPHCPF_START ;;
  *) : "${GRAPHCPF_START:?Set the same UTC Unix start timestamp on both hosts}" ;;
esac
left=$("$python" -BS -c 'import os,time
remaining=float(os.environ["GRAPHCPF_START"])+4500-time.time()
if not 0 < remaining <= 4500: raise SystemExit("invalid or expired campaign clock")
print(remaining)')
case "$1" in
  preflight|prepare-sources|run|freeze|score|verify)
    exec timeout --signal=KILL "$left" "${runner[@]}" "$@" ;;
esac
ds=${1:?dataset}
gpu=${2:?physical GPU index}
workers=${3:-4}
work=${4:-/root/autodl-tmp/graphcpf-sota-v3-runs/$ds}
common=(--dataset "$ds" --raw-dir "/root/autodl-tmp/datasets/$ds" --work-dir "$work")
./run.sh preflight "${common[@]}"
./run.sh prepare-sources "${common[@]}"
./run.sh run "${common[@]}" --gpu-index "$gpu" --sources 0,1,2,3 --workers "$workers"
./run.sh freeze --work-dir "$work"
