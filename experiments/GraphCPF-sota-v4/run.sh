#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PYTHONPATH=/root/autodl-tmp/graphcpf-sota-deps
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python=/root/miniconda3/envs/gda/bin/python
runner=("$python" -B -m src.pipeline_v4)

# An outer process-group watchdog shares the absolute deadline of every child.
case "${1:-}" in
  -h|--help) exec "${runner[@]}" "$@" ;;
  campaign|preflight) export GRAPHCPF_START=${GRAPHCPF_START:-$(date -u +%s.%N)} ;;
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
  *) : "${GRAPHCPF_START:?Set the same UTC Unix start timestamp for every dataset}" ;;
esac
left=$("$python" -BS -c 'import os,time
remaining=float(os.environ["GRAPHCPF_START"])+3300-time.time()
if not 0 < remaining <= 3300: raise SystemExit("invalid or expired campaign clock")
print(remaining)')
case "$1" in
  campaign)
    exec timeout --signal=KILL "$left" bash ./run.sh _campaign "${2:?fresh absolute campaign directory}" ;;
  _campaign)
    root=$2
    [[ $root == /* ]]
    mkdir -m 700 "$root"
    datasets=(Mutagenicity NCI1 PROTEINS)
    stage() {
      local ds=$1 cmd=$2
      shift 2
      "${runner[@]}" "$cmd" --dataset "$ds" --raw-dir "/root/autodl-tmp/datasets/$ds" \
        --work-dir "$root/$ds" "$@"
    }
    train() {
      stage "$1" run --gpu-index "$2" --sources 0,1,2,3 --workers 4
    }
    seal() {
      "${runner[@]}" freeze --work-dir "$root/$1"
    }
    wait_all() {
      local pid status=0
      for pid in "$@"; do wait "$pid" || status=$?; done
      return "$status"
    }
    for cmd in preflight prepare-sources; do
      pids=()
      for ds in "${datasets[@]}"; do
        stage "$ds" "$cmd" &
        pids+=("$!")
      done
      wait_all "${pids[@]}"
    done
    # All datasets on this host must have the same recipe and absolute clock.
    "$python" -BS - "$root" "${datasets[@]}" <<'CHECK'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
snapshots = []
for ds in sys.argv[2:]:
    snap = json.loads((root / (ds+".receipts/prepare.json")).read_bytes())["snapshot"]
    snapshots.append({k:v for k,v in snap.items() if k not in ("dataset","raw","pins")})
if any(s != snapshots[0] for s in snapshots):
    raise SystemExit("campaign snapshot mismatch")
CHECK
    (train Mutagenicity 0 && seal Mutagenicity) &
    m=$!
    train NCI1 1
    (train PROTEINS 1 && seal PROTEINS) &
    p=$!
    seal NCI1
    wait_all "$m" "$p"
    # Publish the original external manifests without overwriting any proof.
    "$python" -B - "$root" "${datasets[@]}" <<'EXCHANGE'
from src.pipeline_v4 import Path, checked, publish, receipt, sys
root = Path(sys.argv[1])
for ds in sys.argv[2:]:
    src = receipt(root/ds) / "blind"
    proof = checked(src/(ds+".json"), (src/"blind.sha256").read_text())
    for dest in sys.argv[2:]:
        if dest != ds:
            publish(receipt(root/dest)/"blind"/(ds+".json"), proof)
EXCHANGE
    hashes=()
    for ds in "${datasets[@]}"; do
      hashes+=("$(<"$root/$ds.receipts/blind/blind.sha256")")
    done
    pids=()
    for ds in "${datasets[@]}"; do
      (stage "$ds" score --freezes "${hashes[@]}" && stage "$ds" verify --freezes "${hashes[@]}") &
      pids+=("$!")
    done
    wait_all "${pids[@]}"
    exit 0 ;;
  preflight|prepare-sources|run|freeze|score|verify)
    exec timeout --signal=KILL "$left" "${runner[@]}" "$@" ;;
esac
ds=${1:?dataset}
gpu=${2:?physical GPU index}
workers=${3:-4}
work=${4:-/root/autodl-tmp/graphcpf-sota-v4-runs/$ds}
common=(--dataset "$ds" --raw-dir "/root/autodl-tmp/datasets/$ds" --work-dir "$work")
./run.sh preflight "${common[@]}"
./run.sh prepare-sources "${common[@]}"
./run.sh run "${common[@]}" --gpu-index "$gpu" --sources 0,1,2,3 --workers "$workers"
./run.sh freeze --work-dir "$work"
