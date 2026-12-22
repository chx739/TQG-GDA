#!/usr/bin/env bash
# Per-card sequence of independent, approved runs. No score-based branch.
set -eCuo pipefail
umask 077
base=/root/autodl-tmp/weightstudy-1222
cd "$base"
rev=$1
lane=$2
gpu=$3
shift 3
[[ "$gpu" == 0 || "$gpu" == 1 ]]
exec > "approvals/$lane.log" 2>&1
trap 'echo $? > "approvals/$lane.exit"' EXIT
proof="approvals/$rev.pre"
if [[ -f "approvals/$rev.retry.exit" ]]; then proof="approvals/$rev.retry"; fi
grep -q '^SMOKE PASS' "approvals/$rev.pre.log"
test "$(cat "$proof.exit")" = 0
grep -q '^PREFLIGHT PASS' "$proof.log"
deps=/root/autodl-tmp/graphcpf-sota-deps
if [[ -d "$base/deps" ]]; then deps="$base/deps"; fi
drop=(setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs)
for pair in "$@"; do
  dataset=${pair%_*}
  arm=${pair##*_}
  run="cw_${rev}_${dataset}_${arm}"
  ap="$base/approvals/$run.json"
  log="$base/approvals/$run.log"
  test ! -e "$base/runs/$run"
  test -r "$ap"
  "${drop[@]}" test ! -w "$ap"
  echo "START $run $(date -Is) GPU=$gpu"
  (
    cd "$base/$rev"
    echo "START $run $(date -Is) GPU=$gpu"
    hostname
    nvidia-smi -i "$gpu" --query-gpu=index,name,memory.used,memory.total,utilization.gpu,pci.bus_id,uuid --format=csv
    nvidia-smi -i "$gpu" --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | awk -F ', ' '$1 ~ /4080 SUPER/ && $2 < 512 && $3 >= 15000 && $4 < 10 {ok=1} END {exit !ok}'
    test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)"
    "${drop[@]}" env REPO="$PWD" DATA=/root/autodl-tmp/datasets OUT="$base/runs" TMP="$base/runs/temp" TEMP="$base/runs/temp" PY=/root/miniconda3/envs/gda/bin/python DEPS="$deps" PROFILE=study SCOPE="$dataset" SHIFT=both ARM="$arm" RUN_ID="$run" APPROVAL_JSON="$ap" DEVICE=cuda GPU="$gpu" WORKERS=12 PYTHONUNBUFFERED=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 bash experiments/class-weight-study/run_study.sh all
    echo "END $run $(date -Is)"
  ) > "$log" 2>&1
  grep -q 'BLIND FREEZE' "$log"
  for ax in edge node; do
    grep -q "INDEPENDENT VERIFY rescored=True unit=${dataset}_${ax} " "$log"
  done
  test -s "$base/runs/$run/verify_receipt.json"
  echo "VERIFIED $run $(date -Is)"
done
