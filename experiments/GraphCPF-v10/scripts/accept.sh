#!/usr/bin/env bash
# Full acceptance, no formal run. Always allocate fresh external evidence.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PATH=/home/hxchen/anaconda3/envs/bfn4jet/bin:$PATH
export V10_GPUS=${V10_GPUS:-0,1,2,3} V10_JOBS=${V10_JOBS:-3}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONPATH
evidence=$(mktemp -d /tmp/v10-full.XXXXXXXX)
echo "evidence $evidence"
trap 'echo "exit=$? evidence=$evidence"' EXIT
record() {
    local log=$1
    shift
    local code=0
    {
        date -Is
        echo "GRAPHCPF_DATASET=$GRAPHCPF_DATASET V10_GPUS=$V10_GPUS V10_JOBS=$V10_JOBS $*"
        "$@" || code=$?
        date -Is
        echo "exit=$code"
    } >> "$log" 2>&1
    if (( code != 0 )); then tail -50 "$log"; return "$code"; fi
}
export GRAPHCPF_DATASET=Mutagenicity
for id in Mutagenicity NCI1 PROTEINS; do
    echo "preflight $id"
    export GRAPHCPF_DATASET=$id
    mkdir "$evidence/$id"
    record "$evidence/$id/preflight.log" bash scripts/run.sh preflight --dataset "$id"
done
lock=$(awk '/^snapshot /{print $2}' "$evidence/Mutagenicity/preflight.log")
echo "snapshot $lock"
export GRAPHCPF_DATASET=Mutagenicity
for file in math design parallel; do
    echo "shared $file"
    record "$evidence/shared.log" bash scripts/test.sh "tests/test_$file.py"
done
for id in Mutagenicity NCI1 PROTEINS; do
    export GRAPHCPF_DATASET=$id
    echo "dataset tests $id"
    record "$evidence/$id/unit_tests.log" bash scripts/test.sh tests/test_inputs.py tests/test_isolation.py tests/test_closure.py
    echo "bench $id"
    record "$evidence/$id/bench.log" bash scripts/pipeline.sh bench
    grep '^candidate ' "$evidence/$id/bench.log"
    grep -Fxq "snapshot $lock" "$evidence/$id/preflight.log"
    grep -Fxq "snapshot $lock" "$evidence/$id/bench.log"
done
record "$evidence/end.log" bash scripts/run.sh preflight --dataset Mutagenicity
grep -Fxq "snapshot $lock" "$evidence/end.log"
if grep -Ei 'SKIPPED|XFAIL|XPASS|deselected' "$evidence/shared.log" "$evidence"/*/unit_tests.log; then exit 1; fi
echo "full acceptance complete $lock"
