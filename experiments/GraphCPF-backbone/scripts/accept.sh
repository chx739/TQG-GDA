#!/usr/bin/env bash
# Run from a clean shell. Logs are exclusive, including failed attempts.
set -euo pipefail
umask 077
set -C
cd "$(dirname "$0")/.."
export BACKBONE_GPUS=0,3
dest=${1:-"$PWD/logs"}
mkdir -p "$dest"
for id in Mutagenicity NCI1 PROTEINS; do
    export GRAPHCPF_DATASET=$id
    folder="$dest/$id"
    mkdir -p "$folder"
    echo "$id preflight"
    (set -x; trap 'echo exit=$?' EXIT; bash scripts/run.sh preflight --dataset "$id") > "$folder/preflight.log" 2>&1
    echo "$id cross replay"
    bash scripts/test.sh tests/test_cross_replay.py > "$folder/cross.log" 2>&1
    grep -q "1 passed in" "$folder/cross.log"
    echo "$id bench"
    (set -x; trap 'echo exit=$?' EXIT; nvidia-smi; bash scripts/pipeline.sh bench) > "$folder/microbench.log" 2>&1
    echo "$id CPU CUDA tests"
    (
        trap 'echo exit=$?' EXIT
        bash scripts/test.sh tests/test_math.py
        nvidia-smi
        bash scripts/test.sh tests/test_isolation.py tests/test_closure.py
    ) > "$folder/unit_tests.log" 2>&1
    grep -E 'passed|rescored=True|exit=' "$folder/unit_tests.log"
    grep -q '9 passed in' "$folder/unit_tests.log"
    grep -q '5 passed in' "$folder/unit_tests.log"
    test "$(grep -c "PUBLIC ARCHIVE check and synthetic verify PASS $id " "$folder/unit_tests.log")" = 2
done
