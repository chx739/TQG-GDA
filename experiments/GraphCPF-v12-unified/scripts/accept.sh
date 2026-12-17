#!/usr/bin/env bash
# Run one selected dataset in a fresh external directory.
source "$(dirname "$0")/env.sh"
dest=$1
mode=$2
: "${GRAPHCPF_DATASET:?set GRAPHCPF_DATASET}"
[[ "$dest" = /* && "$(realpath -m "$dest")" = "$dest" && "$dest" != "$(realpath ../..)"/* ]]
mkdir "$dest"
export TMPDIR="$dest"
exec >"$dest/accept.log" 2>&1
trap 'echo "exit=$? elapsed=$SECONDS"' EXIT
set -x
bash scripts/run.sh check --dataset "$GRAPHCPF_DATASET"
bash scripts/pipeline.sh snapshot
case "$mode" in
  cpu)
    bash scripts/run.sh preflight --dataset "$GRAPHCPF_DATASET"
    GRAPHCPF_DEVICE=cpu bash scripts/test.sh "$dest/tests"
    ;;
  cuda)
    nvidia-smi
    GRAPHCPF_DEVICE=cuda bash scripts/test.sh "$dest/tests" "$PWD/tests/test_parallel.py" "$PWD/tests/test_closure.py"
    ;;
  bench)
    nvidia-smi
    bash scripts/pipeline.sh bench --digest-dir "$dest/windows"
    ;;
  *) exit 2 ;;
esac
bash scripts/pipeline.sh snapshot
