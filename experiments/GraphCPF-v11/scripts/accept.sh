#!/usr/bin/env bash
# No access to graph classes. Each invocation must own a new external evidence directory.
source "$(dirname "$0")/env.sh"
dest=${1:?new absolute evidence directory required}
export V11_GPUS=${2:-0,1,2,3}
[[ "$dest" = /* && "$(realpath -m "$dest")" = "$dest" && "$dest" != "$(realpath ../..)"/* ]]
mkdir "$dest"
export TMPDIR=$dest
trap 'echo "exit=$? evidence=$dest"' EXIT
record() {
    local logfile=$1 status=0
    shift
    {
        date -Is
        echo "dataset=$GRAPHCPF_DATASET cards=$V11_GPUS $*"
        "$@" || status=$?
        date -Is
        echo "exit=$status"
    } >>"$logfile" 2>&1
    if ((status)); then tail -35 "$logfile"; return "$status"; fi
}
export GRAPHCPF_DATASET=Mutagenicity
record "$dest/start.log" bash scripts/pipeline.sh snapshot
snapshot=$(awk '/^snapshot /{print $2}' "$dest/start.log")
echo "snapshot $snapshot"
for id in Mutagenicity NCI1 PROTEINS molhiv; do
    export GRAPHCPF_DATASET=$id
    dir=$dest/$id
    mkdir "$dir"
    echo "preflight $id"
    record "$dir/preflight.log" bash scripts/pipeline.sh preflight --digest-dir "$dir/preflight" --snapshot "$snapshot"
done
export GRAPHCPF_DATASET=Mutagenicity
bash scripts/test.sh "$dest/shared" "$PWD"/tests/test_{spectrum,training,statistics,parallel,tracks}.py
for id in Mutagenicity NCI1 PROTEINS molhiv; do
    export GRAPHCPF_DATASET=$id
    dir=$dest/$id
    echo "CPU $id"
    bash scripts/test.sh "$dir/cpu" "$PWD"/tests/test_{inputs,isolation,closure}.py
done
for id in Mutagenicity NCI1 PROTEINS molhiv; do
    export GRAPHCPF_DATASET=$id
    dir=$dest/$id
    echo "bench $id"
    record "$dir/bench.log" bash scripts/pipeline.sh bench --digest-dir "$dir/bench" --snapshot "$snapshot"
    grep -E '^candidate |^selected ' "$dir/bench.log"
    echo "CUDA $id"
    record "$dir/closure.log" bash scripts/pipeline.sh fixture --digest-dir "$dir/cuda" --bench "$dir/bench/benchmark.json" --snapshot "$snapshot"
    record "$dir/closure.log" bash scripts/pipeline.sh recheck --digest-dir "$dir/cuda" --bench "$dir/bench/benchmark.json" --snapshot "$snapshot"
    record "$dir/closure.log" bash scripts/pipeline.sh certify --digest-dir "$dir/cuda" --bench "$dir/bench/benchmark.json" --snapshot "$snapshot"
done
record "$dest/end.log" bash scripts/pipeline.sh snapshot --snapshot "$snapshot"
echo "full acceptance complete $snapshot"
