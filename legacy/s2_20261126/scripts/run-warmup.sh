#!/usr/bin/env bash
set -euo pipefail

experiment=$(cd "$(dirname "$0")/.." && pwd)
cd "$experiment/../.."
module="legacy.s2_20261126.scripts"
python_bin=${S2_PYTHON:-python}
workers=${S2_WORKERS:-16}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case ${1:-warmup} in
    warmup) name=native-warmup-001; config=warmup ;;
    strict) name=native-strict-001; config=strict ;;
    *) echo 'Expected warmup or strict protocol' >&2; exit 2 ;;
esac
run="$experiment/results/$name"
mkdir -p "$run/logs"
exec 9>"$run/launch.lock"
flock -n 9 || { echo 'A native S2 launcher is already running' >&2; exit 1; }
args=(--run "$run" --config "$experiment/configs/$config.json")

dataset() {
    local setting=$1
    "$python_bin" -u -m "$module.warm_run" train "${args[@]}" --setting "$setting" --workers "$workers" >>"$run/logs/$setting.train.log" 2>&1
    for target in 1 2 3; do
        "$python_bin" -u -m "$module.warm_run" deploy "${args[@]}" --setting "$setting" --target "$target" --workers "$workers" >>"$run/logs/$setting.M$target.log" 2>&1
    done
}
score() { "$python_bin" -u -m "$module.warm_score" "${args[@]}" "$@"; }

if [[ ! -f "$run/FROZEN.json" ]]; then
    "$python_bin" -u -m "$module.warm_protocol" "${args[@]}"
    dataset mutagenicity_edge & mut=$!
    dataset proteins_edge & pro=$!
    status=0
    wait "$mut" || status=$?
    wait "$pro" || status=$?
    if ((status != 0)); then
        echo "A dataset stage failed. See $run/logs/" >&2
        exit "$status"
    fi
    score --phase freeze
fi
if [[ ! -f "$run/FINAL.json" ]]; then
    read -r freeze_sha _ < <(sha256sum "$run/FROZEN.json")
    score --phase score --freeze-sha256 "$freeze_sha"
fi
score --phase verify
score --phase report
