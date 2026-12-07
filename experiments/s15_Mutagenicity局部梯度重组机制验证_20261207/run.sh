#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=/home/hxchen/anaconda3/envs/bfn4jet/bin/python
case "${1:-all}" in
    all)
        "$py" scripts/selfcheck.py | tee unit_tests.log
        "$py" -u scripts/model.py
        "$py" -u scripts/run.py blind
        "$py" -u scripts/run.py score
        "$py" -u scripts/run.py verify
        "$py" scripts/report_tables.py
        ;;
    train) "$py" -u scripts/model.py ;;
    blind|score|verify) "$py" -u scripts/run.py "$@" ;;
    selfcheck) "$py" scripts/selfcheck.py ;;
    report) "$py" scripts/report_tables.py ;;
    *) exit 2 ;;
esac
