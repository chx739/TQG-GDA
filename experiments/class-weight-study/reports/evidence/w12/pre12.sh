#!/bin/bash
set -eCuo pipefail
umask 077
base=/root/autodl-tmp/weightstudy-1222
cd "$base/r2"
exec > "$base/approvals/w12.pre.log" 2>&1
trap 'echo $? > "$base/approvals/w12.pre.exit"' EXIT
date -Is
hostname
deps=/root/autodl-tmp/graphcpf-sota-deps
if [[ -d "$base/deps" ]]; then deps="$base/deps"; fi
cmd=(setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs env REPO="$PWD" OUT=$base/runs DATA=/root/autodl-tmp/datasets TMP=$base/runs/temp TEMP=$base/runs/temp TMPDIR=$base/runs/temp DEVICE=cpu SCOPE=all SHIFT=both PROFILE=study PY=/root/miniconda3/envs/gda/bin/python WORKERS=12 ARM=A RUN_ID=pre_w12 DEPS="$deps" PYTHONPATH="$deps" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1)
"${cmd[@]}" /root/miniconda3/envs/gda/bin/python -B -s "$base/test12.py"
"${cmd[@]}" bash experiments/class-weight-study/run_study.sh preflight
date -Is
