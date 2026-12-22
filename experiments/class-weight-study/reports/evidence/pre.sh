#!/bin/bash
set -eCuo pipefail
r=$1
cards=$2
base=/root/autodl-tmp/weightstudy-1222
cd "$base/$r"
exec > "$base/approvals/$r.pre.log" 2>&1
trap 'echo $? > "$base/approvals/$r.pre.exit"' EXIT
date -Is
hostname
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,pci.bus_id,uuid --format=csv
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F ', ' '$1 !~ /4080 SUPER/ || $2 >= 512 || $3 >= 10 {exit 1}'
deps=/root/autodl-tmp/graphcpf-sota-deps
check=/root/autodl-tmp/v20p05-20261221/checkdeps
if [[ "$cards" == 0,1 ]]; then deps=$base/deps; check=$deps; fi
e=experiments/class-weight-study
py=/root/miniconda3/envs/gda/bin/python
cmd=(setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs)
"${cmd[@]}" test ! -w "$base/approvals"
"${cmd[@]}" test ! -w "$e/src/models.py"
cmd+=(env REPO="$PWD" OUT=$base/runs DATA=/root/autodl-tmp/datasets TMP=$base/runs/temp TEMP=$base/runs/temp TMPDIR=$base/runs/temp DEVICE=cuda SCOPE=all SHIFT=both PROFILE=study PY="$py" GPU="$cards" WORKERS=8 ARM=A RUN_ID=pre_$r DEPS="$deps" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1)
"${cmd[@]}" bash "$e/run_study.sh" plan
"${cmd[@]}" PYTHONPATH="$deps" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -B -s -c 'import sys;sys.path.insert(0,"experiments/class-weight-study/src");import v20_config as c;cfg=c.RunConfig.from_env();print("CODE",c.code_sha256());print("DATA", {ds:c.sha(c.encode(c.data_index_manifest(cfg.repo,cfg.data,c.resolve_units(ds,"both")))) for ds in c.PLAN["datasets"]});print("SNAP",c.encode(cfg.snapshot()).decode())'
"${cmd[@]}" DEPS="$check" bash "$e/run_study.sh" smoke
"${cmd[@]}" bash "$e/run_study.sh" preflight
date -Is
