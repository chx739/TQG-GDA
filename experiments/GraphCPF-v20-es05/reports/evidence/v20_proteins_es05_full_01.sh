#!/usr/bin/env bash
set -eCuo pipefail
umask 077
cd /root/autodl-tmp/v20p05-20261221/r1
test ! -e /root/autodl-tmp/v20p05-20261221/runs/v20_proteins_es05_full_01
test -r /root/autodl-tmp/v20p05-20261221/approvals/v20_proteins_es05_full_01.json
setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs test ! -w /root/autodl-tmp/v20p05-20261221/approvals/v20_proteins_es05_full_01.json
log=/root/autodl-tmp/v20p05-20261221/approvals/v20_proteins_es05_full_01.log
exec > "$log" 2>&1
echo "START $(date -Is)"
nvidia-smi --query-gpu=index,name,pci.bus_id,uuid,memory.used,memory.total,utilization.gpu --format=csv
card=$(nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits)
test "$(echo "$card" | wc -l)" = "1"
echo "$card" | awk -F ', ' '$1 == 0 && $2 ~ /4080 SUPER/ && $3 < 512 && $4 > 15000 && $5 < 10 {ok=1} END{exit !ok}'
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
echo "RUN setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs env REPO=/root/autodl-tmp/v20p05-20261221/r1 SCOPE=PROTEINS SHIFT=both PROFILE=full DEVICE=cuda OUT=/root/autodl-tmp/v20p05-20261221/runs TMP=/root/autodl-tmp/v20p05-20261221/runs/temp TEMP=/root/autodl-tmp/v20p05-20261221/runs/temp DATA=/root/autodl-tmp/datasets PY=/root/miniconda3/envs/gda/bin/python DEPS=/root/autodl-tmp/graphcpf-sota-deps GPU=0 WORKERS=8 RUN_ID=v20_proteins_es05_full_01 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1 APPROVAL_JSON=/root/autodl-tmp/v20p05-20261221/approvals/v20_proteins_es05_full_01.json bash experiments/GraphCPF-v20-es05/run_graphcpf_v20.sh all"
ret=0
setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs env REPO=/root/autodl-tmp/v20p05-20261221/r1 SCOPE=PROTEINS SHIFT=both PROFILE=full DEVICE=cuda OUT=/root/autodl-tmp/v20p05-20261221/runs TMP=/root/autodl-tmp/v20p05-20261221/runs/temp TEMP=/root/autodl-tmp/v20p05-20261221/runs/temp DATA=/root/autodl-tmp/datasets PY=/root/miniconda3/envs/gda/bin/python DEPS=/root/autodl-tmp/graphcpf-sota-deps GPU=0 WORKERS=8 RUN_ID=v20_proteins_es05_full_01 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1 APPROVAL_JSON=/root/autodl-tmp/v20p05-20261221/approvals/v20_proteins_es05_full_01.json bash experiments/GraphCPF-v20-es05/run_graphcpf_v20.sh all || ret=$?
echo "END $(date -Is) exit=$ret"
echo "$ret" > /root/autodl-tmp/v20p05-20261221/approvals/v20_proteins_es05_full_01.exit
exit "$ret"
