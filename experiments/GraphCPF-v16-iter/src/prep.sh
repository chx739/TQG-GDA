#!/bin/bash
set -eu
source /root/autodl-tmp/v16_iter_lab/trackB_v16_iter/round5/environment.sh
pids=()
for ds in Mutagenicity PROTEINS NCI1;do
  python chem5.py "$ds" > logs/chem5_$ds 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
