#!/bin/bash
set -eu
source /root/autodl-tmp/v16_iter_lab/trackB_v16_iter/round5/environment.sh
stage=$1
shift
for ds in "$@"; do
  pids=()
  for protocol in Edge Node; do
    gpu=0
    if [[ $protocol == Node ]];then gpu=1;fi
    for s in 0 1 2 3;do
      out=$PWD/$stage/$protocol/$ds/$s
      mkdir -p "$out/tmp"
      TMPDIR="$out/tmp" CUDA_VISIBLE_DEVICES=$gpu python -u "$stage.py" "$protocol" "$ds" "$s" > "logs/${stage}_${protocol}_${ds}_${s}" 2>&1 &
      pids+=("$!")
    done
  done
  ok=yes
  for p in "${pids[@]}";do wait "$p" || ok=no; done
  echo "$ds $stage completed $ok"
  [[ "$ok" == yes ]] || exit 1
done
