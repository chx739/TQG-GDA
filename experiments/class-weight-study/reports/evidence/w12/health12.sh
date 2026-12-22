#!/usr/bin/env bash
set -euC
umask 077
cd /root/autodl-tmp/weightstudy-1222
exec >"approvals/$1.health" 2>&1
shift
while :; do
  date -Is
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv || true
  df -h . | tail -1
  live=0
  for lane in "$@"; do
    if [[ -f "approvals/$lane.exit" ]]; then
      echo "$lane exit $(cat "approvals/$lane.exit")"
    elif tmux has-session -t "=$lane" 2>/dev/null; then
      live=1
    else
      echo "$lane missing"
    fi
    if [[ -s "approvals/$lane.log" ]]; then
      last=$(tail -1 "approvals/$lane.log")
      echo "$last"
      verified=$(grep -c '^VERIFIED ' "approvals/$lane.log" || :)
      echo "completed $verified/4"
      run=$(echo "$last" | awk '{print $2}')
      if [[ -f "approvals/$run.log" ]]; then tail -3 "approvals/$run.log"; fi
    fi
  done
  if ((live == 0)); then break; fi
  sleep 900
done
