#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
if [[ "$#" == 2 && "$1" == --digest-dir ]]; then
  set -C
  exec 3>logs/run.log
  bash scripts/run.sh automatic "$@" 2>&1 | tee /dev/fd/3
elif [[ "$#" == 4 && "$1" == --digest-dir && "$3" == --mode && "$4" =~ ^(cpu|serial|parallel)$ ]]; then
  bash scripts/run.sh automatic "$@"
else
  echo 'Usage: bash scripts/formal.sh --digest-dir /new/external/path' >&2
  exit 2
fi
