#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec /home/hxchen/anaconda3/envs/bfn4jet/bin/python -B "$root/../../scripts/experiment.py" "$(basename "$root")" "$@"
