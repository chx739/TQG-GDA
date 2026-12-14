#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ ${1:-} != check-design ]]; then
    echo 'Usage: bash scripts/run.sh check-design [--local-assets]' >&2
    exit 2
fi
shift
exec python3 -I -B src/check_design.py "$@"
