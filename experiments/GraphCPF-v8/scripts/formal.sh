#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
umask 077
if [[ $# != 4 || $1 != --snapshot || ! $2 =~ ^[0-9a-f]{64}$ || $3 != --digest-dir || $4 != /* || -e $4 || -L $4 ]]; then
    echo 'Usage: bash scripts/formal.sh --snapshot REVIEWED_SHA256 --digest-dir /new/external/path' >&2
    exit 2
fi
set -C
exec 3>logs/run.log
{
    trap 'echo "EXIT $? seconds $SECONDS"' EXIT
    bash scripts/run.sh automatic "$@"
} 2>&1 | tee /dev/fd/3
