#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$#" != 7 || "$1" != "--released" || "$2" != "--work" || "$4" != "--receipts" || "$6" != "--approved-sha256" ]]; then
    printf 'Usage after user release: %s --released --work ABS_V6_RESULTS_DIR --receipts ABS_PRIVATE_REVIEW_DIR --approved-sha256 SHA\n' "$0" >&2
    exit 2
fi
cd -- "$root/../.."
set -o noclobber
exec 3>"$root/logs/run.log"
"$root/scripts/run.sh" formal "$@" 2>&1 | tee /dev/fd/3
