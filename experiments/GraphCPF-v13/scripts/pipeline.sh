#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec "$PYTHON" -B src/main13.py "$@"
