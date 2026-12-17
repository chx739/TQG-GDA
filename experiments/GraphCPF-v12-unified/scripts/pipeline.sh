#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
exec "$PYTHON" -B -u src/main12.py "$@"
