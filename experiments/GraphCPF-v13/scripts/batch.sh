#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
export V13_REVIEW="${1:?absolute review JSON required}"
export V13_DEADLINE=$(( $(date +%s) + 39600 ))
exec timeout -k 240s 39300s bash scripts/formal.sh --datasets NCI1,PROTEINS,Mutagenicity --review "$V13_REVIEW"
