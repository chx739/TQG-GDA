#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
dest=${1:?new private directory}
[[ $# -le 2 && "$dest" = /* && "$(realpath -m "$dest")" = "$dest" && "$dest" != "$(realpath ../..)"/* ]]
mkdir -m 700 "$dest"
export TMPDIR="$dest" PYTHONPATH="$PWD/src"
nvidia-smi > "$dest/devices.log"
"$PYTHON" -B - "$dest" <<'PY'
import subprocess,sys,time
from budget13 import IDS,start,seal,Path

root=Path(sys.argv[1])
start(root)
for phase in ("preflight","train","trial"):
    for d in IDS:
        with (root/f"{phase}-{d}.log").open("xb") as log:
            subprocess.run([sys.executable,"-B","src/bench13.py",phase,d,str(root),str(time.monotonic())],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
seal(root)
PY
"$PYTHON" -B src/budget13.py "${@:2}" "$dest" > "$dest/estimate.json"
cat "$dest/estimate.json"
