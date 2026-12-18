#!/usr/bin/env bash
# Only run after the independent reviewer and coordinator have confirmed these locks.
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
export PYTHONPATH="$PWD/src"
exec "$PYTHON" -B - "$@" <<'PY'
from runtime13 import Path,read,require,ROOT,REPO,encode,publish,git_record,sha,snapshot
from budget13 import PLAN,identity,summarize
import sys
parent,approval,first=map(Path,sys.argv[1:])
for p in (parent,approval,first):
    require(p.is_absolute() and p.resolve()==p and not p.is_relative_to(REPO))
review=read(approval)
# Pre-run scope reduction. Retain all measured fixed costs, use U services only.
measured=read(first/"estimate.json", "36924ea86e4e981fa7c0cc02af835b3a2d286317c6f3e4fd049178109b2cebe0")
manifest=read(first/"measurement.json", "35c67a1aa11065ba8def90bd29fe1f9a0c44f0a59bc85d3c340d857fe3953589")
current=identity()
require(manifest["start"]["identity"]==measured["identity"])
require(all(measured["identity"][k]==v for k,v in current.items() if k!="locks"))
data=measured["datasets"]
for d,entry in data.items():
    require(measured["identity"]["locks"][d]["diff"]==current["locks"][d]["diff"])
    entry["tracks"]={"U":entry["tracks"]["U"]}
    for pos,key in enumerate(("regular","upper")):
        entry[key]=sum(v[pos] for v in entry["fixed"].values())+sum(v[key] for v in entry["tracks"]["U"].values())
budget=summarize(data,current,measured["measurements"])
budget["timing_basis"]="U services plus all fixed costs from reviewed first measurement"
budget["measurement_locks"]=measured["identity"]["locks"]
require(budget["pass_window"],"hard wall budget")
for d in PLAN["dataset_order"]:
    cfg=read(ROOT/f"datasets/{d}/plan.json")
    row=review[d]
    require(row["measurements"]==budget["measurements"],"reviewed measurement manifests")
    require(row["snapshot"]==sha(encode(snapshot(d))) and row["diff"]==git_record(cfg)["diff"])
    require(cfg["status"]=="ready" and row["review"]=="PASS" and row["terminal"]=="PASS")
    row.update(digest_dir=str(parent/d),regular_total=budget["regular"],conservative_total=budget["conservative"],
               slots={r:[v[k]["slots"] for k in ("training","policy","blind")] for r,v in budget["datasets"][d]["tracks"].items()})
parent.mkdir(mode=0o700)
publish(parent/"budget.json",encode(budget))
publish(parent/"review.json",encode(review))
PY
