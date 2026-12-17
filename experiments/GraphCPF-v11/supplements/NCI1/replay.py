"""Read-only, post-freeze NCI1 diagnostic. No model execution or formal score receipt."""
import argparse
from pathlib import Path
import os
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import flow11 as f
import history11
import ledger11
import stats11
from runtime11 import require

LOCK = "81d8ff9dc3c2cc160eb4e4b637e74c27c721b01164840349efca94ab89e2375b"
BLIND = "06c2adfa71aced76d6b8a36a68beb43e81acf81013d14342db277fd333f40722"
FREEZE = "3d61ce6423dfacbefba8ef53c982af39ce56c7ac7157f4d3d537300a436156aa"
OUTPUTS = ("unit_metrics.json", "statistics.json")
TAG = dict(dataset="NCI1", design_version="1.3", exploratory=True, formal=False,
           original_blind_sha256=BLIND, original_snapshot=LOCK, original_freeze_receipt=FREEZE)


def independent(y, z, metrics):
    """Second calculation of ACC, AUROC (midrank ties) and NLL."""
    pos, neg = z[y == 1], np.sort(z[y == 0])
    twice = neg.searchsorted(pos, "left") + neg.searchsorted(pos, "right")
    correct = np.count_nonzero(pos > 0) + np.count_nonzero(neg <= 0)
    vals = [100 * correct / len(z), 50 * twice.sum() / (len(pos) * len(neg)),
            (np.logaddexp(0, -pos).sum() + np.logaddexp(0, neg).sum()) / len(z)]
    for key, val in zip(("acc", "auc", "nll"), vals):
        require(abs(metrics[key] - val) < 1e-12, "metric check " + key)


def unit(row, y, hist):
    margins = row["margins"]
    scores = {}
    for k in f.C["keys"]:
        z = margins[k]
        scores[k] = ledger11.metrics(y, z)[0]
        independent(y, z, scores[k])
    init = scores["Strong_Init"]
    errors = {k: abs(init[k] - hist[k]) for k in ("acc", "auc", "nll")}
    require(errors["acc"] == 0 and errors["nll"] <= 1e-9, "unexpected history error")
    # Run the frozen historical check unchanged. Record its verdict separately.
    failed = None
    try:
        ledger11.check_history(init, hist, False)
    except ValueError as exc:
        if str(exc) != "Strong_Init historical auc" or errors["auc"] <= 1e-9:
            raise
        failed = str(exc)
    require(bool(failed) == (errors["auc"] > 1e-9))
    edges = np.lexsort((row["ids"], row["edge_counts"]))
    buckets = {}
    for track, p in [("Main", ""), ("Strong", "Strong_")]:
        a, b = scores[p+"Wrong1"], scores[p+"Wrong2"]
        scores[p+"WrongAvg"] = {k: (a[k]+b[k])/2 for k in a}
        base = {k: margins[p+k] for k in f.A["default_keys"]}
        groups = dict(full=np.arange(len(y)), near=np.flatnonzero(abs(base["Native"]) <= .5))
        groups.update({f"edges{j}": idx for j, idx in enumerate(np.array_split(edges, 3), 1)})
        buckets[track] = {k: ledger11.bucket(y, base, idx, False) for k, idx in groups.items()}
    return dict(source=row["source"], target=row["target"], seed=row["seed"], metrics=scores,
                buckets=buckets, historical_abs_error=errors, historical_failure=failed)


def validate(flow, output, expected_receipt):
    blind = flow.repo / "blind_manifest.json"
    diag = flow.repo / "diagnostic_summary.json"
    # The pinned manifest and receipt determine all file names and commitments.
    manifest = f.read(blind, BLIND)
    flow.files = manifest["files"]
    require(set(flow.files) == f.expected() and len(flow.files) == 1548)
    flow.chain = dict(manifest["chain"], freeze=FREEZE)
    paths = {k: flow.receipt / k / "receipt" for k in f.CHAIN[:-1]}
    script = Path(__file__).resolve()
    extra = [blind, diag, *paths.values(), *f.PUBLIC, *(f.ROOT / k for k in flow.code), script]
    if expected_receipt:
        extra.extend(output / k for k in (*OUTPUTS, "supplement.json"))
    # Keep the original role, read-only inputs and deferred shard reads.
    flow.sandbox(flow.files, [] if expected_receipt else [output], extra,
                 late=[flow.shard(s) for s in f.D])
    f.private(flow.receipt)
    require(f.snapshot() == flow.code and f.sha(f.encode(flow.code)) == LOCK)
    for path, checksum in f.PUBLIC.items():
        f.get(path, checksum)
    previous, data = {}, {}
    for k, path in paths.items():
        f.private(path.parent)
        packet = f.read(path, flow.chain[k])
        require(packet["stage"] == k and packet["dataset"] == "NCI1"
                and packet["snapshot"] == LOCK and packet["previous"] == previous)
        previous[k] = flow.chain[k]
        data[k] = packet["data"]
    require(previous == flow.chain and data["freeze"]["blind"] == BLIND)
    summary = data["freeze"]["summary"]
    require(f.get(blind, BLIND) == f.encode(flow.manifest(summary)))
    require(f.read(diag, summary)["smoke"] is False)
    require(data["units"]["files"] == flow.files)
    require(data["source"]["files"] == {k: flow.files[k] for k in f.expected(True)})
    require(data["prepare"]["graphs"] == {k: flow.files[k] for k in flow.files if k.startswith("graph-")})
    flow.shards = data["prepare"]["shards"]
    require(set(flow.shards) == set(map(str, f.D)))
    for k, digest in flow.files.items():
        f.get(flow.path(k), digest)
    rows = ledger11.ordered(flow.payload())
    for s in f.D:
        require(flow.shards[str(s)]["ids"] == f.sha(f.encode(f.ids(s, False))))
    require(len(set(np.concatenate([f.ids(s, False) for s in f.D]))) == sum(f.C["domain_counts"]))
    if expected_receipt:
        rec = f.read(output / "supplement.json", expected_receipt)
        require(rec["inputs"] == previous and rec["script_sha256"] == f.digest(script))
        require(set(rec["files"]) == set(OUTPUTS))
        for name in OUTPUTS:
            f.get(output / name, rec["files"][name])
    return rows, previous, f.digest(script)


def run(receipts, output, expected_receipt):
    flow = f.Flow(receipts, LOCK, f.C["execution"])
    rows, chain, script = validate(flow, output, expected_receipt)
    histories = [history11.historical(f.C, f.REPO, r["source"], r["target"], r["seed"]) for r in rows]
    print("Validated before label access: original freeze, snapshot, receipts, all 1548 objects,"
          " graph order, routing, historical anchors and any prior supplemental outputs.", flush=True)
    ys = {s: flow.labels(s, f.ids(s, False)) for s in f.D}
    units = [unit(r, ys[r["target"]], h) for r, h in zip(rows, histories)]
    nfail = sum(r["historical_failure"] is not None for r in units)
    require(nfail > 0, "first-run historical failure not reproduced")
    a = stats11.estimates(f.C, f.A, units)
    require(len(a["pairs"]) == 57 and len(a["arms"]) == 36)
    grid = stats11.grid_summary(f.A, a, "acc")
    require(len(grid["cells"]) == 9)
    meta = dict(**TAG, units_count=len(units), predictions=f.C["predictions"], metric="acc",
                failed_historical_auc_units=nfail, original_gate_passed=False)
    # No formal eligibility flag, no replacement of Strong_Init by historical scores.
    ref = ledger11.references(f.C, dict(**a, metric="acc", complete=True))
    files = {
        "unit_metrics.json": ledger11.encode(dict(**meta, units=units)),
        "statistics.json": ledger11.encode(dict(**meta, **a, grid=grid, references=ref)),
    }
    result = dict(**meta, inputs=chain, script_sha256=script,
                  files={k: f.sha(v) for k, v in files.items()})
    files["supplement.json"] = ledger11.encode(result)
    for k, b in files.items():
        if expected_receipt:
            require(f.get(output / k) == b, "supplemental byte mismatch " + k)
        else:
            f.publish(output / k, b)
    return dict(receipt=f.sha(files["supplement.json"]), failed_auc=nfail, access=flow.access)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", metavar="SUPPLEMENT_SHA256")
    args = parser.parse_args()
    require(f.ID == "NCI1" and f.C["K"] == f.A["K"] == 0 and not os.environ.get("CUDA_VISIBLE_DEVICES"))
    require(args.verify is None or len(args.verify) == 64)
    require(args.output.resolve() == args.output and not args.output.is_relative_to(f.REPO))
    require(not args.output.is_relative_to(args.receipts) and args.receipts.resolve() == args.receipts)
    f.env()
    if args.verify is None:
        args.output.mkdir(mode=0o700)
    f.private(args.output)
    print("Supplement only, original experiment remains unscored.", flush=True)
    result = f.one("independent-check" if args.verify else "supplement",
                   lambda: run(args.receipts, args.output, args.verify))
    print("SUPPLEMENT", "BYTE-CHECK PASSED" if args.verify else "EVALUATED", result)
