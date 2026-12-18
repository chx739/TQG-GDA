"""Stage dispatcher. No real training in the acceptance commands."""

import argparse
import os
import sys
import tempfile
import traceback
import time
from runtime13 import (
    ROOT,
    REPO,
    Path,
    read,
    publish,
    digest,
    require,
    sha,
    encode,
    snapshot,
    environment,
    git_record,
    monotonic,
)
from flow13 import Broker, TRACKS, preflight
from receipts13 import prepared, barrier, freeze, rescore


def preload():
    import history13, host13, policy13, answers13, search13
    import torch._dynamo


def paths(dataset):
    return ROOT / "results" / dataset, ROOT / "reports" / dataset, ROOT / "logs" / dataset


def source_phase(b):
    b.views(not b.smoke)
    b.prepare()
    for r in TRACKS:
        b.fit(r, "inner")
    for r in TRACKS:
        b.replay(r)
        b.fit(r, "final")


def blind_phase(b):
    for r in TRACKS:
        b.predict(r)


def execute(b, reports, receipt):
    start = monotonic()
    b.start()
    try:
        b.coordinated(source_phase)
        publish(receipt / "prepared.json", encode(prepared(b)))
        ready = barrier(b, receipt)
        b.coordinated(blind_phase)
        h = freeze(b, reports, receipt, ready)
    finally:
        b.close()
    score = rescore(b, reports, receipt, h)
    verify = rescore(b, reports, receipt, h, True)
    deployments = {}
    if not b.smoke:
        from statistics import median

        for r in TRACKS:
            rows = [v["deployment"] for k, v in b.records.items() if k.startswith("blind" + r)]
            deployments[r] = {arm: sum(median(row[arm]) for row in rows) for arm in rows[0]}
    return dict(
        blind=h,
        deployment=deployments,
        phases=b.phases,
        score=score,
        verify=verify,
        total=monotonic() - start,
        records=b.records,
        bytes=sum(p.stat().st_size for p in b.work.rglob("*") if p.is_file()),
    )


def run(dataset, receipt, smoke, cuda, slots, lock):
    results, reports, logs = paths(dataset)
    results.mkdir(mode=0o700, parents=True, exist_ok=True)
    logs.mkdir(mode=0o700, parents=True, exist_ok=True)
    reports.mkdir(mode=0o700, parents=True, exist_ok=True)
    receipt.mkdir(mode=0o700)
    b = Broker(dataset, results / receipt.name, smoke, cuda, slots)
    require(sha(encode(b.snap)) == lock, "execution snapshot")
    with (logs / "run.log").open("x") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            env = environment()
            before = None if smoke else git_record(b.cfg)
            print("environment", env, "slots", slots, "lock", lock, flush=True)
            record = execute(b, reports, receipt)
            after = None if smoke else git_record(b.cfg)
            require(
                (smoke or all(before[k] == after[k] for k in ("head", "branch", "protected")))
                and b.snap == snapshot(dataset),
                "workspace changed",
            )
            chain = {p.name: digest(p) for p in receipt.glob("*.json")}
            publish(
                reports / "run_record.json",
                encode(
                    dict(
                        record,
                        environment=env,
                        slots=slots,
                        initial=before,
                        terminal=after,
                        snapshot=lock,
                        receipts=chain,
                        exit_code=0,
                    )
                ),
            )
            print(
                "seconds",
                record["total"],
                "score",
                record["score"],
                "verify",
                record["verify"],
                "exit_code=0",
                flush=True,
            )
        except BaseException:
            traceback.print_exc()
            print("exit_code=1", flush=True)
            raise


def archive(dataset, reports, receipt, h, lock):
    record = read(reports / "run_record.json")
    require(record["blind"] == h and record["snapshot"] == lock and record["exit_code"] == 0)
    require(
        set(record["receipts"])
        == {k + ".json" for k in ("prepared", "ready", "blind", "scored", "verified")}
    )
    for k, v in record["receipts"].items():
        require(digest(receipt / k) == v)
    verified = read(receipt / "verified.json")
    require(verified == dict(blind=h, scored=digest(receipt / "scored.json"), rescored=True))
    diag = digest(reports / "diagnostic_manifest.json")
    require(
        digest(reports / "blind_manifest.json") == h
        and read(receipt / "scored.json") == dict(blind=h, diagnostic=diag)
    )
    for k, v in read(reports / "diagnostic_manifest.json")["files"].items():
        require(digest(reports / k) == v)
    logs = ROOT / "logs" / dataset
    files = [
        reports / "ANALYSIS.md",
        reports / "run_record.json",
        logs / "run.log",
        logs / "unit_tests.log",
        logs / "preflight.log",
        logs / "benchmark.log",
    ]
    require(all(f.stat().st_size > 0 for f in files))
    return publish(
        reports / "archive.json",
        encode(
            dict(
                reports=f"reports/{dataset}",
                log=f"logs/{dataset}/run.log",
                blind_sha256=h,
                diagnostic_sha256=diag,
                snapshot=lock,
                files={str(p.relative_to(ROOT)): digest(p) for p in files},
            )
        ),
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["preflight", "automatic", "verify", "archive", "synthetic", "lock"]
    )
    parser.add_argument("--digest-dir", type=Path)
    parser.add_argument("--snapshot")
    parser.add_argument("--blind-sha256")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--slots", nargs=3, type=int)
    a = parser.parse_args()
    dataset = os.environ["GRAPHCPF_DATASET"]
    plan = read(ROOT / "configs/plan.json")
    require(dataset in plan["dataset_order"])
    path = ROOT / f"datasets/{dataset}/plan.json"
    require(Path(os.environ.get("GRAPHCPF_PLAN", path)) == path)
    cfg = read(path)
    lock = sha(encode(snapshot(dataset)))
    if a.action == "lock":
        print(dataset, lock, git_record(cfg)["diff"] if not cfg.get("synthetic_fixture") else "fixture")
        return
    if a.action == "preflight":
        work = Path(tempfile.mkdtemp(prefix="preflight-")) / "assets"
        require(not work.is_relative_to(REPO))
        print(encode(preflight(dataset, work)).decode())
        return
    receipt = a.digest_dir
    require(receipt.is_absolute() and receipt.resolve() == receipt and not receipt.is_relative_to(REPO))
    require(a.snapshot == lock, "reviewed snapshot")
    results, reports, logs = paths(dataset)
    if a.action == "synthetic":
        require(cfg.get("synthetic_fixture") is True and a.device and a.slots)
        run(dataset, receipt, True, a.device == "cuda", a.slots, lock)
    elif a.action == "automatic":
        require(cfg["status"] == "ready" and not cfg.get("synthetic_fixture"))
        review = read(Path(os.environ["V13_REVIEW"]))
        require(all(sha(encode(snapshot(k))) == review[k]["snapshot"] for k in plan["dataset_order"]))
        row = review[dataset]
        require(git_record(cfg)["diff"] == row["diff"], "reviewed diff")
        require(row["review"] == "PASS" and row["terminal"] == "PASS")
        require(
            row["digest_dir"] == str(receipt) and float(os.environ["V13_DEADLINE"]) > time.time() + 300
        )
        require(
            0 < row["conservative_total"] <= 39600
            and row["conservative_total"] >= row["regular_total"] > 0
        )
        require(set(row["slots"]) == set(TRACKS))
        require(
            all(
                n in plan["budget"][k + "_jobs"]
                for slots in row["slots"].values()
                for k, n in zip(("training", "policy", "blind"), slots, strict=True)
            )
        )
        run(dataset, receipt, False, True, row["slots"], lock)
    elif a.action == "verify":
        environment()
        b = Broker(dataset, results / receipt.name, smoke=bool(cfg.get("synthetic_fixture")))
        rescore(b, reports, receipt, a.blind_sha256, True, True)
    else:
        print(archive(dataset, reports, receipt, a.blind_sha256, lock))


if __name__ == "__main__":
    main()
