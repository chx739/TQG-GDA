"""V12 reviewed entry points. Only automatic can request real labels."""

import argparse
from flow12 import *
import bench12


def policy_for(path):
    r = read(path)
    require(r["dataset"] == ID and r["cards"] == cards())
    require(r["assets"]["snapshot"] == sha(encode(snapshot())), "benchmark snapshot")
    require(r["shared"] is shared_gpus(), "benchmark sharing mode")
    selected = {}
    reservations = {}
    for stage in ("source", "target"):
        rates = {}
        rows = r["matrix"][stage]
        for level in bench12.LEVELS:
            row = rows[str(level)]
            if "excluded" in row:
                continue
            bench12.compare(rows["1"], row)
            require(len(row["cards"]) == 4)
            if all(bench12.safe(c["peak_mib"], c["total_mib"]) for c in row["cards"]):
                rates[level] = min(bench12.median(c["rates"]) for c in row["cards"])
        selected[stage] = bench12.select(rates)
        reservations[stage] = max(bench12.worker_mib(row) for row in rows.values() if "cards" in row)
    require(selected == r["selected"])
    return dict(
        cards=cards(), benchmark=digest(path), shared=shared_gpus(), worker_mib=reservations, **selected
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=("automatic", "fixture", "verify", "preflight", "bench", "snapshot", "archive")
    )
    p.add_argument("--digest-dir", type=Path)
    p.add_argument("--snapshot")
    p.add_argument("--blind-sha256")
    p.add_argument("--flip", type=int, choices=list(D))
    a = p.parse_args()
    os.umask(0o077)
    setup()
    lock = sha(encode(snapshot()))
    print("snapshot", lock, flush=True)
    print(ID, env(), flush=True)
    if a.action == "snapshot":
        return
    if a.action == "preflight":
        preflight(a.digest_dir or Path(tempfile.mkdtemp(prefix="v12-unified-")) / "inputs")
        return
    if a.action == "archive":
        # Independent analysis arrives later. Seal a new archive, never edit the run record.
        require(a.snapshot == lock and not (REPO / ".synthetic-v12-unified").exists())
        reports = ROOT / "reports" / ID
        record = read(reports / "run_record.json")
        require(record["snapshot"] == lock and record["blind_sha256"] == a.blind_sha256)
        for k, h in record["files"].items():
            get(ROOT / k, h)
        for path in [
            reports / "ANALYSIS.md",
            reports / "run_record.json",
            ROOT / "logs" / ID / "unit_tests.log",
        ]:
            record["files"][str(path.relative_to(ROOT))] = digest(path)
        publish(reports / "archive.json", encode(record))
        return
    import torch._dynamo
    import source12, transfer12, stats12

    if a.action == "bench":
        bench12.benchmark(a.digest_dir)
        return
    smoke = (REPO / ".synthetic-v12-unified").is_file()
    if smoke:
        require(read(REPO / ".synthetic-v12-unified") == dict(snapshot=lock, dataset=ID))
    require(a.action == "verify" or smoke == (a.action == "fixture"), "synthetic isolation")
    require(a.action == "fixture" or (a.flip is None and a.snapshot == lock and C["status"] == "ready"))
    if a.action == "verify":
        policy = read(ROOT / "reports" / ID / BLIND, a.blind_sha256)["run"]["policy"]
        Flow(a.digest_dir, lock, policy, smoke).verify(a.blind_sha256)
        return
    log = ROOT / "logs" / ID / "run.log"
    require(log.resolve() == log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("xb") as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
    start = monotonic()
    if smoke:
        device = os.environ["GRAPHCPF_DEVICE"]
        require(device in ("cpu", "cuda"))
        policy = dict(
            cards=cards() if device == "cuda" else [], source=2, target=2, shared=shared_gpus()
        )
    else:
        policy = policy_for(external(Path(os.environ["V12_BENCH_" + ID.upper()])))
        subprocess.run(["git", "rev-parse", "HEAD"], check=True)
        subprocess.run(["git", "status", "--short"], check=True)
        preflight(a.digest_dir.with_name(a.digest_dir.name + "-preflight"))
    print(ID, env(), lock, policy, flush=True)
    flow = Flow(a.digest_dir, lock, policy, smoke, a.flip)
    blind = flow.run()
    print("elapsed", monotonic() - start, "exit=0", flush=True)
    os.fsync(1)
    flow.archive(blind, log)


if __name__ == "__main__":
    main()
