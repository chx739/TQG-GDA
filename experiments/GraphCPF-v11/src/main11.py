"""V11 backend. Only automatic can request real label preparation."""

import argparse
from bench11 import *


def stream(log):
    log.parent.mkdir(parents=True, exist_ok=True)
    require(log.resolve() == log)
    with log.open("xb") as handle:
        os.dup2(handle.fileno(), 1)
        os.dup2(handle.fileno(), 2)


def policy_for(path, lock):
    r = read(path)
    require(r["dataset"] == ID and r["assets"]["snapshot"] == lock and r["cards"] == cards())
    for st in STAGES:
        rates = {}
        for level in LEVELS:
            entry = r["matrix"][st][str(level)]
            if "cards" in entry:
                require(len(entry["cards"]) == 4)
                if all(safe(c["peak_mib"], c["total_mib"]) for c in entry["cards"]):
                    rates[level] = min(median(c["rates"]) for c in entry["cards"])
        require(select(rates, C["resources"]["eligible_jobs_per_card"][st]) == r["selected"][st])
    if C["status"] == "ready":
        # Remeasure the full matrix, then certify the exact registered production policy.
        require(C["execution"]["cards"] == cards())
        for st in STAGES:
            entry = r["matrix"][st][str(C["execution"]["selected"][st])]
            require(
                entry.get("safe") and all(safe(c["peak_mib"], c["total_mib"]) for c in entry["cards"])
            )
        print("remeasured", r["selected"], "registered", C["execution"]["selected"])
        return C["execution"]
    return dict(cards=cards(), selected=r["selected"], evidence=digest(path))


def compare(left, right, flip):
    """Compare only sealed digests. A changed domain never supplies a non-source label."""

    def frozen(receipt):
        reports = receipt / "fixture" / "reports" / ID
        archive = read(reports / "archive.json")
        doc = read(reports / "blind_manifest.json", archive["blind_sha256"])
        require(doc["smoke"] and doc["run"]["snapshot"] == snapshot())
        return doc["files"]

    a, b = map(frozen, (left, right))
    checked = 0
    for s in D:
        if s == flip:
            continue
        for n in range(3):
            for args in tasks(s, n):
                key = job(*args)
                require(a[key] == b[key], "weights " + key)
        for i, x, t in KEYS:
            if s != x:
                continue
            for h in C["tracks"]:
                key = f"pred-{x}-{t}-{i}-{h}"
                require(a[key] == b[key], "prediction " + key)
            checked += 1
    require(checked == (27 if flip is not None else 36))
    print("bitwise", ID, checked, flush=True)


def certify(f):
    """Replay a fixed serial subset from synthetic shards on each original GPU."""
    require(f.smoke and f.cards)
    archive = read(f.repo / "archive.json")
    manifest = read(f.repo / "blind_manifest.json", archive["blind_sha256"])
    require(manifest["run"] == dict(policy=f.policy, snapshot=f.code) and manifest["smoke"])
    f.files = manifest["files"]
    f.shards = read(f.receipt / "prepare" / "receipt", manifest["chain"]["prepare"])["data"]["shards"]
    out = f.receipt.parent / "serial"
    out.mkdir()
    trial = Flow(f.receipt, f.lock, f.policy, True)
    trial.shards = f.shards
    trial.files = f.files.copy()
    trial.new_keys = set()
    trial.work = out
    trial.shard = f.shard

    # For unchanged inputs the sealed area remains read-only.
    def path(key):
        return out / key / "data" if key in trial.new_keys else f.path(key)

    trial.path = path
    chosen = []
    width = len(f.cards)
    for n in range(3):
        for offset in range(0, 4, width):
            require(inventory() == f.cards)
            jobs = []
            for j, card in enumerate(f.cards):
                s = j + offset
                for args in tasks(s, n):
                    _, seed, key, t = args
                    if n == 0:
                        if key == "Strong_Init":
                            continue
                    else:
                        if seed > 0 or (t is not None and t != (s + 1) % 4):
                            continue
                        if "_" in key.removeprefix("Strong_") and not key.endswith("_L3_K4"):
                            continue
                    name = job(*args)
                    for k in [name, "diag-" + name]:
                        trial.new_keys.add(k)
                        trial.directory(k)
                        del trial.files[k]
                    chosen.append(args)
                    jobs.append((name, card, partial(trial.fit, *args, card)))
            trial.batch(jobs, 1)
    for args in chosen:
        name = job(*args)
        require(trial.files[name] == f.files[name], "serial checkpoint " + name)

    def check(s):
        import model11 as m

        t = (s + 1) % 4
        group = [a for a in chosen if a[0] == s]
        keys = (
            {job(*a) for a in group}
            | {f"graph-{t}"}
            | {f"pred-{s}-{t}-{a[1]}-{track(a[2])}" for a in group}
        )
        trial.sandbox(keys)
        graphs = trial.obj(f"graph-{t}")
        for a in group:
            _, i, k, _ = a
            state = trial.obj(job(*a))
            validate_state(state, s, i, k)
            actual = m.predict(C, graphs, state)
            original = trial.data(f"pred-{s}-{t}-{i}-{track(k)}")["margins"][k]
            require(
                actual.tobytes() == np.asarray(original, dtype=np.float64).tobytes(), "serial margin"
            )
        return len(group)

    checked = launch([(str(s), None, partial(check, s)) for s in D])
    print("serial bitwise", ID, "weights and predictions", checked, flush=True)
    publish(
        out / "certificate.json",
        encode(dict(snapshot=f.lock, blind=archive["blind_sha256"], policy=f.policy, jobs=chosen)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=(
            "preflight",
            "bench",
            "fixture",
            "verify",
            "automatic",
            "snapshot",
            "compare",
            "recheck",
            "certify",
        ),
    )
    parser.add_argument("--digest-dir", type=Path)
    parser.add_argument("--snapshot")
    parser.add_argument("--blind-sha256")
    parser.add_argument("--bench", type=Path)
    parser.add_argument("--other", type=Path)
    parser.add_argument("--flip", type=int, choices=list(D))
    parser.add_argument("--serial", action="store_true")
    a = parser.parse_args()
    os.umask(0o077)
    setup()
    lock = sha(encode(snapshot()))
    print("snapshot", lock, flush=True)
    print(ID, env(), flush=True)
    if a.snapshot:
        require(a.snapshot == lock)
    if a.action == "snapshot":
        return
    require(a.action in ("fixture", "compare") or a.flip is None)
    # Import optimizer dependencies on the clean CPU broker, before any fork.
    import torch._dynamo

    if a.action == "preflight":
        if a.digest_dir:
            preflight(a.digest_dir)
        else:
            preflight(Path(tempfile.mkdtemp(prefix="v11-preflight-")) / "cache")
    elif a.action == "bench":
        benchmark(a.digest_dir)
    elif a.action == "compare":
        compare(a.digest_dir, a.other, a.flip)
    elif a.action in ("fixture", "recheck", "certify"):
        policy = (
            policy_for(a.bench, lock)
            if a.bench
            else dict(cards=[], selected=dict(zip(STAGES, [3, 4, 4])))
        )
        if a.serial:
            policy = {**policy, "selected": dict.fromkeys(STAGES, 1)}
        f = Flow(a.digest_dir, lock, policy, True, a.flip)
        if a.action == "certify":
            return certify(f)
        if a.action == "recheck":
            f.verify(read(f.repo / "archive.json")["blind_sha256"])
            return
        external = a.digest_dir.parent / (a.digest_dir.name + ".log")
        log = f.base / "logs" / ID / "run.log"
        stream(external)
        print(ID, env(), lock, policy, flush=True)
        blind = f.run([])
        print("exit=0", flush=True)
        os.fsync(1)
        log.parent.mkdir(parents=True)
        publish(log, get(external))
        f.archive(blind, log)
    else:
        require(C["status"] == "ready" and a.snapshot == lock and not a.serial and not a.bench)
        f = Flow(a.digest_dir, lock, C["execution"])
        if a.action == "verify":
            f.verify(a.blind_sha256)
            return
        log = ROOT / "logs" / ID / "run.log"
        stream(log)
        print(ID, env(), lock, f.policy, flush=True)
        subprocess.run(["git", "status", "--short"], check=True)
        inventory()
        start = monotonic()
        evidence = preflight(a.digest_dir.with_name(a.digest_dir.name + "-preflight"))
        blind = f.run(evidence["replay"])
        print("elapsed", monotonic() - start, "exit=0", flush=True)
        os.fsync(1)
        f.archive(blind, log)


if __name__ == "__main__":
    main()
