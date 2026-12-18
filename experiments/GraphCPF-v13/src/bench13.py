"""Four simultaneous source queues, real unlabeled graphs, synthetic binary responses."""

from math import ceil
from runtime13 import (
    torch,
    np,
    require,
    monotonic,
    publish,
    encode,
    environment,
    inventory,
    Path,
    sha,
    blob,
)
from flow13 import Broker, D, TRACKS, jobs


def sizes(gs):
    import search13

    H, _, _ = search13.holdout(gs)
    sizes = [len(H) - len(H) // 4, len(H), len(gs) - len(gs) // 4]
    # A deterministic upper-load sample which includes the largest graph and tail.
    order = sorted(range(len(gs)), key=lambda k: -len(gs[k]["x"]))
    return [jobs.take(gs, sorted(order[:n])) for n in sizes]


def teacher(j, r, s, gate, calibrate):
    import host13

    gs = j.load(f"graphs{r}/{s}")
    samples = sizes(gs)

    def build(a):
        return host13.benchmark(j.cfg, r, a, np.arange(len(a)) % 2, s, 123, 456, device=j.device)

    def sync():
        torch.cuda.synchronize()

    warm = build(samples[-1])
    for _ in range(6):
        warm.step()
    sync()
    del warm
    j.times["startup"] = monotonic() - j.start
    rows = []
    for scale, a in enumerate(samples):
        batches = ceil(len(a) / 64)
        for rep in range(3 + int(calibrate and scale == 2)):
            epochs = 200 if rep == 3 else ceil(50 / batches)
            gate.wait(180)
            start = monotonic()
            t = build(a)
            seen = sum(t.step() for _ in range(epochs * batches))
            sync()
            end = monotonic()
            stats = {}
            state = t.finish(stats)
            require(seen == epochs * len(a) and t.updates == epochs * batches)
            rows.append(
                dict(
                    scale=scale,
                    n=len(a),
                    tail=len(a) % 64,
                    updates=t.updates,
                    epochs=epochs,
                    seconds=end - start,
                    stats=stats,
                    checksum=sha(blob(state)),
                )
            )
    j.times["rows"] = rows


def sweep(b, r, kind, fn, slots, deps):
    import multiprocessing

    def synchronized(j, *args):
        try:
            fn(j, *args)
        except BaseException:
            gate.abort()
            raise

    waves = {}
    reference = {}
    for n in slots:
        env = environment()
        require(
            env["cpus"] >= 4 * n and env["memory"] > 4 * n * 2**31 and env["disk"] > 100 * 2**30,
            "capacity",
        )
        inventory()
        gate = multiprocessing.get_context("fork").Barrier(4 * n)
        keys = []
        for lane in range(n):
            for s in D:
                k = f"{kind}{r}-{n}-{s}-{lane}"
                keys.append(k)
                b.job(k, synchronized, (r, s, gate, n == 1), deps(r, s), s=s, gpu=True)
        b.stage(kind + r + str(n), n)
        rows = [b.records[k] for k in keys]
        for idx, rec in enumerate(rows):
            for z, v in enumerate(rec["rows"]):
                if v.get("epochs") == 200:
                    continue
                key = (idx % 4, z)
                require(
                    reference.setdefault(key, v["checksum"]) == v["checksum"],
                    f"parallel mismatch {kind} {r} {n} {key}",
                )
        safe = all(
            sum(x.get("gpu_peak", 0) + 1024 * 2**20 for x in rows[s::4]) <= 0.8 * 24576 * 2**20
            for s in D
        )
        safe &= sum(x["rss_kib"] for x in rows) * 1024 < 0.8 * env["memory"]
        waves[n] = dict(safe=safe, rows=rows, wall=b.phases[-1]["seconds"], env=env)
        publish(b.work / f"{kind}{r}-{n}.json", encode(waves[n]))
    return waves


def bench_train(dataset, work):
    environment()
    b = Broker(dataset, work, cuda=True)

    b.start()
    b.views()

    for r in TRACKS:
        sweep(
            b,
            r,
            "training",
            teacher,
            b.plan["budget"]["training_jobs"],
            lambda r, s: [f"graphs{r}/{s}"],
        )

    b.close()


def synthetic_prepare(j, s, raw):
    j.raw = raw
    jobs.prepare(j, s)


def synthetic_history(j, *args):
    j.smoke = True
    jobs.historical(j, *args)


def windows(j, r, s, phase, i, calibrate):
    import probe13

    nested = phase == "inner"
    gs = j.load(f"splitinner{r}{s}/graphs8" if nested else f"graphs{r}/{s}")
    y = jobs.labels(j.load(f"splitinner{r}{s}/8" if nested else f"prepare{s}/labels"), gs)
    teachers = {e: j.load(f"train{phase}{r}{s}{e}/{i}") for e in range(8)}
    source = j.load(f"traininner{r}{s}8{i}/{i}" if nested else f"history{r}{s}{i}/first4")
    run, info = probe13.window(
        j.cfg, j.plan, r, s, i, gs, y, teachers, source, nested=nested, device=j.device
    )
    require(info["numerics"]["probability_max"] < 1e-4)
    key = "H09" if nested else "Full"
    run(steps=3, key=key)
    windows = []
    for steps in [50] * 3 + ([100] if calibrate else []):
        torch.cuda.synchronize()
        begin = monotonic()
        result = run(steps=steps, key=key)
        torch.cuda.synchronize()
        windows.append(dict(steps=steps, seconds=monotonic() - begin, checksum=sha(encode(result))))
    j.times["windows"] = windows


def capacity(rows, n):
    env = environment()
    require(env["cpus"] >= 4 * n and env["disk"] > 100 * 2**30, "capacity")
    safe = True
    rss = 0
    for s in D:
        queue = [row for row in rows if row["source"] == s]
        rss += sum(sorted((row["rss_kib"] for row in queue), reverse=True)[:n])
        peak = sorted((row["gpu_peak"] + 2**30 for row in queue if "gpu_peak" in row), reverse=True)
        safe &= sum(peak[:n]) <= 0.8 * 24576 * 2**20
    return safe and rss * 1024 < 0.8 * env["memory"]


class Trial(Broker):
    """Run the registered source queues. Retain the last width's outputs for downstream roles."""

    def __init__(self, dataset, base):
        super().__init__(dataset, base / "work", cuda=True, slots=(8, 3, 3))
        self.base = base
        self.specs = []
        self.stages = {}
        self.fixed = {}

    def job(self, name, fn, args=(), deps=(), extra=(), s=0, gpu=False):
        if fn is jobs.prepare:
            fn, args, extra = (
                synthetic_prepare,
                (*args, self.base),
                [self.base / self.label.name, *self.indices],
            )
        elif fn is jobs.historical:
            fn, deps, extra, gpu = synthetic_history, [*deps, f"prepare{s}/labels"], [], True
        self.specs.append((name, fn, args, deps, extra, s, gpu))

    def stage(self, name, limit):
        from runtime13 import os

        specs, self.specs = self.specs, []
        first = specs[0][1]
        repeat = first in (
            jobs.train,
            jobs.control,
            jobs.validation,
            jobs.blind,
            jobs.wrong,
            jobs.unit,
        )
        widths = (
            self.plan["budget"]["training_jobs"]
            if first is jobs.train
            else [1, 2, 3] if repeat else [limit]
        )
        reference = None
        for n in widths:
            if first is jobs.control:
                for k, fn, args, deps, extra, s, gpu in specs:
                    super().job(f"window{n}{k}", windows, (*args, n == 1), deps, s=s, gpu=True)
                super().stage(f"window{n}{name}", n)
            begin = monotonic()
            # Use the smoke launcher's two-epoch/two-step roles with full-size split files.
            original = self.launcher
            if first in (jobs.train, jobs.control):
                self.launcher = self.short
            for k, fn, args, deps, extra, s, gpu in specs:
                super().job(k, fn, args, deps, extra, s, gpu)
            super().stage(name, n)
            self.launcher = original
            elapsed = monotonic() - begin
            rows = [dict(self.records[k], key=k, source=s) for k, _, _, _, _, s, _ in specs]
            if first is jobs.control:
                for row in rows:
                    probe = self.records[f"window{n}" + row["key"]]
                    row["windows"] = probe["windows"]
                    row["gpu_peak"] = max(row["gpu_peak"], probe["gpu_peak"])
                    row["rss_kib"] = max(row["rss_kib"], probe["rss_kib"])
            if first is jobs.blind:
                for row in rows:
                    for arm in ("Full", "Tuned", "E4", "E28", "E36"):
                        require(
                            row["deployment_load"][arm] > 0 and row["deployment_warmup"][arm] > 0
                        )
                        require(len(row["deployment"][arm]) == len(row["hot"][arm]) == 5)
            names = {k for k, *_ in specs}
            outputs = {k: h for k, h in self.files.items() if k.split("/")[0] in names}
            if repeat:
                signature = [
                    outputs,
                    [[w["checksum"] for w in row.get("windows", [])[:3]] for row in rows],
                ]
                require(reference is None or signature == reference, "parallel mismatch " + name)
                reference = signature
            self.stages.setdefault(name, {})[n] = dict(
                seconds=elapsed, rows=rows, safe=capacity(rows, n), outputs=outputs
            )
            if n != widths[-1]:
                # Keep every independent publication in this private measurement tree.
                archive = self.base / f"{name}-{n}"
                archive.mkdir(mode=0o700)
                for k in names:
                    os.rename(self.work / k, archive / k)
                    del self.records[k]
                for k in outputs:
                    del self.files[k]

    def timed(self, name, fn, *args):
        start = monotonic()
        result = fn(*args)
        self.fixed[name] = monotonic() - start
        return result


def synthetic_score(b, reports, receipt, h, verify):
    """Audit every real-sized commitment in a separate process before decoding labels."""
    import receipts13 as rec
    from runtime13 import one, guard, get, load, read, digest, snapshot

    require(snapshot(b.cfg["dataset"]) == b.snap)
    stage = b.work / "scores"
    if not verify:
        stage.mkdir(mode=0o700)

    def audit():
        late = [b.work / f"prepare{s}/labels" for s in D]
        inputs = [
            *(b.work / k for k in rec.expected(False) if not k.endswith("/labels")),
            *b.indices,
            reports / "blind_manifest.json",
            *(receipt / k for k in ("prepared.json", "ready.json", "blind.json")),
        ]
        if verify:
            inputs.extend(
                [
                    receipt / "scored.json",
                    reports / "diagnostic_manifest.json",
                    *(reports / k for k in rec.REPORTS),
                ]
            )
        guard(inputs, b.forbidden, late=late)
        return rec.audit(b, reports, receipt, h, verify)

    begin = monotonic()
    files = {
        k: v
        for k, v in one("audit", audit).items()
        if k.endswith(("/unit", "/search_lock.json", "/labels"))
    }
    elapsed = monotonic() - begin

    def worker():
        from ledger13 import score_files

        inputs = [b.work / k for k in files if not k.endswith("/labels")]
        shards = [b.work / f"prepare{s}/labels" for s in D]
        if verify:
            inputs.extend(reports / k for k in rec.REPORTS)
        guard([*inputs, *b.indices], b.forbidden, [] if verify else [stage], late=shards)
        audited = monotonic()
        units, locks = rec.assemble(b, files)
        labels = {}
        for s in D:
            k = f"prepare{s}/labels"
            ids, y = load(b.work / k, files[k])
            require(np.array_equal(ids, rec.inp.domain_ids(b.cfg, rec.REPO, s, smoke=b.smoke)))
            labels[s] = y
        assembled = monotonic()
        result = score_files(
            dict(b.cfg, benchmark_full=True), b.plan, units, labels, None, locks, h, synthetic=True
        )
        require(set(result) == rec.REPORTS)
        scored = monotonic()
        hashes = {}
        for k, v in result.items():
            if verify:
                require(get(reports / k) == v, "score bytes")
                hashes[k] = sha(v)
            else:
                hashes[k] = publish(stage / k, v)
        # Proxy the two deferred V12 decodes with the synthetic 140-output ledger.
        begin = monotonic()
        for _ in TRACKS:
            read(
                (reports if verify else stage) / "results_units.json", hashes["results_units.json"]
            )
        return dict(
            hashes=hashes,
            audit=elapsed,
            assemble=assembled - audited,
            score=scored - assembled,
            history_proxy=monotonic() - begin,
        )

    result = one("verify" if verify else "score", worker)
    if verify:
        publish(
            receipt / "verified.json",
            encode(dict(blind=h, scored=digest(receipt / "scored.json"), rescored=True)),
        )
    else:
        hashes = {k: publish(reports / k, get(stage / k, v)) for k, v in result["hashes"].items()}
        diag = publish(
            reports / "diagnostic_manifest.json",
            encode(dict(files=hashes, units=36, predictions=2520, blind_sha256=h)),
        )
        publish(receipt / "scored.json", encode(dict(blind=h, diagnostic=diag)))
    marker = "INDEPENDENT VERIFY" if verify else "SCORED"
    suffix = " rescored=True" if verify else ""
    print(f"{marker} {h} units=36 predictions=2520{suffix}", flush=True)
    return result


def source_check(b):
    from receipts13 import expected

    require(set(b.files) == expected(True))


def blind_check(b):
    from receipts13 import expected

    require(set(b.files) == expected(False))


def trial(dataset, base):
    from runtime13 import git_record, snapshot, REPO, digest
    from main13 import preload
    import receipts13 as rec
    import runpy

    begin = monotonic()
    base.mkdir(mode=0o700)
    receipt, reports = base / "receipt", base / "reports"
    receipt.mkdir(mode=0o700)
    reports.mkdir(mode=0o700)
    b = Trial(dataset, base)
    env = environment()
    preload()
    b.fixed["init"] = monotonic() - begin
    import subprocess

    # Use the read-only registration command, never the automatic action.
    begin = monotonic()
    subprocess.run(["bash", "scripts/run.sh", "list", "--dataset", dataset], check=True)
    markers = runpy.run_path(str(REPO / "scripts/experiment.py"))["markers"]
    b.fixed["registration"] = monotonic() - begin
    for d in b.plan["dataset_order"]:
        b.timed("snapshot" + d, snapshot, d)
    for name in ("automatic", "initial"):
        b.timed(name, git_record, b.cfg)
    b.timed("launcher", b.start)
    from flow13 import Launcher

    b.short = Launcher(Broker(dataset, b.work, smoke=True, cuda=True))
    b.views(True)
    classes = b.cfg["graph_classes"]
    require(len(classes) == 2)
    publish(
        base / b.label.name,
        "".join(f"{classes[i%2]}\n" for i in range(sum(b.cfg["domain_counts"]))).encode(),
    )
    b.prepare()

    for r in TRACKS:
        b.fit(r, "inner")
    for r in TRACKS:
        b.replay(r)
        b.fit(r, "final")
    b.short.close()
    b.timed("sourceCoordinator", b.coordinated, source_check)
    b.timed("prepared", publish, receipt / "prepared.json", encode(rec.prepared(b)))
    ready = b.timed("ready", rec.barrier, b, receipt)
    for r in TRACKS:
        b.predict(r)
    b.timed("blindCoordinator", b.coordinated, blind_check)
    h = b.timed("freeze", rec.freeze, b, reports, receipt, ready)
    b.timed("close", b.close)
    score = b.timed("score", synthetic_score, b, reports, receipt, h, False)
    verify = b.timed("verify", synthetic_score, b, reports, receipt, h, True)
    require(score["hashes"] == verify["hashes"])
    b.timed("terminal", git_record, b.cfg)
    begin = monotonic()
    require(snapshot(dataset) == b.snap)
    from statistics import median

    deployments = {}
    for r in TRACKS:
        rows = [v["deployment"] for k, v in b.records.items() if k.startswith("blind" + r)]
        deployments[r] = {arm: sum(median(row[arm]) for row in rows) for arm in rows[0]}
    chain = {p.name: digest(p) for p in receipt.glob("*.json")}
    size = sum(p.stat().st_size for p in b.work.rglob("*") if p.is_file())
    publish(
        reports / "run_record.json",
        encode(
            dict(
                deployment=deployments,
                records=b.records,
                phases=b.phases,
                environment=env,
                receipts=chain,
                bytes=size,
                snapshot=b.snap,
            )
        ),
    )
    require(digest(reports / "blind_manifest.json") == h)
    # Exercise the public post-run log check on the actual synthetic milestones.
    log = base.parent / f"trial-{dataset}.log"
    markers(log.read_text(), h, 36, 2520)
    b.fixed["finish"] = monotonic() - begin
    publish(
        base / "timings.json",
        encode(
            dict(
                stages=b.stages,
                fixed=b.fixed,
                score=score,
                verify=verify,
                snapshot=sha(encode(b.snap)),
            )
        ),
    )


if __name__ == "__main__":
    import sys
    from flow13 import preflight

    phase, d, root, begin = sys.argv[1:]
    entry = monotonic() - float(begin)
    root = Path(root)
    if phase == "preflight":
        path = root / ("pre1" + d)
        publish(path / "pre.json", encode(preflight(d, path)))
    elif phase == "train":
        bench_train(d, root / ("train1" + d))
    else:
        require(phase == "trial")
        path = root / ("trial" + d)
        trial(d, path)
        publish(path / "entry.json", encode(dict(seconds=entry)))
