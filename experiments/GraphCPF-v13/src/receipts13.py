"""External receipt chain and isolated deterministic re-score."""

from runtime13 import (
    REPO,
    ROOT,
    get,
    read,
    load,
    encode,
    publish,
    sha,
    digest,
    require,
    one,
    guard,
    np,
    monotonic,
    snapshot,
)
from flow13 import D, I, TRACKS, UNITS, inp

REPORTS = {"REPORT.md", "results_units.json", "results_aggregate.json", "diagnostic_summary.json"}


def expected(source):
    keys = set()
    for s in D:
        keys.add(f"prepare{s}/labels")
        for r in TRACKS:
            keys.update(
                [
                    f"graphs{r}/{s}",
                    f"lock{r}{s}/choice",
                    f"lock{r}{s}/search_lock.json",
                    f"splitfinal{r}{s}/rules",
                    f"splitinner{r}{s}/graphslow",
                    f"splitinner{r}{s}/graphshigh",
                    f"splitinner{r}{s}/low",
                    f"splitinner{r}{s}/high",
                ]
            )
            for phase, n in (("inner", 9), ("final", 8)):
                for e in range(n):
                    keys.add(f"split{phase}{r}{s}/graphs{e}")
                    keys.add(f"split{phase}{r}{s}/{e}")
                    keys.update(f"train{phase}{r}{s}{e}{i if e==8 else ''}/{i}-record" for i in I)
                    keys.update(f"train{phase}{r}{s}{e}{i if e==8 else ''}/{i}" for i in I)
                keys.update(f"control{phase}{r}{s}{i}/state" for i in I)
                keys.update(f"control{phase}{r}{s}{i}/inference" for i in I)
            keys.update(f"controlfinal{r}{s}{i}/wrong" for i in I)
            keys.update(f"controlfinal{r}{s}{i}/diagnostics" for i in I)
            keys.update(f"history{r}{s}{i}/{k}" for i in I for k in ("models", "record", "first4"))
            keys.update(f"validate{r}{s}{i}/diagnostics" for i in I)
            keys.update(f"validate{r}{s}{i}/pred" for i in I)
    if not source:
        for s, t, i in UNITS:
            for r in TRACKS:
                k = f"{r}{s}{t}{i}"
                keys.update([f"blind{k}/main", f"blind{k}/g", f"wrong{k}/wrong", f"unit{k}/unit"])
    return keys


def prepared(b):
    return {
        str(s): dict(ids=b.records[f"prepare{s}"]["ids"], shard=b.files[f"prepare{s}/labels"])
        for s in D
    }


def barrier(b, receipt):
    def coord():
        guard([receipt / "prepared.json"], b.deny())
        require(
            set(b.files) == expected(True) and read(receipt / "prepared.json") == prepared(b),
            "source coverage",
        )
        return dict(prepared=digest(receipt / "prepared.json"), sources=sha(encode(b.files)))

    h = publish(receipt / "ready.json", encode(one("ready", coord)))
    print("SOURCE READY", h, flush=True)
    return h


def freeze(b, reports, receipt, ready):
    require(snapshot(b.cfg["dataset"]) == b.snap, "snapshot changed")

    def coord():
        guard([receipt / "ready.json"], b.deny())
        require(set(b.files) == expected(False) and len(UNITS) == 36, "blind coverage")
        get(receipt / "ready.json", ready)
        manifest = dict(
            dataset=b.cfg["dataset"],
            synthetic=b.smoke,
            run=dict(snapshot=b.snap, name=b.work.name),
            ready=ready,
            files=b.files,
            order=UNITS,
            units=36,
            predictions=2520,
        )
        return manifest

    h = publish(reports / "blind_manifest.json", encode(one("freeze", coord)))
    publish(receipt / "blind.json", encode(dict(blind=h, ready=ready)))
    print("BLIND FREEZE", h, flush=True)
    return h


def label_order(k):
    """Validate non-label payloads, split labels, then the four evaluation shards."""
    role, name = k.split("/")
    if role.startswith("prepare") and name == "labels":
        return 2
    return int(role.startswith("split") and (name.isdigit() or name in ("low", "high")))


def audit(b, reports, receipt, h, verify):
    manifest = read(reports / "blind_manifest.json", h)
    require(
        manifest["dataset"] == b.cfg["dataset"]
        and manifest["synthetic"] == b.smoke
        and manifest["run"] == dict(snapshot=b.snap, name=b.work.name)
        and manifest["order"] == list(map(list, UNITS))
        and manifest["units"] == 36
        and manifest["predictions"] == 2520,
        "identity",
    )
    files = manifest["files"]
    require(set(files) == expected(False), "coverage")
    require(read(receipt / "blind.json") == dict(blind=h, ready=manifest["ready"]), "external digest")
    ready = read(receipt / "ready.json", manifest["ready"])
    require(ready["sources"] == sha(encode({k: files[k] for k in expected(True)})), "source commitment")
    prep = read(receipt / "prepared.json", ready["prepared"])
    for s in D:
        index = inp.domain_ids(b.cfg, REPO, s, smoke=b.smoke)
        require(
            prep[str(s)] == dict(ids=sha(index.tobytes()), shard=files[f"prepare{s}/labels"]), "roster"
        )
    if verify:
        scored = read(receipt / "scored.json")
        require(scored["blind"] == h, "score receipt")
        diag = read(reports / "diagnostic_manifest.json", scored["diagnostic"])
        require(
            diag["blind_sha256"] == h
            and diag["units"] == 36
            and diag["predictions"] == 2520
            and set(diag["files"]) == REPORTS
        )
        for k, v in diag["files"].items():
            get(reports / k, v)
    # Check every commitment, including unused branches, before decoding any label shard.
    for k in sorted(files, key=label_order):
        p = b.work / k
        require(
            p.stat().st_mode & 0o777 == 0o600 and p.parent.stat().st_mode & 0o777 == 0o700,
            "permissions",
        )
        get(p, files[k])
    return files


def assemble(b, files):
    locks = {}
    units = {}
    rosters = [inp.domain_ids(b.cfg, REPO, s, smoke=b.smoke) for s in D]
    for r in TRACKS:
        for s in D:
            k = f"lock{r}{s}/search_lock.json"
            lock = read(b.work / k, files[k])
            require(
                (lock["dataset"], lock["track"], lock["source"]) == (b.cfg["dataset"], r, s),
                "lock identity",
            )
            locks[r, s] = lock
        for s, t, i in UNITS:
            k = f"unit{r}{s}{t}{i}/unit"
            a = load(b.work / k, files[k])
            u = units.setdefault((s, t, i), dict(ids=rosters[t], edges=a["edges"], tracks={}))
            require(
                np.array_equal(u["ids"], a["ids"]) and np.array_equal(u["edges"], a["edges"]),
                "unit order",
            )
            scores = a["data"]["scores"]
            require(
                set(scores) == set(b.plan["keys_per_track"])
                and all(
                    np.shape(v) == (len(u["ids"]),) and np.isfinite(v).all() for v in scores.values()
                )
            )
            u["tracks"][r] = a["data"]
    return units, locks


def rescore(b, reports, receipt, h, verify=False, reopen=False):
    require(snapshot(b.cfg["dataset"]) == b.snap, "snapshot")
    stage = b.work / "scores"
    start = monotonic()
    history = {r: b.cfg["tracks"][r]["historical"]["score_only"] for r in TRACKS}
    shards = [b.work / f"prepare{s}/labels" for s in D]

    def integrity():
        # Hash opaque shards last. No score-only path is granted in this process.
        inputs = [
            *(b.work / k for k in expected(False) if not label_order(k)),
            *b.indices,
            reports / "blind_manifest.json",
            *(receipt / k for k in ("prepared.json", "ready.json", "blind.json")),
        ]
        if verify:
            inputs.extend(
                [
                    receipt / "scored.json",
                    reports / "diagnostic_manifest.json",
                    *(reports / k for k in REPORTS),
                ]
            )
        guard(inputs, b.forbidden, late=[b.work / k for k in expected(False) if label_order(k)])
        return audit(b, reports, receipt, h, verify)

    verified = one("integrity", integrity)
    if not verify:
        stage.mkdir(mode=0o700)
    files = {k: v for k, v in verified.items() if k.endswith(("/labels", "/unit", "/search_lock.json"))}
    del verified

    def worker():
        from ledger13 import score_files

        inputs = [*b.indices, *(b.work / k for k in files if not k.endswith("/labels"))]
        if verify:
            inputs.extend([receipt / "scored.json", *(reports / k for k in REPORTS)])
        late = list(shards)
        if not b.smoke:
            late.extend(REPO / k for k in history.values())
        # Bind each consumed byte stream again after the independent integrity gate.
        guard(inputs, b.forbidden, [] if verify else [stage], late=late)
        units, locks = assemble(b, files)
        labels = {}
        for s in D:
            k = f"prepare{s}/labels"
            index, y = load(b.work / k, files[k])
            require(np.array_equal(index, inp.domain_ids(b.cfg, REPO, s, smoke=b.smoke)))
            labels[s] = y
        old = (
            None
            if b.smoke
            else {r: read(REPO / k, b.cfg["score_only_pins"][k]) for r, k in history.items()}
        )
        result = score_files(b.cfg, b.plan, units, labels, old, locks, h, synthetic=b.smoke)
        require(set(result) == REPORTS)
        if verify:
            for k, data in result.items():
                require(data == get(reports / k), "rescore mismatch " + k)
            return dict(blind=h, scored=digest(receipt / "scored.json"), rescored=True)
        return {k: publish(stage / k, v) for k, v in result.items()}

    result = one("verify" if verify else "score", worker)
    if verify:
        if not reopen:
            publish(receipt / "verified.json", encode(result))
    else:
        hashes = {k: publish(reports / k, get(stage / k, v)) for k, v in result.items()}
        diag = publish(
            reports / "diagnostic_manifest.json",
            encode(dict(files=hashes, units=36, predictions=2520, blind_sha256=h)),
        )
        publish(receipt / "scored.json", encode(dict(blind=h, diagnostic=diag)))
    print(
        ("INDEPENDENT VERIFY " if verify else "SCORED ")
        + h
        + " units=36 predictions=2520"
        + (" rescored=True" if verify else ""),
        flush=True,
    )
    return monotonic() - start
