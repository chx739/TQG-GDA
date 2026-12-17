"""Static dependency graph. No training role receives a directory of inputs."""

from functools import partial
from assets12 import *
import adapters12 as api


def source_keys(s, i, m):
    return [f"model-{s}-{i}-{k}" for k in api.models(m)]


def stages(counts):
    # Each tuple is an independent Landlock process. Ordering fixes donor identity.
    for stage in (
        "cache",
        "adjust",
        "train",
        "predict",
        "evaluate",
        "wrong1",
        "wrong2",
        "deploy",
        "unit",
    ):
        jobs = []
        for i, s, t in KEYS:
            u = f"{s}-{i}-{t}"
            graph = f"graph-{t}"
            cache = f"cache-{u}/"
            donor = sorted(set(D) - {s, t})
            reads = {
                "cache": [graph, f"bank-{s}", *source_keys(s, i, counts[s])],
                "adjust": [graph, cache + "main"],
                "train": [graph, cache + "train"],
                "predict": [f"train-{u}", cache + "held_source"],
                "evaluate": [f"predict-{u}", cache + "held_target"],
                "deploy": [graph, cache + "base", f"adjust-{u}/donor", f"model-{s}-{i}-strong"],
                "unit": [
                    f"adjust-{u}/row",
                    f"evaluate-{u}",
                    f"wrong1-{u}",
                    f"wrong2-{u}",
                    f"deploy-{u}",
                ],
            }
            for j, d in enumerate(donor, 1):
                reads[f"wrong{j}"] = [graph, cache + "base", f"adjust-{s}-{i}-{d}/donor"]
            jobs.append((f"{stage}-{u}", s, reads[stage], (i, s, t)))
        yield stage, jobs


def expected(counts, source_only=False):
    files = set()
    for s in D:
        files.update([f"graph-{s}", f"bank-{s}"])
        for i in I:
            files.update(source_keys(s, i, counts[s]))
    if not source_only:
        for stage, jobs in stages(counts):
            for name, *_ in jobs:
                if stage == "cache":
                    files.update(
                        name + "/" + k for k in ("main", "base", "train", "held_source", "held_target")
                    )
                elif stage == "adjust":
                    files.update([name + "/row", name + "/donor"])
                else:
                    files.add(name)
    return files


def process(stage, args, x, device, smoke, clock):
    import transfer12 as tr

    steps = 2 if smoke else 100
    i, s, t = args
    if stage == "cache":
        g, b, *models = x
        states = dict(zip(api.models(len(b["families"])), models, strict=True))
        return api.predict(g, b, states, clock)
    if stage == "adjust":
        row, donor = api.adapt(x[0], s, i, x[1], device, steps, clock)
        return dict(row=row, donor=donor)
    if stage == "train":
        return tr.holdout_train(C, x[0], s, i, x[1], device, steps=steps)
    if stage == "predict":
        return tr.holdout_predict(x[0], *x[1])
    if stage == "evaluate":
        return tr.holdout_evaluate(x[0], *x[1])
    if stage.startswith("wrong"):
        return api.wrong(*x, device)
    if stage == "deploy":
        return api.deploy(x[0], x[3], x[1], x[2], device, clock)
    require(stage == "unit")
    return api.merge(i, s, t, x[0], x[1], x[2:4], x[4], smoke)


def stamp(path):
    private(path.parent)
    st = regular(path).stat()
    require(st.st_mode & 0o777 == 0o600 and st.st_uid == os.getuid(), "shard mode")
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def shard_check(path, rec, s, roster):
    require(
        rec["source"] == s and rec["ids"] == sha(encode(roster)) and rec["stamp"] == stamp(path),
        "shard identity",
    )


def labels(path, rec, s, roster):
    shard_check(path, rec, s, roster)
    y = np.frombuffer(get(path, rec["sha256"]), dtype=np.uint8).astype(np.int64)
    require(len(y) == len(roster) and np.isin(y, [0, 1]).all(), "class record")
    return y


def unpack(work, k, h):
    dataset, key, data = load(work / k / "data", h)
    require((dataset, key) == (ID, k), "wrong role")
    return data


def worker(work, name, reads, denied, card, args, smoke, shard=None):
    stage = name.split("-")[0]
    out = work / name
    inputs = [work / k / "data" for k in reads]
    if shard:
        path, rec, s = shard
        inputs.extend([path, *INDEX])
    access = guard(inputs, denied, [out], bool(card))
    start = monotonic()
    clock = {}
    device = "cuda" if card else "cpu"
    x = [unpack(work, k, h) for k, h in reads.items()]
    loaded = monotonic()
    meta = {}
    if shard:
        roster = ids(s, smoke)
        require([g["id"] for g in x[0]] == roster, "source order")
        y = labels(path, rec, s, roster)
        require(stage == "bank")
        result = api.bank(x[0], y, s, clock)
        meta["count"] = len(result["families"])
    else:
        result = process(stage, args, x, device, smoke, clock)
    finished = monotonic()
    files = {}
    parts = result if stage in ("cache", "adjust") else {"": result}
    size = 0
    for suffix, data in parts.items():
        k = name + ("/" + suffix if suffix else "")
        if suffix:
            (work / k).mkdir(mode=0o700)
        raw = blob((ID, k, data))
        files[k] = publish(work / k / "data", raw)
        size += len(raw)
    clock.update(
        load_seconds=loaded - start,
        compute_seconds=finished - loaded,
        store_seconds=monotonic() - finished,
        bytes=size,
        card=card,
    )
    if card:
        clock["peak_reserved"] = torch.cuda.max_memory_reserved()
    return dict(files=files, access=access, clock=clock, meta=meta)


def check_source(work, s, reads, shard, denied, smoke):
    import source12

    guard([work / k / "data" for k in reads] + [shard[0], *INDEX], denied)
    roster = ids(s, smoke)
    labels(*shard, s, roster)
    g = unpack(work, f"graph-{s}", reads[f"graph-{s}"])
    require([x["id"] for x in g] == roster)
    b = unpack(work, f"bank-{s}", reads[f"bank-{s}"])
    m = len(b["families"])
    require("b_star" not in b)
    for i in I:
        common = set()
        for k in source_keys(s, i, m):
            st = unpack(work, k, reads[k])
            seed = 1001 + 100 * i + int(k.split("ensemble")[1]) if "ensemble" in k else i
            require(st["s"] == s and st["seed"] == seed, "model identity")
            if not b["single_class"]:
                p = source12.predict(C, st, g)[0]
                require(sha(p.tobytes()) == st["diag"]["source_prediction_sha256"], "source replay")
            if not b["single_class"] and "ensemble" not in k:
                common.add(tuple(st["diag"][j] for j in ("initial_sha256", "order_sha256")))
        require(len(common) <= 1, "unpaired training")
    return m


def payload(work, files, smoke):
    rows = []
    for t in D:
        roster = ids(t, smoke)
        k = f"graph-{t}"
        graphs = unpack(work, k, files[k])
        require([x["id"] for x in graphs] == roster)
        e = edges(graphs)
        for s in D:
            if s == t:
                continue
            for i in I:
                k = f"unit-{s}-{i}-{t}"
                r = unpack(work, k, files[k])
                api.validate(r, i, s, t, roster, e)
                rows.append(r)
    require(len(rows) == 36 and sum(len(r["scores"]) for r in rows) == 612)
    return rows


def model_group(work, names, reads, denied, card, shard, smoke):
    path, rec, s = shard
    access = guard(
        [work / k / "data" for k in reads] + [path, *INDEX],
        denied,
        [work / k for k, _ in names],
        bool(card),
    )
    g, b = [unpack(work, k, h) for k, h in reads.items()]
    roster = ids(s, smoke)
    require([v["id"] for v in g] == roster)
    y = labels(path, rec, s, roster)
    clocks = {}
    files = {}
    for name, (i, k) in names:
        clock = clocks[name] = {}
        start = monotonic()
        state = api.fit(g, y, b, s, i, k, "cuda" if card else "cpu", 2 if smoke else 200, clock)
        finish = monotonic()
        raw = blob((ID, name, state))
        files[name] = publish(work / name / "data", raw)
        clock.update(
            compute_seconds=finish - start, store_seconds=monotonic() - finish, bytes=len(raw), card=card
        )
        if card:
            clock["peak_reserved"] = torch.cuda.max_memory_reserved()
    return dict(files=files, access=access, clock=clocks)
