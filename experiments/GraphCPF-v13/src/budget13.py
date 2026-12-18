"""Project the registered barriers and ordered four-source queues in seconds."""

from math import ceil, isfinite
from statistics import median
from time import time_ns
from uuid import uuid4
from runtime13 import (
    ROOT,
    Path,
    os,
    read,
    require,
    encode,
    publish,
    digest,
    sha,
    git_record,
    snapshot,
    environment,
    inventory,
)
from flow13 import UNITS, D, TRACKS

PLAN = read(ROOT / "configs/plan.json")
BUDGET = PLAN["budget"]
IDS = PLAN["dataset_order"]
TRAIN = ("traininner", "validation teachers", "trainfinal")
PHASES = {
    "training": TRAIN,
    "policy": ("controlinner", "validate", "controlfinal"),
    "blind": ("blind", "wrong", "unit"),
}


def seconds(x):
    require(type(x) in (float, int) and isfinite(x) and x > 0, "invalid service time")
    return x


def combine(rounds):
    """Keep barrier/wave identities until AFTER the slow-round comparison."""
    require(rounds and all(row.keys() == rounds[0].keys() for row in rounds), "stage coverage")
    return {
        k: [median(row[k][0] for row in rounds), max(row[k][1] for row in rounds)]
        for k in rounds[0]
    }


def total(parts):
    return [sum(row[i] for row in parts.values()) for i in range(2)]


def queue(name, sources, n):
    """Per-source order matches launch(). No fractional final wave in the upper bound."""
    count = len(sources[0])
    require(n > 0 and count and len(sources) == 4 and all(len(q) == count for q in sources))
    parts = {}
    for start in range(0, count, n):
        wave = [q[start : start + n] for q in sources]
        regular = max(sum(x[0] for x in jobs) / n for jobs in wave)
        upper = max(x[1] for jobs in wave for x in jobs)
        parts[f"{name}/{start//n}"] = [seconds(regular), seconds(upper)]
    return parts


def ordered(stage, phase, r):
    sources = [[row for row in stage["rows"] if row["source"] == s] for s in D]
    for s, rows in enumerate(sources):
        if phase in PHASES["blind"]:
            keys = [f"{phase}{r}{a}{t}{i}" for a, t, i in UNITS if a == s]
        elif phase == "validation teachers":
            keys = [f"traininner{r}{s}8{i}" for i in range(3)]
        else:
            keys = [f"{phase}{r}{s}{i}" for i in range(8 if phase in TRAIN else 3)]
        require([row["key"] for row in rows] == keys, "queue order " + phase)
    return sources


def dispatch(stage, sources, width):
    # A lower bound on time spent inside Role.run leaves a conservative allowance
    # for fork, IPC, GPU checks, collection, and scheduling outside those timers.
    work = max(
        max(max(row["wall"] for row in q), sum(row["wall"] for row in q) / width) for q in sources
    )
    return max(0, seconds(stage["seconds"]) - work)


def train_cost(wave, ref, s, n, scale, upper):
    stat = max if upper else median
    samples = wave["rows"][s::4]
    require(len(samples) == n)

    def cost(row):
        x = row["stats"]
        return (
            seconds(x["init"])
            + seconds(x["gnn"]) * 200 / row["epochs"]
            + seconds(x["readout"])
            + seconds(x["head"])
        )

    def short(lane, k):
        rows = [v for v in lane["rows"] if v["scale"] == k and v["epochs"] < 200]
        require(
            len(rows) == 3
            and all(
                v["updates"] == v["epochs"] * ceil(v["n"] / 64) >= 50 and v["tail"] == v["n"] % 64
                for v in rows
            )
        )
        return list(map(cost, rows))

    calibration = ref["rows"][s]
    (complete,) = [v for v in calibration["rows"] if v["epochs"] == 200 and v["scale"] == 2]
    factor = cost(complete) / median(short(calibration, 2))
    service = stat(stat(short(lane, scale)) for lane in samples)
    return service * max(factor, 1 if upper else 0)


def control_cost(row, calibration, count, upper):
    stat = max if upper else median

    def short(rec):
        times = [seconds(v["seconds"]) for v in rec["windows"] if v["steps"] == 50]
        require(len(times) == 3 and len(rec["candidates"]) == count)
        return times

    (full,) = [seconds(v["seconds"]) for v in calibration["windows"] if v["steps"] == 100]
    ratio = full / median(short(calibration))
    # The real two-step job includes all candidate setups, caches and publications.
    return seconds(row["wall"]) + count * 0.98 * stat(short(row)) * max(ratio, 2 if upper else 0)


def projection(data, training, r, kind, n):
    parts = {}
    for phase in PHASES[kind]:
        records = data["stages"][phase + r]
        stage = records[str(n)]
        if not stage["safe"]:
            return None
        sources = ordered(stage, phase, r)
        extra = dispatch(stage, sources, n)
        if kind == "training":
            wave = training[n]
            if not wave["safe"]:
                return None
            scale = TRAIN.index(phase)
            models = (12, 4, 12)[scale]
            require(len(wave["rows"]) == 4 * n)
        if phase.startswith("control"):
            ref = ordered(records["1"], phase, r)
        services = []
        for s, rows in enumerate(sources):
            if kind == "training":
                # The pilot includes short compute. Remove the timed kernels only,
                # retaining preparation, startup, synchronization and state I/O.
                overhead = []
                for row in rows:
                    kernels = [v for k, v in row.items() if len(k) == 3 and k[1] == "-"]
                    require(len(kernels) == models)
                    overhead.append(seconds(row["wall"] - sum(sum(v.values()) for v in kernels)))
                startup = [v["startup"] for v in wave["rows"][s::4]]
                pair = [
                    models * train_cost(wave, training[1], s, n, scale, upper)
                    + max(stat(overhead), stat(startup))
                    for upper, stat in [(False, median), (True, max)]
                ]
                services.append([pair] * len(rows))
            elif phase.startswith("control"):
                count = 22 if phase == "controlinner" else 33
                services.append(
                    [
                        [control_cost(row, cal, count, u) for u in (False, True)]
                        for row, cal in zip(rows, ref[s], strict=True)
                    ]
                )
            else:
                services.append([[seconds(row["wall"])] * 2 for row in rows])
        # Regular service uses the seed median for each source and target.
        # Keep every measured seed in its actual position for conservative waves.
        if kind != "training":
            for source in services:
                for j in range(0, len(source), 3):
                    group = source[j : j + 3]
                    typical = median(x[0] for x in group)
                    for x in group:
                        x[0] = typical
                        x[1] = max(typical, x[1])
        parts.update(queue(phase, services, n))
        parts[phase + "/dispatch"] = [extra, extra]
    return parts


def estimate(rounds):
    tracks = {}
    fixed = []
    for data, front, _ in rounds:
        values = dict(data["fixed"])
        require(
            data["score"]["hashes"] == data["verify"]["hashes"]
            and len(data["score"]["hashes"]) == 4
        )
        require(
            set(values)
            == {
                "init",
                "registration",
                "automatic",
                "initial",
                "launcher",
                "prepared",
                "sourceCoordinator",
                "ready",
                "blindCoordinator",
                "freeze",
                "score",
                "verify",
                "close",
                "terminal",
                "finish",
                "entry",
                *("snapshot" + d for d in IDS),
            },
            "fixed coverage",
        )
        for r in TRACKS:
            (history,) = [p for p in front["phases"] if p["name"] == "history" + r]
            require(history["jobs"] == 12)
            values["history" + r] = history["seconds"]
        for phase in [
            "prepare-source",
            *(
                k + r
                for r in TRACKS
                for k in ("graphs", "topology", "splitinner", "splitfinal", "select")
            ),
        ]:
            stage = data["stages"][phase]["1"]
            require(stage["safe"])
            values[phase] = stage["seconds"]
        fixed.append({k: [seconds(v)] * 2 for k, v in values.items()})
    merged = combine(fixed)
    regular, upper = total(merged)
    for r in TRACKS:
        tracks[r] = {}
        for kind in PHASES:
            table = {}
            details = {}
            for n in BUDGET[kind + "_jobs"]:
                measurements = [
                    projection(data, training[r], r, kind, n) for data, _, training in rounds
                ]
                if None not in measurements:
                    details[n] = combine(measurements)
                    table[n] = total(details[n])
            require(table, "no safe width " + kind + r)
            best = min(row[0] for row in table.values())
            chosen = min(
                n for n, row in table.items() if row[0] * BUDGET["min_fraction_best"] <= best
            )
            a, b = table[chosen]
            regular += a
            upper += b
            tracks[r][kind] = dict(
                slots=chosen, regular=a, upper=b, queue=table, stages=details[chosen]
            )
    return dict(tracks=tracks, fixed=merged, regular=regular, upper=upper)


def identity():
    env = environment()
    import sys
    import subprocess
    from contextlib import redirect_stdout

    with redirect_stdout(sys.stderr):
        gpu = inventory()
    locks = {}
    for d in IDS:
        cfg = read(ROOT / f"datasets/{d}/plan.json")
        require(
            cfg["status"] == "ready" and not cfg.get("synthetic_fixture"), "ready lock required"
        )
        git = git_record(cfg)
        locks[d] = dict(
            snapshot=sha(encode(snapshot(d))),
            **{k: git[k] for k in ("head", "branch", "diff", "protected")},
        )
    return dict(
        locks=locks,
        gpus=[row[:4] + [row[5]] for row in gpu],
        host=os.uname().nodename,
        drivers=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines(),
        cpu=next(
            line
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        affinity=sorted(os.sched_getaffinity(0)),
        runtime={k: env[k] for k in ("versions", "abi", "kernel", "cpus")},
    )


def originals():
    yield "devices.log"
    for d in IDS:
        yield f"pre1{d}/pre.json"
        yield f"trial{d}/timings.json"
        yield f"trial{d}/entry.json"
        for r in TRACKS:
            for n in BUDGET["training_jobs"]:
                yield f"train1{d}/training{r}-{n}.json"
        for phase in ("preflight", "train", "trial"):
            yield f"{phase}-{d}.log"


def start(root):
    publish(
        root / "start.json",
        encode(dict(root=str(root), run=uuid4().hex, begin=time_ns(), identity=identity())),
    )


def seal(root):
    row = read(root / "start.json")
    require(row["root"] == str(root) and row["identity"] == identity(), "measurement lock changed")
    files = {k: digest(root / k) for k in originals()}
    publish(root / "measurement.json", encode(dict(start=row, end=time_ns(), files=files)))


def verified(roots, expected):
    require(len(roots) in (1, 2))
    runs = set()
    hashes = set()
    periods = []
    result = []
    for root in roots:
        path = root / "measurement.json"
        h = digest(path)
        manifest = read(path, h)
        row = manifest["start"]
        require(
            row == read(root / "start.json")
            and row["identity"] == expected
            and row["root"] == str(root),
            "measurement lock",
        )
        require(row["run"] not in runs and 0 < row["begin"] < manifest["end"], "duplicate run")
        require(
            all(manifest["end"] <= a or row["begin"] >= b for a, b in periods), "overlapping runs"
        )
        periods.append((row["begin"], manifest["end"]))
        runs.add(row["run"])
        files = manifest["files"]
        require(set(files) == set(originals()), "measurement coverage")
        for k, v in files.items():
            require(digest(root / k) == v, "changed measurement " + k)
            if k.endswith(("/timings.json", "/pre.json")) or "/training" in k:
                require(v not in hashes, "duplicate raw timing")
                hashes.add(v)
        result.append((root, h, files))
    return result


def report(roots):
    current = identity()
    measurements = verified(roots, current)
    data = {}
    for d in IDS:
        rounds = []
        for root, _, files in measurements:

            def raw(k):
                return read(root / k, files[k])

            front = raw(f"pre1{d}/pre.json")
            trial = raw(f"trial{d}/timings.json")
            trial["fixed"]["entry"] = raw(f"trial{d}/entry.json")["seconds"]
            require(
                front["dataset"] == d
                and front["snapshot"] == trial["snapshot"] == current["locks"][d]["snapshot"]
            )
            training = {
                r: {n: raw(f"train1{d}/training{r}-{n}.json") for n in BUDGET["training_jobs"]}
                for r in TRACKS
            }
            rounds.append((trial, front, training))
        data[d] = estimate(rounds)
    return summarize(data, current, [h for _, h, _ in measurements])


def summarize(data, current, measurements):
    require(set(data) == set(IDS) and len(measurements) in (1, 2))
    upper = sum(v["upper"] for v in data.values()) * BUDGET["upper_factor"]
    regular = sum(v["regular"] for v in data.values())
    return dict(
        rounds=len(measurements),
        measurements=measurements,
        identity=current,
        datasets=data,
        regular=regular,
        conservative=upper,
        pass_window=len(measurements) == BUDGET["timing_rounds"] and 0 < regular <= upper <= BUDGET["wall_seconds"],
    )


if __name__ == "__main__":
    import sys

    print(encode(report(list(map(Path, sys.argv[1:])))).decode())
