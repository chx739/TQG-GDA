"""Simultaneous whole-card timing on real graph sizes with synthetic supervision."""

from preflight11 import *
from multiprocessing import Barrier
from statistics import median
from fractions import Fraction

LEVELS = (1, 2, 3, 4, 6, 8)


def safe(peak, total):
    require(0 < peak <= total)
    return peak * 5 <= 4 * total


def select(rates, eligible):
    good = {n: Fraction(str(rate)) for n, rate in rates.items() if n in eligible and rate > 0}
    require(good, "no safe eligible level")
    return min(n for n, r in good.items() if max(good.values()) * 100 < 105 * r)


def mix(n):
    if not n:
        return {"Init": 50}
    keys = [k for k in C["keys"] if "Wrong" not in k and stage(k) == n]
    return {k: (49 // len(keys) + 1) for k in keys}


def runner(root, evidence, s, rep, n, output, barrier, created):
    import model11

    paths = [root / str(s)]
    if n:
        paths.append(root / f"spec-{s}" / f"src-{s}")
    if n == 2:
        paths.append(root / f"spec-{(s+1)%4}" / f"donor-{(s+1)%4}")
    access = guard(paths, [inp.label_path(C, RAWROOT), ROOT / "README.md"], [output], True)
    graphs = load(paths[0], evidence["domains"][s]["digest"])
    if rep:
        graphs = graphs[rep:] + graphs[:rep]
    src = load(paths[1], evidence["spectra"][paths[1].name]) if n else None
    if n and rep:
        src = src[rep:] + src[:rep]
    donor = load(paths[2], evidence["spectra"][paths[2].name]) if n == 2 else None
    keys = mix(n)
    runs = {k: model11.benchmark(C, A, graphs, s, rep % 3, k, src, donor, "cuda") for k in keys}
    startup = monotonic() - created
    rounds = []
    for case in ("largest", "tail", "regular", "regular", "regular", "regular"):
        torch.cuda.synchronize()
        barrier.wait(timeout=300)
        start = monotonic()
        spans = {}
        for k, run in runs.items():
            count = keys[k] if case == "regular" else 1
            before = monotonic()
            require(run(steps=count, case=case) == count)
            torch.cuda.synchronize()
            spans[k] = monotonic() - before
        end = monotonic()
        rounds.append(
            dict(
                case=case,
                start=start,
                end=end,
                spans=spans,
                steps=sum(keys.values()) if case == "regular" else len(keys),
            )
        )
        barrier.wait(timeout=300)
    return dict(
        source=s,
        replica=rep,
        rounds=rounds,
        access=access,
        startup=startup,
        reserved=torch.cuda.max_memory_reserved(),
        allocated=torch.cuda.max_memory_allocated(),
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


class Monitor:
    def __init__(self, devices):
        self.devices = devices
        self.samples = []
        self.known = set()
        self.errors = []

    def __call__(self, pids):
        self.known.update(pids)
        try:

            def query(q):
                text = subprocess.check_output(
                    ["nvidia-smi", "--query-" + q, "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=10,
                )
                return [line.split(", ") for line in text.splitlines()]

            usage = {
                uuid: (int(used), int(total))
                for uuid, used, total in query("gpu=uuid,memory.used,memory.total")
            }
            for uuid, pid in query("compute-apps=gpu_uuid,pid"):
                if uuid in self.devices:
                    require(int(pid) in self.known, "external GPU process")
            self.samples.append((monotonic(), [usage[d] for d in self.devices]))
        except Exception as error:
            self.errors.append(str(error))


def measure(root, evidence, n, count):
    devices = inventory()
    results = []
    for offset in range(0, 4, len(devices)):
        barrier = Barrier(len(devices) * count)
        jobs = []
        for j, card in enumerate(devices):
            s = j + offset
            for r in range(count):
                out = root / f"bench-{n}-{count}-{s}-{r}"
                out.mkdir()
                jobs.append(
                    (out.name, card, partial(runner, root, evidence, s, r, n, out, barrier, monotonic()))
                )
        monitor = Monitor(devices)
        rows = launch(jobs, monitor=monitor)
        require(not monitor.errors and len(monitor.samples) > 1, str(monitor.errors))
        intervals = np.diff([t for t, _ in monitor.samples])
        for j, card in enumerate(devices):
            local = rows[j * count : (j + 1) * count]
            rates = []
            for ix in range(3, 6):
                spans = [r["rounds"][ix] for r in local]
                wall = max(a["end"] for a in spans) - min(a["start"] for a in spans)
                rates.append(sum(a["steps"] for a in spans) / wall)
            peak, total = max(usage[j] for _, usage in monitor.samples)
            results.append(
                dict(
                    source=offset + j,
                    card=card,
                    processes=local,
                    rates=rates,
                    median=median(rates),
                    peak_mib=peak,
                    total_mib=total,
                    safe=safe(peak, total),
                    samples=len(intervals) + 1,
                    median_gap=float(np.median(intervals)),
                    max_gap=float(max(intervals)),
                )
            )
    return dict(
        cards=results, rate=min(r["median"] for r in results), safe=all(r["safe"] for r in results)
    )


def estimate(matrix, selected):
    total = 0
    stages = {}
    for n, st in enumerate(STAGES):
        count = selected[st]
        jobs = A["resources"]["benchmark"]["jobs_per_source"][C["batch"]][n]
        full, tail = divmod(jobs, count)
        seconds = []
        per_epoch = []
        for s in D:
            steps = (C["domain_counts"][s] + 63) // 64

            def rate(c):
                return matrix[st][str(c)]["cards"][s]["median"]

            duration = full * count / rate(count)
            if tail:
                level = max(c for c in LEVELS if c <= tail)
                duration += tail / rate(level)
            seconds.append(duration * steps * (200 if n == 0 else 100))
            rows = matrix[st][str(count)]["cards"][s]["processes"]
            per_epoch.append(
                {
                    h: steps
                    * median(
                        [
                            v / mix(n)[k]
                            for row in rows
                            for a in row["rounds"][3:]
                            for k, v in a["spans"].items()
                            if track(k) == h
                        ]
                    )
                    for h in set(map(track, mix(n)))
                }
            )
        width = len(cards())
        wall = sum(max(seconds[j : j + width]) for j in range(0, 4, width))
        stages[st] = dict(by_source=seconds, epoch_seconds=per_epoch, wall=wall)
        total += wall
    return dict(training_seconds=total, stages=stages)


def benchmark(root):
    evidence = preflight(root)

    def spectra(s):
        import model11

        path = root / str(s)
        output = root / f"spec-{s}"
        output.mkdir()
        guard([path], [inp.label_path(C, RAWROOT), ROOT / "README.md"], [output])
        graphs = load(path, evidence["domains"][s]["digest"])
        return {
            f"{key}-{s}": publish(
                output / f"{key}-{s}", blob(model11.spectra(graphs, source=key == "src"))
            )
            for key in ("src", "donor")
        }

    start = monotonic()
    evidence["spectra"] = {
        k: h
        for item in launch([(str(s), None, partial(spectra, s)) for s in D])
        for k, h in item.items()
    }
    evidence["spectrum_cache_seconds"] = monotonic() - start
    selected = {}
    matrix = {}
    for n, st in enumerate(STAGES):
        matrix[st] = {}
        eligible = C["resources"]["eligible_jobs_per_card"][st]
        rates = {}
        unsafe = False
        for count in LEVELS:
            if unsafe:
                matrix[st][str(count)] = {"excluded": "earlier memory limit"}
                continue
            row = measure(root, evidence, n, count)
            print("candidate", st, count, row["rate"], row["safe"], flush=True)
            if not row["safe"]:
                row["excluded"] = "less than 20% free"
                unsafe = True
            elif count not in eligible:
                row["excluded"] = "insufficient distinct tasks"
            else:
                rates[count] = row["rate"]
            matrix[st][str(count)] = row
            publish(root / f"{st}-{count}.json", encode(row))
        selected[st] = select(rates, eligible)
    result = dict(
        dataset=ID,
        assets=evidence,
        matrix=matrix,
        selected=selected,
        cards=cards(),
        estimate=estimate(matrix, selected),
    )
    require(sha(encode(snapshot())) == evidence["snapshot"])
    publish(root / "benchmark.json", encode(result))
    print("selected", selected, "estimate", result["estimate"], flush=True)
