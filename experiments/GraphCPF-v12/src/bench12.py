"""Whole-card throughput. Inputs are audited TU graphs and synthetic supervision."""

from functools import partial
from multiprocessing import Barrier
from statistics import median
from assets12 import *

LEVELS = (1, 2, 3, 4, 6, 8)


def safe(peak, total):
    require(0 < peak <= total)
    return 5 * peak <= 4 * total


def select(rates):
    require(rates and min(rates.values()) > 0)
    return min(k for k, v in rates.items() if v >= 0.95 * max(rates.values()))


def fingerprint(state):
    if torch.is_tensor(state):
        state = state.detach().cpu().numpy()
    if isinstance(state, np.ndarray):
        return sha(encode([state.shape, str(state.dtype)]) + state.tobytes())
    if isinstance(state, dict):
        return sha(encode({str(k): fingerprint(v) for k, v in state.items()}))
    if isinstance(state, (list, tuple)):
        return sha(encode(list(map(fingerprint, state))))
    return sha(encode(state.item() if isinstance(state, np.generic) else state))


def runner(root, evidence, s, rep, n, output, barrier, created):
    import source12, transfer12

    path = root / str(s)
    access = guard([path], DENY, [output], True)
    graphs = load(path, evidence["domains"][s]["digest"])
    y = (np.arange(len(graphs)) + s) % 2
    timings = {}
    if n:
        rng = np.random.default_rng(112 + s)
        E = rng.uniform(-1, 1, (len(graphs), 36))
        W = rng.normal(size=(36, 36)) * 0.05
        f = np.arange(36) // 3
        W[f[:, None] == f] = 0.0
        v = np.tanh(np.log1p(edges(graphs)) - 3.0)
        run = transfer12.benchmark(C, graphs, s, 0, E, W, v, source12.continuous(graphs), "cuda")
        relation = fingerprint((W, E, v))
    else:
        run = source12.benchmark(C, graphs, y, s, 0, "cuda")
        relation = fingerprint(y)
    torch.cuda.synchronize()
    startup = monotonic() - created
    for _ in range(10):
        run.step()
    rounds = []
    for _ in range(3):
        torch.cuda.synchronize()
        barrier.wait(timeout=300)
        start = monotonic()
        for _ in range(50):
            run.step()
        torch.cuda.synchronize()
        rounds.append(dict(steps=50, start=start, end=monotonic()))
        barrier.wait(timeout=300)
    before = monotonic()
    if n:
        state = run.finish()
        from ridge12 import Ridge

        ridge = Ridge(torch.from_numpy(state["Z"]))
        prediction = ridge.predict(torch.from_numpy(E @ W), torch.from_numpy(state["ab"])).numpy()
    else:
        state = run.finish(timings)
        start = monotonic()
        prediction = source12.predict(C, state, graphs)[0]
        timings["inference"] = monotonic() - start
        require(sha(prediction.tobytes()) == state["diag"]["source_prediction_sha256"])
    timings["finish"] = monotonic() - before
    start = monotonic()
    raw = blob(state)
    publish(output / "state", raw)
    timings["storage"] = monotonic() - start
    return dict(
        source=s,
        replica=rep,
        rounds=rounds,
        access=access,
        startup=startup,
        timings=timings,
        state=fingerprint(state),
        prediction=fingerprint(prediction),
        relation=relation,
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
        self.external = set()
        self.job_peak = dict.fromkeys(devices, 0)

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

            rows = query("gpu=index,pci.bus_id,uuid,name,memory.used,memory.total,utilization.gpu")
            require(gpu_gate(rows, set(), False) == self.devices, "GPU map")
            usage = {r[2]: (int(r[4]), int(r[5])) for r in rows}
            for uuid, pid, used in process_rows(query("compute-apps=gpu_uuid,pid,used_gpu_memory")):
                if uuid not in self.devices:
                    continue
                if int(pid) in self.known:
                    self.job_peak[uuid] = max(self.job_peak[uuid], int(used))
                else:
                    require(shared_gpus(), "external GPU process")
                    self.external.add((uuid, int(pid)))
            self.samples.append((monotonic(), [usage[d] for d in self.devices]))
        except Exception as error:
            self.errors.append(str(error))


def worker_mib(row):
    # Only charge this job on top of the live board sample, including context headroom.
    reserved = max(p["reserved"] for c in row["cards"] for p in c["processes"])
    own = max(c["job_worker_peak_mib"] for c in row["cards"])
    return max(WORKER_MIB, own + 256, (reserved + 2**20 - 1) // 2**20 + 768)


def measure(root, evidence, n, count, expected_mib):
    devices = [P["devices"][j][2] for j in cards()]
    results = []
    for offset in range(0, 4, len(devices)):
        require(inventory(expected_mib=expected_mib) == devices)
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
        print("external UUID/PID during windows", sorted(monitor.external), flush=True)
        intervals = np.diff([t for t, _ in monitor.samples])
        for j, card in enumerate(devices):
            local = rows[j * count : (j + 1) * count]
            rates = []
            for ix in range(3):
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
                    expected_mib=expected_mib,
                    job_worker_peak_mib=monitor.job_peak[card],
                    external_pids=sorted(pid for uuid, pid in monitor.external if uuid == card),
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


def compare(serial, candidate):
    for left, right in zip(serial["cards"], candidate["cards"], strict=True):
        require(left["card"] == right["card"])
        for row in right["processes"]:
            for k in ("state", "prediction", "relation"):
                require(row[k] == left["processes"][0][k], "parallel mismatch " + k)


def estimate(matrix, selected, conservative):
    width = len(cards())
    stages = {}
    for stage in ("source", "target"):
        count = selected[stage]
        times = [0.0] * width
        for s in D:
            tasks = 219 if stage == "source" else 36
            steps = ((C["domain_counts"][s] + 63) // 64) * 200 if stage == "source" else 100

            def duration(k, num):
                rows = matrix[stage][str(k)]["cards"]
                rates = [(min if conservative else median)(r["rates"]) for r in rows]
                rate = rates[s] if stage == "source" else min(r for j, r in enumerate(rates) if s != j)
                return steps * num / rate

            waves, tail = divmod(tasks, count)
            wall = duration(count, waves * count)
            if tail:
                wall += duration(1, tail)
            rows = matrix[stage][str(count)]["cards"][s]["processes"]
            overhead = (max if conservative else median)(
                r["startup"]
                + r["timings"]["finish"]
                + r["timings"]["storage"]
                + 4 * r["timings"].get("inference", 0.0)
                for r in rows
            )
            times[s % width] += wall + overhead * ((tasks + count - 1) // count)
        stages[stage] = dict(cards=times, seconds=max(times))
    return dict(stages=stages, seconds=sum(a["seconds"] for a in stages.values()))


def benchmark(root):
    evidence = preflight(root)
    matrix = {}
    selected = {}
    for n, stage in enumerate(("source", "target")):
        rows = matrix[stage] = {}
        rates = {}
        peak = WORKER_MIB
        for count in LEVELS:
            try:
                row = rows[str(count)] = measure(root, evidence, n, count, peak * count)
            except MemoryBudget as exc:
                print("excluded", stage, count, str(exc), flush=True)
                rows[str(count)] = dict(excluded=str(exc))
                if count == 1:
                    raise
                continue
            publish(root / f"{stage}-{count}.json", encode(row))
            compare(rows["1"], row)
            peak = max(peak, worker_mib(row))
            print(
                "candidate",
                stage,
                count,
                row["rate"],
                "peak per worker MiB",
                peak,
                "bitwise=True",
                flush=True,
            )
            if row["safe"]:
                rates[count] = row["rate"]
        selected[stage] = select(rates)
    result = dict(
        dataset=ID,
        assets=evidence,
        shared=shared_gpus(),
        cards=cards(),
        matrix=matrix,
        selected=selected,
        median=estimate(matrix, selected, False),
        conservative=estimate(matrix, selected, True),
    )
    require(sha(encode(snapshot())) == evidence["snapshot"], "snapshot drift")
    publish(root / "benchmark.json", encode(result))
    print(
        "selected",
        selected,
        "median",
        result["median"],
        "conservative",
        result["conservative"],
        flush=True,
    )
