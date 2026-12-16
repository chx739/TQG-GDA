"""Run one source per card, synchronize workers before each measurement."""

import multiprocessing
from assets10 import *

MODES = ("source", "continue", "single", "dual")


def measure(s, replica, barrier, out):
    guard([*INPUT, index(s)], FORBIDDEN, [out], True)
    import model10

    raw = raw_graphs()
    rows = [raw[j] for j in roster(s)]
    # Rotate the same roster independently for each synthetic worker.
    rows = rows[replica:] + rows[:replica]
    largest = sorted(rows, key=lambda row: len(row[1]), reverse=True)[:64]
    result = {}
    for mode in (*MODES, "large"):
        barrier.wait(timeout=180)
        result[mode] = model10.bench(
            A,
            C,
            largest if mode == "large" else rows,
            "cuda:0",
            "dual" if mode == "large" else mode,
            warmup=5,
            steps=50,
        )
        require(result[mode]["steps"] == 50 and result[mode]["seconds"] > 0)
    barrier.wait(timeout=180)
    result["reserved"] = torch.cuda.max_memory_reserved()
    free, total = torch.cuda.mem_get_info()
    result["device_used"] = total - free
    result["headroom"] = free / total
    barrier.wait(timeout=180)
    result["domain"] = s
    result["replica"] = replica
    result["largest_nodes"] = sum(len(x) for _, x, _ in largest)
    return result


def estimate(rates, n):
    steps = [(k + 63) // 64 for k in C["domain_counts"]]

    def duration(count, s, mode):
        # One wave of two and a singleton for n=2, otherwise homogeneous waves.
        return count * (
            3 / rates[n][s][mode] if n != 2 else 2 / rates[2][s][mode] + 1 / rates[1][s][mode]
        )

    source = []
    blind = []
    for s in D:
        # Per seed: S x3, SS, two singles and one dual. Per target: 12 singles and 13 duals.
        source.append(steps[s] * sum(duration(k, s, m) for k, m in zip([600, 100, 400, 200], MODES)))
        blind.append(
            [
                steps[t] * duration(400, t, "continue")
                + steps[s] * (duration(2400, s, "single") + duration(2600, s, "dual"))
                for t in [(s + i) % 4 for i in (1, 2, 3)]
            ]
        )
    width = len(cards())
    groups = [D[j : j + width] for j in range(0, 4, width)]
    a = sum(max(source[s] for s in g) for g in groups)
    b = sum(max(blind[s][j] for s in g) for g in groups for j in I)
    return dict(source=a, blind=b, total=a + b, source_by_domain=source, blind_by_domain=blind)


def benchmark():
    work = Path(tempfile.mkdtemp(prefix="v10bench.", dir="/tmp"))
    print("benchmark", ID, work, flush=True)
    rates = {}
    costs = {}
    for n in (1, 2, 3):
        rows = []
        for j in range(0, 4, len(cards())):
            uuids = inventory()
            group = D[j : j + len(uuids)]
            gate = multiprocessing.get_context("fork").Barrier(n * len(group))
            jobs = []
            for s in group:
                for i in range(n):
                    out = create(work / f"{n}-{s}-{i}")
                    jobs.append(
                        (
                            out.name,
                            uuids[s % len(uuids)],
                            lambda s=s, i=i, out=out: measure(s, i, gate, out),
                        )
                    )
            rows.extend(launch(jobs))
        print("measurements", n, encode(rows).decode(), flush=True)
        if min(v["headroom"] for v in rows) < 0.20:
            print("excluded for memory", n, flush=True)
            break
        rates[n] = [
            {m: 50 * n / max(v[m]["seconds"] for v in rows if v["domain"] == s) for m in MODES}
            for s in D
        ]
        costs[n] = estimate(rates, n)
        print(
            "steps_per_second",
            n,
            encode(rates[n]).decode(),
            "training_seconds",
            encode(costs[n]).decode(),
            flush=True,
        )
    require(costs, "no eligible concurrency")
    print("candidate", ID, min(costs, key=lambda n: costs[n]["total"]), flush=True)
