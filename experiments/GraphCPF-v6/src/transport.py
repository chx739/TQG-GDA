"""Deterministic FP64, type-blocked partial transportation."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import multiprocessing as mp
import os
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csc_matrix
import warnings

from worker_env import RUNNER_ENV, spawn_environment

IPC_RESPONSE_SECONDS = 120
IPC_UNIT_SECONDS = 14400
IPC_JOIN_SECONDS = 10
IPC_BATCH_PAIRS = 12


@dataclass(frozen=True)
class EdgeRows:
    """Canonical edge endpoints and categorical compatibility keys."""
    q: np.ndarray
    endpoint: tuple
    bond: tuple

    def __len__(self):
        return len(self.q)

    def block_keys(self):
        return tuple((bond, *sorted(endpoint)) for bond, endpoint in zip(self.bond, self.endpoint, strict=True))


@dataclass(frozen=True)
class Transport:
    quality: float
    mass: float
    type_capacity: float
    violation: float
    gap: float


def positive_median(distances):
    positive = np.asarray(distances, dtype=np.float64)
    if not np.isfinite(positive).all():
        raise ArithmeticError("nonfinite distance")
    positive = positive[positive > 0]
    return max(1e-8, float(np.median(positive))) if len(positive) else 1e-8


def squared_pairs(left, right):
    forward = np.square(left[:, None, :, :] - right[None, :, :, :]).sum(axis=-1).sum(axis=-1) / 2
    reverse = np.square(left[:, None, :, :] - right[None, :, ::-1, :]).sum(axis=-1).sum(axis=-1) / 2
    return forward, reverse


def edge_scale(graphs):
    valid = [entry.q for _, entry in sorted(graphs.items()) if len(entry)]
    if len(valid) < 2:
        return None
    rng = np.random.default_rng(0)
    distances = []
    for _ in range(4096):
        i, j = rng.choice(len(valid), size=2, replace=False)
        left = valid[i][rng.integers(len(valid[i]))]
        right = valid[j][rng.integers(len(valid[j]))]
        direct, reverse = squared_pairs(left[None], right[None])
        distances.append(min(direct.item(), reverse.item()))
    return positive_median(distances)


def equal_types(left, right):
    return np.array([[x == y for y in right] for x in left], dtype=bool)


def compatible_distances(left, right, i, j):
    a, b = [left.endpoint[k] for k in i], [right.endpoint[k] for k in j]
    l0, l1 = zip(*a, strict=True)
    r0, r1 = zip(*b, strict=True)
    direct, reverse = squared_pairs(left.q[i], right.q[j])
    direct[~(equal_types(l0, r0) & equal_types(l1, r1))] = np.inf
    reverse[~(equal_types(l0, r1) & equal_types(l1, r0))] = np.inf
    d = np.minimum(direct, reverse)
    d[~equal_types([left.bond[k] for k in i], [right.bond[k] for k in j])] = np.inf
    return d


def solve_block(reward, a, b):
    m, n = reward.shape
    row, col = np.nonzero(reward > 0)
    if not len(row):
        return Transport(0., 0., 0., 0., 0.)
    nr = len(row)
    # Each independent block has full unused capacity in a dummy row and column.
    ri = np.r_[row, np.arange(m), np.full(n + 1, m)]
    ci = np.r_[col, np.full(m, n), np.arange(n + 1)]
    nv = len(ri)
    # Each arc column has exactly two nonzero entries in increasing row order.
    # Construct the identical CSC matrix directly without sorting coordinates.
    indices = np.column_stack((ri, m + 1 + ci)).ravel()
    coefficients = csc_matrix((np.ones(nv * 2), indices, np.arange(0, 2 * nv + 1, 2)),
                              shape=(m + n + 2, nv))
    rhs = np.r_[np.full(m, a), n * b, np.full(n, b), m * a]
    cost = np.r_[-reward[row, col], np.zeros(nv - nr)]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads", category=OptimizeWarning)
        fit = linprog(cost, A_eq=coefficients, b_eq=rhs, method="highs-ds",
                      options={"threads": 1, "primal_feasibility_tolerance": 1e-10,
                               "dual_feasibility_tolerance": 1e-10})
    if not fit.success or not np.isfinite(fit.x).all() or not np.isfinite(fit.eqlin.marginals).all():
        raise ArithmeticError(f"HiGHS transportation failed: {fit.message}")
    marginal = fit.eqlin.marginals
    original = fit.x[:nr]
    violation = max(0., float(np.max(np.bincount(row, weights=original, minlength=m) - a)),
                    float(np.max(np.bincount(col, weights=original, minlength=n) - b)),
                    -float(np.min(fit.x)), float(np.max(np.abs(coefficients @ fit.x - rhs))))
    gap = abs(float(cost @ fit.x - rhs @ marginal))
    dual = float(np.max(coefficients.T @ marginal - cost))
    if max(violation, gap, dual) > 1e-8:
        raise ArithmeticError(f"transport certificate violation={violation} gap={gap} dual_violation={dual}")
    return Transport(float(-cost @ fit.x), float(original.sum()), 0., violation, gap)


def match(left, right, scale, *, blocked=True):
    if not len(left) or not len(right) or scale is None:
        return Transport(0., 0., 0., 0., 0.)
    a, b = 1 / len(left), 1 / len(right)
    groups = []
    for graph in (left, right):
        blocks = {}
        for j, key in enumerate(graph.block_keys()):
            blocks.setdefault(key, []).append(j)
        groups.append(blocks)
    x, y = groups
    common = sorted(x.keys() & y.keys())
    capacity = sum(min(len(x[k]) * a, len(y[k]) * b) for k in common)
    blocks = [(x[k], y[k]) for k in common] if blocked else [(list(range(len(left))), list(range(len(right))))]
    if not blocks:
        return Transport(0., 0., 0., 0., 0.)
    answers = [solve_block(1 - compatible_distances(left, right, i, j) / scale, a, b) for i, j in blocks]
    q, mass = (sum(getattr(row, field) for row in answers) for field in ("quality", "mass"))
    violation = max(row.violation for row in answers)
    gap = sum(row.gap for row in answers)
    if (-1e-10 > q or q > 1 + 1e-10 or q > mass + 1e-10 or
            mass > capacity + 1e-10 or gap > 1e-8):
        raise ArithmeticError(f"invalid transport aggregate: {q=}, {mass=}, {capacity=}, {gap=}")
    return Transport(q, mass, capacity, violation, gap)


def pair_key(left, right):
    if left == right:
        raise ValueError("transport requires different graph IDs")
    return (min(left, right), max(left, right))


def child_restrict(denied, writable_probe):
    import sys
    from graphcpf_protection import allow_reads, check_denied, runtime_paths

    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise PermissionError("LP subprocess has a visible GPU")
    if any(key in os.environ for key in RUNNER_ENV):
        raise PermissionError("LP subprocess inherited a test-runner environment")
    if "torch" in sys.modules:
        raise RuntimeError("LP subprocess loaded the training runtime during spawn")
    cuda = list(Path("/dev").glob("nvidia*"))
    runtime = [p for p in runtime_paths() if not str(p).startswith(("/dev/nvidia", "/proc/driver/nvidia"))]
    allow_reads(runtime, [])
    check_denied([*map(Path, denied), *[p for p in cuda if p.is_char_device()]])
    check_denied([Path(writable_probe)], mode=os.O_WRONLY)
    if sys.dont_write_bytecode is False:
        raise RuntimeError("LP subprocess bytecode writes enabled")


def run_task(item):
    key, left, right, scale, audit = item
    start = monotonic()
    result = match(left, right, scale)
    if audit and abs(match(right, left, scale).quality - result.quality) > 1e-10:
        raise ArithmeticError(f"asymmetric transportation: {key}")
    duration = monotonic() - start
    return key, result, duration


class BlindLP:
    """A per-source blind-phase pool with canonically ordered result assembly."""

    def __init__(self, count, *, denied, writable_probe, phase):
        if phase != "blind":
            raise ValueError("LP subprocesses are only allowed in the blind phase")
        if count < 1:
            raise ValueError("at least one LP worker is required")
        self.count = count
        self.context = mp.get_context("spawn")
        self.restrictions = (tuple(map(str, denied)), str(writable_probe))
        self.processes = []

    def __enter__(self):
        if self.count > 1:
            # Anonymous pipes keep all communication inside the blind sandbox.
            # Multiprocessing queues require named semaphores in /dev/shm.
            try:
                with spawn_environment():
                    for _ in range(self.count):
                        parent, child = self.context.Pipe()
                        process = self.context.Process(target=lp_process, args=(child, *self.restrictions))
                        try:
                            process.start()
                        except BaseException:
                            parent.close()
                            raise
                        finally:
                            child.close()
                        self.processes.append((process, parent))
                for _, channel in self.processes:
                    if receive(channel) != "ready":
                        raise RuntimeError("LP subprocess did not confirm its restricted startup")
            except BaseException:
                self.finish(abort=True)
                raise
        return self

    def __exit__(self, kind, value, trace):
        self.finish(abort=kind is not None)

    def finish(self, *, abort):
        failures = []
        for process, channel in self.processes:
            if process.is_alive():
                if abort:
                    process.terminate()
                else:
                    try:
                        channel.send(None)
                    except (BrokenPipeError, EOFError) as error:
                        failures.append(str(error))
            channel.close()
        for process, _ in self.processes:
            process.join(IPC_JOIN_SECONDS)
            if process.is_alive():
                process.kill()
                process.join(IPC_JOIN_SECONDS)
                failures.append("LP subprocess exceeded shutdown deadline")
            if process.is_alive():
                raise TimeoutError("LP subprocess did not exit after SIGKILL")
            if process.exitcode:
                failures.append(str(process.exitcode))
            process.close()
        self.processes.clear()
        if failures and not abort:
            raise RuntimeError(f"LP subprocess shutdown failed: {failures}")

    def solve(self, namespace, pairs, graphs, scale, *, reverse_submission=False, audit_first=True):
        keys = sorted({pair_key(*pair) for pair in pairs})
        order = keys[::-1] if reverse_submission else keys
        def tasks(items):
            return [(key, graphs[key[0]], graphs[key[1]], scale, audit_first and key == keys[0]) for key in items]

        if not self.processes:
            results = list(map(run_task, tasks(order)))
        else:
            results = []
            with ThreadPoolExecutor(max_workers=self.count) as transfers:
                work = [transfers.submit(exchange, channel, tasks(order[i::self.count]))
                        for i, (_, channel) in enumerate(self.processes)]
                try:
                    for pending in as_completed(work, timeout=IPC_UNIT_SECONDS):
                        results.extend(pending.result())
                except BaseException:
                    self.finish(abort=True)
                    raise
        found = {key: (answer, seconds) for key, answer, seconds in results}
        if len(found) != len(keys):
            raise ValueError(f"missing LP pairs in {namespace}")
        return {key: found[key][0] for key in keys}, {key: found[key][1] for key in keys}


def lp_process(connection, denied, writable_probe):
    with connection:
        child_restrict(denied, writable_probe)
        connection.send("ready")
        while (tasks := connection.recv()) is not None:
            connection.send([run_task(task) for task in tasks])


def exchange(connection, tasks):
    result = []
    for start in range(0, len(tasks), IPC_BATCH_PAIRS):
        connection.send(tasks[start:start + IPC_BATCH_PAIRS])
        result.extend(receive(connection))
    return result


def receive(connection):
    if not connection.poll(IPC_RESPONSE_SECONDS):
        raise TimeoutError("LP subprocess exceeded its response deadline")
    return connection.recv()
