"""Same partial transport LP with dual variables as columns for dense blocks.

No torch imports here. Installed only inside solver children. Every
positive arc gets its own inequality, including ties and parallel edges.
"""

import warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix
import transport
from transport import Transport, solve_block as primal
from pool import child as isolated_child, Pool as V8Pool
from worker_env import spawn_environment


def certified(reward, a, b):
    i, j = np.nonzero(reward > 0)
    if len(i) <= 128:
        return primal(reward, a, b)
    # min a sum u + b sum v subject to u_i + v_j >= reward_ij, u,v>=0
    n, m = reward.shape
    edges = reward[i, j]
    cost = np.r_[np.full(n, a), np.full(m, b)]
    matrix = csr_matrix(
        (-np.ones(2 * len(i)), np.column_stack((i, n + j)).ravel(), np.arange(0, 2 * len(i) + 1, 2)),
        shape=(len(i), n + m),
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads", category=OptimizeWarning
        )
        fit = linprog(
            cost,
            A_ub=matrix,
            b_ub=-edges,
            method="highs-ds",
            options={
                "threads": 1,
                "presolve": False,
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        )
    if not fit.success:
        raise ArithmeticError(fit.message)
    # Negating the inequality marginals recovers a feasible primal transport.
    flow = -fit.ineqlin.marginals
    prices = fit.x
    if not np.isfinite(flow).all() or not np.isfinite(prices).all():
        raise ArithmeticError("nonfinite transport")
    quality = float(edges @ flow)
    gap = abs(quality - float(cost @ prices))
    violation = max(
        0.0,
        float(-flow.min()),
        float(np.bincount(i, weights=flow).max() - a),
        float(np.bincount(j, weights=flow).max() - b),
    )
    dual = max(float(-prices.min()), float(np.max(edges - prices[i] - prices[n + j])))
    if max(violation, gap, dual) > 1e-8:
        raise ArithmeticError(f"transport certificate {violation=} {gap=} {dual=}")
    return Transport(quality, float(flow.sum()), 0.0, violation, gap)


def child(channel, denied, probe):
    transport.solve_block = certified
    isolated_child(channel, denied, probe)


class Pool(V8Pool):
    """Preserve V8 pipe and spawn isolation, send one dense pair per message."""

    def __enter__(self):
        import os

        if os.environ.get("MKL_THREADING_LAYER") != "SEQUENTIAL":
            raise RuntimeError("unexpected MKL threading layer")
        try:
            with spawn_environment():
                for _ in range(self.count):
                    parent, end = self.context.Pipe()
                    proc = self.context.Process(target=child, args=(end, *self.restrictions))
                    try:
                        proc.start()
                    finally:
                        end.close()
                    self.processes.append((proc, parent))
            for _, channel in self.processes:
                if transport.receive(channel) != "ready":
                    raise RuntimeError("LP worker isolation failed")
        except BaseException:
            self.finish(abort=True)
            raise
        return self

    def solve(self, namespace, pairs, graphs, scale, *, reverse_submission=False, audit_first=True):
        from multiprocessing.connection import wait

        keys = sorted({transport.pair_key(*p) for p in pairs})
        todo = iter(reversed(keys) if reverse_submission else keys)
        active = {}
        result = {}

        def submit(channel):
            key = next(todo, None)
            if key is None:
                return
            channel.send([(key, graphs[key[0]], graphs[key[1]], scale, audit_first and key == keys[0])])
            active[channel] = key

        for _, channel in self.processes:
            submit(channel)
        while active:
            for channel in wait(active):
                # EOF on worker death is fatal. No time-based early exit on large LPs.
                (row,) = channel.recv()
                key, value, seconds = row
                if key != active.pop(channel) or key in result:
                    raise ValueError("LP response mismatch")
                result[key] = (value, seconds)
                submit(channel)
        return {k: result[k][0] for k in keys}, {k: result[k][1] for k in keys}
