"""Float64 transport for one ordered pair. No graph or label I/O."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist, pdist


_STEPS = 20_000
_TOL = 1e-9


def finite(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite input or iterate")
    return x


def distances(source, query):
    """Median over positive, unordered within-source pairs only."""
    source, query = finite(source), finite(query)
    pairs = finite(pdist(source, "sqeuclidean"))
    positive = pairs[pairs > 0]
    scale = float(np.median(positive)) if positive.size else 1.
    return finite(cdist(query, source, "sqeuclidean") / scale), scale


def _lse(x, axis):
    high = x.max(axis=axis, keepdims=True)
    return high.squeeze(axis) + np.log(np.exp(x - high).sum(axis=axis))


def _relative(x, ref):
    return float(np.max(np.abs(x - ref) / ref))


def _refine(log_k, x, a, b):
    """S21 only. The last log multiplier fixes the arbitrary additive constant."""
    x = x - x[-1]

    def normalized(v):
        logits = log_k + v
        q = finite(a[:, None] * np.exp(logits - _lse(logits, 1)[:, None]))
        col = q.sum(axis=0)
        return q, col, _relative(col, b)

    q, col, err = normalized(x)
    trials = 0
    for step in range(1, 101):
        jac = np.diag(col) - q.T @ (q / a[:, None])
        delta = np.linalg.lstsq(jac[:-1, :-1], (b - col)[:-1], rcond=1e-14)[0]
        direction = finite(np.append(delta, 0.))
        for i in range(31):
            trials += 1
            trial_x = finite(x + 2.**(-i) * direction)
            q1, col1, err1 = normalized(trial_x)
            if err1 < err:
                x, q, col, err = trial_x, q1, col1, err1
                break
        else:
            raise ArithmeticError("S21 Newton line search failed")
        # Re-evaluate the original next-column fixed point after the row update.
        u = np.log(a) - _lse(log_k + x, 1)
        proposal = finite(np.log(b) - _lse(log_k + u[:, None], 0))
        residual = float(np.max(np.abs(proposal - x)))
        hard = max(_relative(q.sum(axis=1), a), err)
        if max(residual, hard) <= _TOL:
            return q, residual, hard, step, trials
    raise ArithmeticError("S21 Newton limit exhausted")


def cost_record():
    return dict(slots=0, skipped=0, analytic=0, iterative=0, iterations=0,
                refined=0, newton_steps=0, line_trials=0, cached=0,
                max_residual=0., max_hard_error=0., raw_real=0., raw_null=0.,
                deficit=0., excess=0.)


def add_cost(total, stats):
    for name in total:
        if name.startswith("max_"):
            total[name] = max(total[name], stats[name])
        else:
            total[name] += stats[name]
    return total


@dataclass
class Transport:
    real: np.ndarray
    null: np.ndarray
    cost: dict
    log_real: np.ndarray | None = None


def solve(key, cost, a, b, epsilon=.05, rho=.15, c_empty=.5):
    """One directed solve. S23 returns its unprojected plan. S24 uses S01 twice."""
    if key not in ("S01", "S19", "S20", "S21", "S22", "S23", "S25", "S26"):
        raise ValueError("unregistered directed transport")
    cost, a, b = map(finite, (cost, a, b))
    finite([epsilon, rho, c_empty])
    if (a.ndim != 1 or b.ndim != 1 or not a.size or not b.size
            or cost.shape != (a.size, b.size) or np.min(cost) < 0
            or np.min(a) <= 0 or np.min(b) <= 0 or epsilon <= 0
            or rho < 0 or c_empty <= 0
            or not np.isclose(a.sum(), b.sum(), rtol=1e-12, atol=0)):
        raise ValueError("invalid transport problem")

    has_null = key in ("S01", "S19", "S20", "S23")
    hard_rows = key not in ("S23", "S25", "S26")
    balanced = key == "S21"
    soft = rho / (rho + epsilon)
    ta = 1. if hard_rows else soft
    tb = 1. if balanced else (0. if key == "S20" else soft)
    la, lb = np.log(a), np.log(b)
    prior = b / b.sum() / (2 if has_null else 1)
    if key == "S19":
        if a.size != b.size or b.size < 2:
            raise ValueError("S19 requires at least two source events")
        prior = np.full_like(b, 1 / (2 * (b.size - 1)))
    log_k = finite(la[:, None] + np.log(prior) - cost / epsilon)
    if key == "S19":
        np.fill_diagonal(log_k, -np.inf)  # the only structural zeros
    if has_null:
        empty = finite(la - np.log(2.) - c_empty / epsilon)
        log_k = np.column_stack([log_k, empty])
    if hard_rows:
        # A row constant cancels exactly under the hard row normalization.
        log_k = log_k - log_k.max(axis=1, keepdims=True)

    def update(v):
        log_u = ta * (la - _lse(log_k + v, 1))
        candidate = np.zeros_like(v)
        if tb:
            candidate[:b.size] = tb * (lb - _lse(log_k[:, :b.size] + log_u[:, None], 0))
        if not (np.isfinite(log_u).all() and np.isfinite(candidate).all()):
            raise ArithmeticError("nonfinite scaling")
        return log_u, candidate

    # A residual check also computes exactly the next iteration's multipliers.
    _, next_v = update(np.zeros(log_k.shape[1]))
    steps = trials = 0
    for it in range(1, _STEPS + 1):
        v = next_v
        u, next_v = update(v)
        residual = float(np.max(np.abs(next_v - v)))
        if residual <= _TOL:
            log_q = (log_k + v) + u[:, None]
            q = finite(np.exp(log_q))
            hard = _relative(q.sum(axis=1), a) if hard_rows else 0.
            if balanced:
                hard = max(hard, _relative(q.sum(axis=0), b))
            if hard <= _TOL:
                break
    else:
        if not balanced:
            raise ArithmeticError(f"{key} scaling limit exhausted, residual={residual}")
        q, residual, hard, steps, trials = _refine(log_k, v, a, b)

    real = q[:, :b.size]
    null = q[:, -1] if has_null else np.zeros_like(a)
    stats = cost_record()
    stats.update(slots=1, analytic=int(tb == 0.), iterative=int(tb != 0.),
                 iterations=it, refined=int(steps > 0), newton_steps=steps,
                 line_trials=trials, max_residual=residual, max_hard_error=hard,
                 raw_real=float(real.sum()), raw_null=float(null.sum()))
    # Feature barycentres need pre-exponentiation log weights, even on tiny rows.
    return Transport(real, null, stats, log_q if key in ("S25", "S26") else None)


def project(real, null, budget):
    """Pi_a, including total mass supplied and removed by the projection."""
    real, null, budget = map(finite, (real, null, budget))
    if (real.ndim != 2 or null.shape != (len(real),) or budget.shape != null.shape
            or (real < 0).any() or (null < 0).any() or (budget <= 0).any()):
        raise ValueError("invalid masses")
    s = finite(real.sum(axis=1) + null)
    ratio = np.ones_like(budget)
    np.divide(budget, s, out=ratio, where=s > budget)
    missing = np.maximum(budget - s, 0.)
    excess = np.maximum(s - budget, 0.)
    p, d = real * ratio[:, None], null * ratio + missing
    if _relative(p.sum(axis=1) + d, budget) > _TOL:
        raise ArithmeticError("row restoration failed")
    return p, d, float(missing.sum()), float(excess.sum())


def action_plan(key, cost, n_query, epsilon=.05, rho=.15, c_empty=.5, forward=None):
    """Active rows/columns only. For S24 the forward input is the exact S01 plan."""
    cost = finite(cost)
    rows, cols = cost.shape
    a = np.full(rows, 1. / n_query)
    if rows == 0 or cols == 0 or (key == "S19" and cols == 1):
        return Transport(np.zeros_like(cost), a, dict(cost_record(), slots=1, skipped=1))
    b = np.full(cols, (rows / n_query) / cols)
    if key == "S24":
        if forward is None or forward.real.shape != cost.shape:
            raise ValueError("S24 requires S01 forward plan")
        backward = solve("S01", cost.T, b, a, epsilon, rho, c_empty)
        p, d, deficit, excess = project(backward.real.T, np.zeros_like(a), a)
        answer = Transport((forward.real + p) / 2, (forward.null + d) / 2,
                           dict(backward.cost, cached=1, deficit=deficit, excess=excess))
    else:
        answer = solve(key, cost, a, b, epsilon, rho, c_empty)
        if key == "S23":
            p, d, deficit, excess = project(answer.real, answer.null, a)
            answer = Transport(p, d, dict(answer.cost, deficit=deficit, excess=excess))
    if _relative(answer.real.sum(axis=1) + answer.null, a) > _TOL:
        raise ArithmeticError("action row budget")
    return answer


def barycentres(log_real, source, labels=None):
    """Only the S25 control is permitted to supply source labels."""
    log_real, source = finite(log_real), finite(source)
    log_mass = _lse(log_real, 1)
    mass = finite(np.exp(log_mass))
    weights = finite(np.exp(log_real - log_mass[:, None]))
    weights[mass == 0] = 0.
    answer = dict(w=np.minimum(1., len(mass) * mass), h=finite(weights @ source))
    if labels is not None:
        answer["y"] = finite(weights @ labels)
    return answer
