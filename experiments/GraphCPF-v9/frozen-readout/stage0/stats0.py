"""Stage 0 per-dataset scoring. Pure NumPy, no disk access.

evaluate(units, prefix="M") consumes 36 dicts with s,t,seed,m[13,n],y[n].
The JSON-compatible output is indexed as
  units["0-M0-M1"]["R3"]["acc"]      (seed-source-target)
  directions["M0->M1"]["R3"]["acc"]
  macro["R3"]["acc"]
  paired["R3-R1"]["acc"]             (mean, ci, directions, W/T/L, etc.)
Metrics are acc and auc in %, nll in nats. Contrasts are left minus right
(pp for acc/auc). W/T/L rewards lower nll. Undefined AUC is null and
omitted from means and counts. No graph-level data is returned.
"""
import warnings
import numpy as np

ARMS = tuple(f"R{i}" for i in range(13))
METRICS = ("acc", "auc", "nll")
DIRS = tuple((s, t) for s in range(4) for t in range(4) if s != t)
KEYS = tuple((s, t, i) for s, t in DIRS for i in range(3))
PAIRS = [(i, 1) for i in range(13)] + [
    (3, 0), (11, 10), (11, 3), (12, 11), (12, 7), (11, 0)
]


def _scores(unit):
    m, y = np.asarray(unit["m"]), np.asarray(unit["y"])
    if y.ndim != 1 or not y.size or y.dtype.kind not in "biuf" or not np.isin(y, [0, 1]).all():
        raise ValueError("expected a nonempty vector of binary labels")
    if m.shape != (13, y.size) or m.dtype.kind not in "iuf":
        raise ValueError("expected 13 aligned vectors of logits")
    m = m.astype(np.float64, copy=False)
    if not np.isfinite(m).all():
        raise ValueError("nonfinite logits")
    positive = y == 1
    acc = 100 * ((m > 0) == positive).mean(axis=1)
    nll = np.logaddexp(0., np.where(positive, -m, m)).mean(axis=1)
    if not np.isfinite(nll).all():
        raise ValueError("nonfinite loss")
    auc = np.full(13, np.nan)
    p = int(positive.sum())
    if 0 < p < y.size:
        for i, row in enumerate(m):
            # Each positive wins against smaller negatives and half the ties.
            neg = np.sort(row[~positive])
            a = neg.searchsorted(row[positive], "left")
            b = neg.searchsorted(row[positive], "right")
            auc[i] = ((a + b).sum() / (2 * p * neg.size)) * 100
    return np.column_stack((acc, auc, nll))


def _mean(x, axis):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        return np.nanmean(x, axis=axis)


def _number(x):
    return None if np.isnan(x) else float(x)


def _table(rows):
    return {a: dict(zip(METRICS, map(_number, row))) for a, row in zip(ARMS, rows)}


def _wtl(x, metric):
    x = x[np.isfinite(x)] * (-1 if metric == "nll" else 1)
    return [int((x > 1e-12).sum()), int((abs(x) <= 1e-12).sum()), int((x < -1e-12).sum())]


def _paired(x, metric, names, draw):
    # x[direction, seed] already contains the paired difference.
    d = _mean(x, 1)
    samples = np.stack([x[j, draw[s]] for j, (s, _) in enumerate(DIRS)])
    trials = _mean(_mean(samples, 2), 0)
    trials = trials[np.isfinite(trials)]
    src = np.array([s for s, _ in DIRS])
    return dict(
        mean=_number(_mean(d, 0)),
        ci=np.quantile(trials, [0.025, 0.975]).tolist() if trials.size else None,
        directions=dict(zip(names, map(_number, d))),
        direction_wtl=_wtl(d, metric), unit_wtl=_wtl(x, metric),
        n_units=int(np.isfinite(x).sum()), n_directions=int(np.isfinite(d).sum()),
        n_boot=int(trials.size),
        seeds=list(map(_number, _mean(x, 0))),
        by_source=[_number(_mean(d[src == s], 0)) for s in range(4)],
        leave_one_source=[_number(_mean(d[src != s], 0)) for s in range(4)],
    )


def evaluate(units, prefix="M"):
    """Use M, N or P to label domains in the serialized ledger."""
    rows = {}
    for unit in units:
        key = tuple(unit[k] for k in ("s", "t", "seed"))
        if any(type(k) is not int and not isinstance(k, np.integer) for k in key):
            raise ValueError("non-integer unit key")
        if key in rows or key not in KEYS:
            raise ValueError("duplicate or unexpected unit")
        rows[key] = _scores(unit)
    if len(rows) != len(KEYS):
        raise ValueError("missing units")
    names = [f"{prefix}{s}->{prefix}{t}" for s, t in DIRS]
    scores = np.stack([rows[k] for k in KEYS]).reshape(12, 3, 13, 3)
    directions = _mean(scores, 1)
    draw = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    contrasts = {f"R{a}-R{b}": scores[:, :, a] - scores[:, :, b] for a, b in PAIRS}
    contrasts["(R11-R10)-(R3-R1)"] = contrasts["R11-R10"] - contrasts["R3-R1"]
    return dict(
        units={f"{i}-{prefix}{s}-{prefix}{t}": _table(rows[s, t, i]) for s, t, i in KEYS},
        directions=dict(zip(names, map(_table, directions))),
        macro=_table(_mean(directions, 0)),
        paired={name: {m: _paired(x[:, :, j], m, names, draw) for j, m in enumerate(METRICS)}
                for name, x in contrasts.items()},
    )
