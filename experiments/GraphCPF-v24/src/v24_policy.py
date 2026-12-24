"""V24 blind policy construction, local to a single ordered domain pair."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from v24_transport import (Transport, action_plan, add_cost, barycentres, cost_record,
                           distances, finite, solve)


_DEFAULT = (.25, .05, .15, .5)
_GRID = {f"P{i:03}": p for i, p in enumerate(product(
    (.125, .25, .5), (.02, .05, .1), (0., .05, .15, .5), (.25, .5, 1.)))}
_CORE = {"S01", "S07", "S08", "S09", "S27"} | {f"S{k}" for k in range(11, 25)}


def _labels(ys, size):
    y = finite(ys)
    if y.shape != (size,) or not ((y == 0) | (y == 1)).all():
        raise ValueError("source labels")
    return y


def feature_aux(key, hs, ht, ys, ft):
    """One frozen full-source warmup coordinate system, no probe features."""
    if key not in ("S25", "S26"):
        raise ValueError("feature control")
    hs, ht = finite(hs), finite(ht)
    cost, scale = distances(hs, ht)
    cost *= .5
    labels = None
    if key == "S25":
        labels = _labels(ys, len(hs))
        f = finite(ft).reshape(-1, 1)
        if f.shape != (len(ht), 1):
            raise ValueError("warmup target scores")
        cost += np.logaddexp(0., f) - f * labels
    plan = solve(key, cost, np.full(len(ht), 1 / len(ht)), np.full(len(hs), 1 / len(hs)))
    return dict(barycentres(plan.log_real, hs, labels), scale=scale, cost=plan.cost)


def _scores(f):
    f = finite(f)
    if f.ndim != 2 or f.shape[1] != 7 or len(f) == 0:
        raise ValueError("expected nonempty seven-score matrix")
    return f


def _changes(f):
    h = (f >= 0).astype(np.int8)
    return h - h[:, :1]


def _groups(f):
    return np.abs(f[:, 1:] - f[:, :1]).argmax(axis=1) // 2


def _geometry(fs, ft, signed=False):
    def response(f):
        u = np.column_stack([f[:, 0], f[:, 1:] - f[:, :1]])
        return u if signed else np.abs(u)

    s, t = response(fs), response(ft)
    rms = finite(np.sqrt(np.mean(s ** 2, axis=0) + 1e-8))
    cost, scale = distances(s / (rms + np.abs(s)), t / (rms + np.abs(t)))
    return cost, scale, rms


def derangement(n, seed, arm, fold):
    rng = np.random.default_rng([seed, 24, arm, fold])
    order = np.arange(n)
    if n > 1:
        while True:
            perm = rng.permutation(n)
            if np.all(perm != order):
                return perm
    return order


def _match_ray(base, slope, count):
    """Search the registered breakpoints and intervals, evaluating zero as class 1."""
    active = slope != 0
    with np.errstate(over="ignore"):
        roots = -base[active] / slope[active]
    points = np.unique(np.r_[0., roots[np.isfinite(roots) & (roots >= 0)]])
    mids = points[:-1] + (points[1:] - points[:-1]) / 2
    candidates = finite(np.unique(np.r_[points, mids, points[-1] + max(1., points[-1])]))
    counts = np.count_nonzero((finite(base + candidates[:, None] * slope) >= 0)
                              != (base >= 0), axis=1)
    return float(candidates[np.abs(counts - count).argmin()])


def _head_control(fs, ft, hs, ht, seed, m):
    hs, ht = finite(hs), finite(ht)
    if hs.shape != (len(fs), 384) or ht.shape != (len(ft), 384):
        raise ValueError("S12 requires paired 384-dimensional probe embeddings")
    rays = np.random.default_rng([seed, 24, 12, m]).standard_normal((3, 384))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    ns, nt = fs.copy(), ft.copy()
    coeff = [0.]
    for k in range(1, 7):
        v = rays[(k - 1) // 2] * (1 if k % 2 else -1)
        slope = ht @ v
        c = _match_ray(ft[:, 0], slope, np.count_nonzero(_changes(ft)[:, k]))
        ns[:, k] = fs[:, 0] + c * (hs @ v)
        nt[:, k] = ft[:, 0] + c * slope
        coeff.append(c)
    return finite(ns), finite(nt), coeff


@dataclass
class _View:
    fs: np.ndarray
    ft: np.ndarray
    qs: np.ndarray
    qt: np.ndarray
    cost: np.ndarray
    details: dict


def _view(fold, key, r, seed, m):
    fs, ft = _scores(fold["fs"][r]), _scores(fold["ft"][r])
    details = {}
    if key == "S12":
        fs, ft, details["ray_coeff"] = _head_control(fs, ft, fold["hs"], fold["ht"], seed, m)
    if key == "S17":
        perm = np.r_[0, derangement(6, seed, 17, m) + 1]
        fs = fs[:, perm]
        details["source_order"] = perm.tolist()
    if key == "S18":
        cost = None
    else:
        cost, scale, rms = _geometry(fs, fs if key == "S19" else ft, key == "signed")
        details.update(distance_scale=scale, rms=rms.tolist())
    return _View(fs, ft, _changes(fs), _changes(ft), cost, details)


@dataclass
class _Event:
    rows: np.ndarray
    cols: np.ndarray
    plan: Transport
    branch: str


def _events(view, mode, epsilon, rho, c_empty, forward=None):
    """Solve over whole action sets. Neither source outcomes nor group IDs enter."""
    events = {}
    query = view.qs if mode == "S19" else view.qt
    for k in range(1, 7):
        rows = np.flatnonzero(query[:, k])
        cols = (np.arange(len(view.qs)) if mode == "S13"
                else np.flatnonzero(view.qs[:, k]))
        cost = view.cost[np.ix_(rows, cols)]
        if mode == "S16":
            p, d, stats = np.zeros_like(cost), np.zeros(len(rows)), cost_record()
            for sign in (-1, 1):
                rr = np.flatnonzero(query[rows, k] == sign)
                cc = np.flatnonzero(view.qs[cols, k] == sign)
                sub = action_plan("S01", cost[np.ix_(rr, cc)], len(query), epsilon, rho, c_empty)
                p[np.ix_(rr, cc)], d[rr] = sub.real, sub.null
                add_cost(stats, sub.cost)
            plan = Transport(p, d, stats)
        else:
            transport = {"S13": "S20", "S12": "S01", "S17": "S01",
                         "S27": "S01"}.get(mode, mode)
            plan = action_plan(transport, cost, len(query), epsilon, rho, c_empty,
                               forward[k].plan if mode == "S24" else None)
        if not len(rows):
            branch = "no_query"
        elif not len(cols) or (mode == "S19" and len(cols) == 1):
            branch = "all_null"
        elif mode == "S16":
            branch = "direction_split"
        else:
            branch = "analytic" if plan.cost["analytic"] else "iterative"
        events[k] = _Event(rows, cols, plan, branch)
    return events


def _support(view, ys, original):
    qs, qt = view.qs, view.qt
    error = (view.fs[:, 0] >= 0) != ys
    flips = qs != 0
    table = []
    for k in range(7):
        si, tj = qs[:, k], qt[:, k]
        row = dict(k=k, ns=len(ys), E=int(error.sum()), I=int(flips[:, k].sum()),
                   C=int((error & flips[:, k]).sum()), D=int((~error & flips[:, k]).sum()),
                   I_minus=int((si < 0).sum()), I_plus=int((si > 0).sum()),
                   J=int(np.count_nonzero(tj)), J_minus=int((tj < 0).sum()),
                   J_plus=int((tj > 0).sum()))
        if "ray_coeff" in view.details:
            row.update(coef=view.details["ray_coeff"][k],
                       source_gap_pp=100 * (row["I"] - np.count_nonzero(original.qs[:, k])) / len(qs),
                       target_gap_pp=100 * (row["J"] - np.count_nonzero(original.qt[:, k])) / len(qt),
                       endpoint_rms=float(np.sqrt(np.mean(view.ft[:, k] ** 2))))
        table.append(row)
    table[0].update(union_count=int(flips.any(axis=1).sum()),
                    union_minus=int((qs < 0).any(axis=1).sum()),
                    union_plus=int((qs > 0).any(axis=1).sum()))
    for i, count in enumerate(np.bincount(flips.sum(axis=1), minlength=7)):
        table[0][f"hist{i}"] = int(count)
    for i in range(1, 7):
        for j in range(i + 1, 7):
            union = int((flips[:, i] | flips[:, j]).sum())
            both = int((flips[:, i] & flips[:, j]).sum())
            table[0][f"union_{i}{j}"] = union
            table[0][f"jaccard_{i}{j}"] = both / union if union else None
    return table


def _effective(w):
    total, square = float(w.sum()), float(w @ w)
    return total * total / square if square else 0.


def _matched(events, view):
    """Private block. Columns are negative source flips, positive source flips, null."""
    out = np.zeros((*view.qt.shape, 3))
    for k, event in events.items():
        signs = view.qs[event.cols, k]
        for index, direction in enumerate((-1, 1)):
            out[event.rows, k, index] = event.plan.real[:, signs == direction].sum(axis=1)
        out[event.rows, k, 2] = event.plan.null
    if not np.allclose(out.sum(axis=2), (view.qt != 0) / len(view.qt), atol=1e-12, rtol=1e-9):
        raise ArithmeticError("matched row budget")
    return out


def _evidence(w, u, f, contribution, signed_edges):
    """Contribution already sums every edge belonging to the same source graph."""
    real = float(w.sum())
    if abs(real + u - f) > 1e-8:
        raise ArithmeticError("group mass")
    mw = float(w.max(initial=0.))
    pos = contribution[contribution > 0]
    mp = float(pos.max(initial=0.))
    b = float(contribution.sum()) - u
    s = b - 2 * mp
    h = f - 2 * (u + mw)
    if not signed_edges and (abs(b - (2 * pos.sum() - f)) > 1e-8 or s > h + 1e-8):
        raise ArithmeticError("group evidence identity")
    return dict(F=f, U=u, R=real, Wpos=None if signed_edges else float(pos.sum()),
                mW=mw, mpos=mp, neff=_effective(w),
                neff_pos=None if signed_edges else _effective(pos),
                H=None if signed_edges else h, B=b, S=s)


def _breakdown(data, qs, qt, p, signs, factor):
    for a, s in ((-1, "m"), (1, "p")):
        for b, t in ((-1, "m"), (1, "p")):
            mask = qs == a
            data["Gs_" + s + t] = float(p[qt == b][:, mask].sum(axis=0) @ signs[mask]) * factor


def _action(view, key, ys, groups, g, ng, k, event, default):
    # The identity event is represented by empty arrays in the same coordinates.
    rows, cols, plan = event.rows, event.cols, event.plan
    use = groups[rows] == g
    p = plan.real[use]
    factor = len(groups) / ng
    f = int(use.sum()) / ng
    u = float(plan.null[use].sum()) * factor
    w = p.sum(axis=0) * factor
    qs = view.qs[cols, k]
    qt = (view.qs if key == "S19" else view.qt)[rows[use], k]
    labels = 2 * ys[cols] - 1
    signs = labels * qs
    signed_edges = key in ("S14", "S15")
    if key == "S13":
        signs = 2. * ((view.fs[cols, 0] >= 0) != ys[cols]) - 1
    if signed_edges or default:
        label_gain = (p[qt > 0].sum(axis=0) - p[qt < 0].sum(axis=0)) * factor * labels
    gain = label_gain if signed_edges else w * signs
    data = _evidence(w, u, f, gain, signed_edges)
    if default:
        _breakdown(data, qs, qt, p, signs, factor)
        data["B_label"] = float(label_gain.sum()) - u
        data["S_label"] = data["B_label"] - 2 * float(label_gain.max(initial=0.))
        if abs(data["B"] - data["B_label"] - 2 * (data["Gs_mp"] + data["Gs_pm"])) > 1e-8:
            raise ArithmeticError("label transfer sign")
    score = data["S"]
    if key == "S07":
        score = data["B"]
    elif key == "S11":
        score = score / f if f else 0.
    stats = plan.cost
    data.update(g=g, ng=ng, k=k, score=score, branch=event.branch,
                I=int(np.count_nonzero(view.qs[:, k])), J=len(rows),
                iterations=stats["iterations"], residual=stats["max_residual"],
                hard_error=stats["max_hard_error"], refined=stats["refined"],
                newton_steps=stats["newton_steps"], line_trials=stats["line_trials"],
                raw_real=stats["raw_real"], raw_null=stats["raw_null"],
                deficit=stats["deficit"], excess=stats["excess"])
    return data, w


def _rank(actions, force=False):
    """Sort scores within tolerance by index. S08 admits only nonempty flips."""
    eligible = [a for a in actions if not force or a["F"] > 0] or [actions[0]]
    scores = sorted((a["score"] for a in actions), reverse=True)
    gap_zero = max(a["score"] for a in actions[1:])
    for a in actions:
        a.update(chosen=False, rank=None, gap_zero=gap_zero, gap_next=scores[0] - scores[1])
    for i in range(len(eligible)):
        best = max(a["score"] for a in eligible)
        top = min((a for a in eligible if best - a["score"] <= 1e-12), key=lambda a: a["k"])
        top["rank"] = i + 1
        if i == 0:
            winner = top["k"]
            top["chosen"] = True
        eligible.remove(top)
    return winner


def _group_scores(key, view, ys, groups, events, default):
    empty = np.empty(0, dtype=int)
    zero = _Event(empty, empty, Transport(np.empty((0, 0)), np.empty(0), cost_record()), "identity")
    candidates = {0: zero, **events}
    selected_mass = np.zeros(len(ys))
    decisions = np.zeros(3, dtype=np.int8)
    table = []
    for g, ng in enumerate(np.bincount(groups, minlength=3).tolist()):
        if ng == 0:
            continue
        rows, weights = [], []
        for k in range(7):
            row, w = _action(view, key, ys, groups, g, ng, k, candidates[k], default)
            rows.append(row)
            weights.append(w)
        choice = _rank(rows, force=key == "S08")
        decisions[g] = choice
        selected_mass[candidates[choice].cols] += (ng / len(groups)) * weights[choice]
        table.extend(rows)
    return table, decisions, selected_mass


def _source_policy(key, view, ys, groups, events, support):
    """Fix the choices on held-out source only, then describe target coverage."""
    if key == "S18":
        scores = {(g, s["k"]): (s["C"] - s["D"]) / len(ys)
                  for g in range(3) for s in support}
        mass = None
        extra = {}
    else:
        src = _groups(view.fs)
        rows, _, mass = _group_scores(key, view, ys, src, events, False)
        scores = {(a["g"], a["k"]): a["score"] for a in rows}
        extra = dict(source_actions=rows, source_sizes=np.bincount(src, minlength=3).tolist())
    table, decisions = [], np.zeros(3, dtype=np.int8)
    for g, ng in enumerate(np.bincount(groups, minlength=3).tolist()):
        if not ng:
            continue
        rows = []
        for k in range(7):
            score = scores.get((g, k), 0.)
            branch = ("source_global" if key == "S18" else
                      "source_group" if (g, k) in scores else "empty_source_group")
            rows.append(dict(g=g, ng=ng, k=k, branch=branch, I=support[k]["I"], J=support[k]["J"],
                             F=np.count_nonzero(view.qt[groups == g, k]) / ng,
                             U=None, R=None, Wpos=None, mW=None, mpos=None, neff=None,
                             neff_pos=None, H=None, S=score, score=score,
                             B=score if key == "S18" else None,
                             iterations=None, residual=None, hard_error=None))
        decisions[g] = _rank(rows)
        table.extend(rows)
    return table, decisions, mass, extra


def _outcomes(view, events, ys, key, default, original):
    """Only enter after both complete fold plans have been fixed."""
    ys = _labels(ys, len(view.fs))
    support = _support(view, ys, original)
    groups = _groups(view.ft) if key != "S09" else np.zeros(len(view.ft), dtype=int)
    if key in ("S18", "S19"):
        table, decisions, mass, extra = _source_policy(key, view, ys, groups, events, support)
    else:
        table, decisions, mass = _group_scores(key, view, ys, groups, events, default)
        extra = {}
    selected = decisions[groups]
    proposal = view.qt[np.arange(len(groups)), selected] != 0
    if default:
        extra["matched"] = _matched(events, view)
    return dict(logits=view.ft, group=groups, selected=selected, proposal=proposal,
                actions=table, support=support, group_sizes=np.bincount(groups, minlength=3).tolist(),
                selected_sum=float(mass.sum()) if mass is not None else None,
                selected_sq=float(mass @ mass) if mass is not None else None,
                selected_neff=_effective(mass) if mass is not None else None,
                **view.details, **extra)


def _fuse(folds):
    base = np.stack([f["logits"][:, 0] for f in folds])
    changed = np.stack([f["logits"][np.arange(len(f["selected"])), f["selected"]] for f in folds])
    active = np.stack([f["proposal"] for f in folds])
    conflict = active.all(axis=0) & ((changed[0] >= 0) != (changed[1] >= 0))
    take = active & ~conflict
    count = take.sum(axis=0)
    endpoint = np.where(take, changed, 0.).sum(axis=0, dtype=np.float64) / np.maximum(1, count)
    teacher = np.where(take, changed, base).mean(axis=0, dtype=np.float64)
    return dict(w=.5 * count, t=finite(endpoint), teacher=finite(teacher), conflict=conflict)


class PolicyEngine:
    """Lifetime is exactly one source, target and seed. No cache is persisted."""

    def __init__(self, folds, seed):
        if len(folds) != 2:
            raise ValueError("two probe folds required")
        self.folds = folds
        self.seed = int(seed)
        self._views = {}
        self._shared = {}

    def _get_view(self, m, mode, r):
        name = "signed" if mode in ("S13", "S27") else mode
        if name not in ("signed", "S12", "S17", "S18", "S19"):
            name = "absolute"
        cache_id = m, name, r
        if cache_id not in self._views:
            self._views[cache_id] = _view(self.folds[m - 1], name, r, self.seed, m)
        return self._views[cache_id]

    def _plans(self, m, key, params, total):
        mode = {"S07": "S01", "S08": "S01", "S09": "S01", "S11": "S01",
                "S14": "S13", "S15": "S01"}.get(key, key)
        view = self._get_view(m, mode, params[0])
        if mode == "S18":
            return view, {}
        cache_id = m, mode, params
        if cache_id in self._shared:
            total["cached"] += 6
            return view, self._shared[cache_id]
        forward = None
        if mode == "S24":
            forward_id = m, "S01", params
            if forward_id not in self._shared:
                self._plans(m, "S01", params, total)
            forward = self._shared[forward_id]
        events = _events(view, mode, *params[1:], forward)
        for event in events.values():
            add_cost(total, event.plan.cost)
        # Do not retain the full grid of transport matrices.
        if (mode in ("S01", "S13") and params == _DEFAULT) or mode == "S20":
            self._shared[cache_id] = events
        return view, events

    def evaluate(self, key, r=.25, epsilon=.05, rho=.15, c_empty=.5):
        params = tuple(map(float, (r, epsilon, rho, c_empty)))
        if key in _GRID:
            if params != _GRID[key]:
                raise ValueError("grid policy and axes do not agree")
            key = "S20" if key == "P049" else "S01"
        elif key not in _CORE or (key != "S01" and params != _DEFAULT):
            raise ValueError("unregistered policy or ablation parameters")
        if key == "S20":
            params = (.25, .05, 0., .5)
        default = key == "S01" and params == _DEFAULT
        total = cost_record()
        blind = [self._plans(m, key, params, total) for m in (1, 2)]
        if len(blind[0][0].ft) != len(blind[1][0].ft):
            raise ValueError("inconsistent target counts")
        originals = ([self._get_view(m, "S01", r) for m in (1, 2)]
                     if key == "S12" else [None, None])
        out = [_outcomes(view, events, fold["ys"], key, default, original)
               for fold, (view, events), original in zip(self.folds, blind, originals)]
        return dict(folds=out, cost=total, **_fuse(out))
