"""Source-only fitting, label-free holdouts and separate main/donor replays."""

from time import perf_counter

import numpy as np
from ops13 import Geometry, Replay
from policy13_train import Packed, compare, train
from search13 import ids, labels, partitions


def specs(plan, nested):
    candidates = plan["search"]["candidates"]
    default = plan["controller"]["default"]
    if candidates["H09"] != default or set(candidates) != {f"H{i:02}" for i in range(22)}:
        raise ValueError("candidate definition")
    if nested:
        return dict(candidates)
    fixed = dict.fromkeys(plan["controller"]["policies"], default)
    fixed.update({k: h for k, h in candidates.items() if k != "H09"})
    if len(fixed) != 33:
        raise ValueError("fixed policies")
    return fixed


def operation(key):
    return key if key in ("Matched", "Simple") else ""


def response(structure, base, plus, tau=0.05, minus=None):
    """base [G,M], plus and optional minus [G,2,M]."""
    p = np.broadcast_to(2 * base.mean(1, keepdims=True) - 1, structure.shape)
    if plus is None:
        sigma = np.broadcast_to(2 * base.std(1, keepdims=True), structure.shape)
        rho, zeta = [
            np.broadcast_to(2 * structure[:, j : j + 1] - 1, structure.shape) for j in (1, 0)
        ]
        return np.stack((2 * structure - 1, p, sigma, rho, zeta), axis=2)
    lower = base[:, None, :] if minus is None else minus
    divisor = tau if minus is None else 2 * tau
    d = np.tanh((plus.mean(2) - lower.mean(2)) / divisor)
    t = np.tanh((plus.std(2) - lower.std(2)) / divisor)
    return np.stack((2 * structure - 1, p, d, p * d, t), axis=2)


class Probes:
    def __init__(self, cache, diagnostics=False):
        self.cache = cache
        self.values = {}
        self.diag = diagnostics
        self.members = {"zero": cache.zero}

    def axis(self, epsilon, op=""):
        key = (epsilon, op)
        if key not in self.values:
            out = []
            for j, axis in enumerate("RD"):
                record = None
                if self.diag and abs(epsilon) == 0.25:
                    record = op + axis + ("+" if epsilon > 0 else "-")
                value = self.cache.predict((0, epsilon) if j else (epsilon, 0), op, record)
                if record:
                    self.members[record] = value
                out.append(value)
            self.values[key] = np.stack(out, axis=1)
        return self.values[key]

    def inputs(self, key, h):
        op = operation(key)
        eps = h["epsilon"]
        args = self.cache.structure, self.cache.zero
        if key == "Passive":
            x = response(*args, None)
        else:
            x = response(
                *args, self.axis(eps, op), h["tau"], self.axis(-eps) if key == "BiProbe" else None
            )
        domain = response(*args, None) if key == "DomainPassive" else x
        return x, domain.mean(0)

    def probe(self, coef, full):
        return dict(
            ids=self.cache.ids,
            E4=self.cache.zero.mean(1),
            Full=full,
            coef=coef,
            plus=self.axis(0.25).mean(2),
            minus=self.axis(-0.25).mean(2),
        )


def support(delta):
    lo = np.minimum(0, delta.min(0))
    hi = np.maximum(0, delta.max(0))
    return lo, hi, np.maximum(0.1, np.maximum(-lo, hi))


def domain(delta, lo, hi, scale, key):
    if key == "Soft":
        return delta / (scale + abs(delta))
    return np.clip(delta, lo, hi) / scale


def design(x, g, key):
    """Columns [b_R,b_D,w(5),u(5),v(5)]. Mask columns before all updates."""
    g = np.broadcast_to(g, x.shape)
    mat = np.concatenate((np.broadcast_to(np.eye(2), (*x.shape[:-1], 2)), x, g, x * g), axis=-1)
    if key == "Constant":
        mat[..., 2:] = 0
    if key == "Single":
        mat[..., 7:] = 0
    if key == "DomainTopo":
        mat[..., 8:12] = 0
        mat[..., 13:] = 0
    if key in ("OnlyR", "OnlyD"):
        mat[..., int(key == "OnlyR"), :] = 0
    return mat


def actions(policy, key, x, mean, donor=None):
    delta = mean - policy["source"]
    g = (
        domain(delta, policy["lo"], policy["hi"], np.asarray(policy["scale"]), key)
        if donor is None
        else np.asarray(donor)
    )
    weighted = design(x, g, key) * policy["theta"]
    terms = np.stack([a.sum(-1) for a in np.split(weighted, [2, 7, 12], axis=-1)], axis=-1)
    coef = policy["spec"]["cap"] * np.tanh(weighted.sum(-1))
    return coef, delta, g, terms


def _run(probes, policies, key, donor=None, record=None):
    p = policies[key]
    x, mean = probes.inputs(key, p["spec"])
    a, delta, g, terms = actions(p, key, x, mean, donor)
    members = probes.cache.predict(a, operation(key), record)
    if record:
        probes.members[record] = members
    return members.mean(1), a, delta, g, terms


def _training_data(cfg, track, teachers, graphs, splits, valid, geo, grid, nested):
    queries, base = [], []
    for e in valid:
        a, q = splits[e]

        def make(index):
            return Probes(
                Replay(
                    cfg,
                    track,
                    teachers[e],
                    [graphs[j] for j in index],
                    geo.subset(index),
                    extra=not nested,
                )
            )

        ref = make(a)
        base.append({k: ref.inputs(k, h)[1] for k, h in grid.items()})
        del ref
        queries.append(make(q))
    return queries, base


def prepare(
    cfg, plan, track, s, i, graphs, y, teachers, source4, *, nested=False, device="cpu", timing=None
):
    """Input graphs are H in search and S after lock. Never pass either validation end."""
    start = perf_counter()
    if timing is None:
        timing = {}
    identity = ids(graphs)
    y = labels(y, len(graphs))
    single = len(np.unique(y)) != 2
    if (single and not nested) or s not in range(4) or i not in range(3):
        raise ValueError("source, seed or schedule")
    grid = specs(plan, nested)
    geo = Geometry(graphs, cfg["tracks"][track]["host"]["layers"])
    splits = partitions(identity, geo.info)
    counts = np.zeros((8, len(y)), dtype=np.int64)
    private, valid, shifts = [], [], []
    rho = geo.info["rho"]
    for e, (a, q) in enumerate(splits):
        counts[e, q] = 1
        classes = dict(A=len(np.unique(y[a])), Q=len(np.unique(y[q])))
        private.append(classes)
        if classes["A"] == 2 and len(q):
            valid.append(e)
        shifts.append(float(rho[q].mean() - rho[a].mean()) if len(q) else 0.0)
    if set(teachers) != set(valid):
        raise ValueError("teacher coverage")
    available = sum(e < 6 for e in valid) >= 2
    training = dict(
        overlap=(counts @ counts.T).tolist(),
        valid=valid,
        coverage=float(counts.any(axis=0).mean()),
        counts=counts.sum(0).tolist(),
        policies={},
    )
    state = dict(
        cfg=cfg,
        track=track,
        source=s,
        seed=i,
        nested=nested,
        ids=identity.tolist(),
        available=available,
        training=training,
        private=private,
        query=[],
        rho_range=[min(shifts), max(shifts)],
        rho=float(rho.mean()),
    )
    zeros = np.zeros((2, 5))
    means = dict.fromkeys(grid, zeros)
    if not single:
        source = Probes(Replay(cfg, track, source4, graphs, geo, extra=not nested))
        means = {k: source.inputs(k, h)[1] for k, h in grid.items()}
        del source
    queries, base, packed, target = [], [], None, None
    if available:
        queries, base = _training_data(
            cfg, track, teachers, graphs, splits, valid, geo, grid, nested
        )
        caches = [q.cache for q in queries]
        target = np.stack([y[splits[e][1]] for e in valid])
        packed = Packed(caches, device, extra=not nested)
        training["numerics"] = compare(caches, packed)
        timing["cache_bytes"] = sum(
            a.numel() * a.element_size() for a in (packed.z, *packed.ops.values())
        )
        # All frozen observations are made once. Each candidate still recomputes
        # features, supports and its own differentiable adjusted predictions.
        for q in queries:
            for key, h in grid.items():
                q.inputs(key, h)
    timing["policy_cache"] = perf_counter() - start

    def candidate(key, steps):
        if steps < 1:
            raise ValueError("invalid schedule")
        h = grid[key]
        if available:
            inputs = [q.inputs(key, h) for q in queries]
            delta = np.stack([v - a[key] for (_, v), a in zip(inputs, base)])
            lo, hi, scale = support(delta)
            mean = np.mean([v for _, v in inputs], axis=0)
            g = domain(delta, lo, hi, scale, key)
            mat = design(np.stack([x for x, _ in inputs]), g[:, None], key)
            sv = np.linalg.svd(mat.reshape(-1, 17), compute_uv=False)
            rank = int((sv > sv[0] * 1e-10).sum())
            theta, first, last = train(packed, mat, target, h, operation(key), steps)
        else:
            rank, first, last = 0, None, None
            mean, theta = zeros, np.zeros(17)
            lo, hi, scale = support(zeros[None])
        return dict(
            spec=h.copy(),
            rank=rank,
            first=first,
            last=last,
            theta=theta.tolist(),
            lo=lo.tolist(),
            hi=hi.tolist(),
            scale=scale.tolist(),
            query_mean=mean.tolist(),
            source=means[key].tolist(),
            steps=steps if available else 0,
        )

    return state, candidate, queries, base


def fit(
    cfg,
    plan,
    track,
    s,
    i,
    graphs,
    y,
    teachers,
    source4,
    *,
    nested=False,
    device="cpu",
    steps=100,
    timing=None,
):
    start = perf_counter()
    if timing is None:
        timing = {}
    state, candidate, queries, base = prepare(
        cfg,
        plan,
        track,
        s,
        i,
        graphs,
        y,
        teachers,
        source4,
        nested=nested,
        device=device,
        timing=timing,
    )
    training = state["training"]
    timing["candidates"] = {}
    for key in specs(plan, nested):
        begin = perf_counter()
        training["policies"][key] = candidate(key, steps)
        timing["candidates"][key] = perf_counter() - begin
    if state["available"]:
        key = "H09" if nested else "Full"
        for q, a in zip(queries, base):
            p = dict(training["policies"][key], source=a[key])
            score, coef, *_ = _run(q, {key: p}, key)
            state["query"].append(q.probe(coef, score))
    timing["policy_total"] = perf_counter() - start
    return state


def inference_state(state, *, wrong_only=False):
    """Build a new, serializable allowlist for validation or blind workers.

    Keep the ordered fit IDs for disjointness and lock checks. No labels,
    query predictions, losses, class availability, ranks or training logs.
    """
    from copy import deepcopy

    track = state["track"]
    cfg = state["cfg"]
    view = cfg["tracks"][track]
    minimal = {k: state[k] for k in ("source", "track", "nested", "ids")}
    if state["nested"]:
        if wrong_only:
            raise ValueError("wrong requires final fit")
        minimal.update(seed=state["seed"], available=state["available"])
    elif not wrong_only:
        minimal.update(available=state["available"], rho=state["rho"], rho_range=state["rho_range"])
    host = {k: view["host"][k] for k in ("width", "head", "layers")}
    minimal["cfg"] = dict(
        dataset=cfg["dataset"],
        node_categories=cfg["node_categories"],
        tracks={track: dict(host=host, edge_categories=view["edge_categories"])},
    )
    policies = {}
    for key, p in state["training"]["policies"].items():
        if wrong_only and key != "Full":
            continue
        fields = ("theta", "source") if wrong_only else ("theta", "source", "lo", "hi", "scale")
        policies[key] = {k: p[k] for k in fields}
        policies[key]["spec"] = {k: p["spec"][k] for k in ("epsilon", "cap", "tau")}
    minimal["training"] = dict(policies=policies)
    return deepcopy(minimal)


def _population(state, models, graphs, extra=False, diagnostics=False):
    if set(state["ids"]).intersection(ids(graphs)):
        raise ValueError("population intersects source")
    return Probes(
        Replay(state["cfg"], state["track"], models, graphs, extra=extra, diagnostics=diagnostics),
        diagnostics,
    )


def validate(state, source4, low_graphs, high_graphs):
    if not state["nested"]:
        raise ValueError("search state required")
    low, high = ids(low_graphs).tolist(), ids(high_graphs).tolist()
    if set(low) & set(high):
        raise ValueError("overlapping validation tails")
    pred = dict(
        dataset=state["cfg"]["dataset"],
        track=state["track"],
        source=state["source"],
        seed=state["seed"],
        ids=dict(H=state["ids"], low=low, high=high),
        available=state["available"] and bool(low and high),
        scores=[],
        validation=[],
    )
    if pred["available"]:
        policies = state["training"]["policies"]
        for graphs in (low_graphs, high_graphs):
            probes = _population(state, source4, graphs)
            scores = {}
            for key in policies:
                scores[key], coef, *_ = _run(probes, policies, key)
                if key == "H09":
                    pred["validation"].append(probes.probe(coef, scores[key]))
            pred["scores"].append(scores)
    return pred


def _target(state, t):
    if state["nested"] or t not in range(4) or t == state["source"]:
        raise ValueError("invalid blind population")


def _selected(key):
    if key not in {f"H{i:02}" for i in range(22)}:
        raise ValueError("search key")
    return "Full" if key == "H09" else key


def _static(state, graphs, models, n, start=None):
    from host13 import predict

    if len(models) < n:
        raise ValueError("missing static prefix")
    cols = [] if start is None else [start[:, j] for j in range(start.shape[1])]
    for m in models[len(cols) : n]:
        cols.append(predict(state["cfg"], state["track"], m, graphs))
    return np.column_stack(cols)


def blind(state, plan, t, graphs, models, answer_delta, selected, *, timing=None):
    """Main target process. No donor statistics and no label inputs."""
    _target(state, t)
    if timing is None:
        timing = {}
    begin = perf_counter()
    chosen = _selected(selected)
    if len(models) != 36 or np.shape(answer_delta) != (len(graphs),):
        raise ValueError("blind input coverage")
    probes = _population(state, models[:4], graphs, True, True)
    cache = probes.cache
    all_members = _static(state, graphs, models, 36, cache.zero)
    scores = {f"E{n}": all_members[:, :n].copy().mean(1) for n in (1, 4, 8, 16, 28, 36)}
    scores["AnswerDirect"] = scores["E1"] + answer_delta
    scores["E4Answer"] = scores["E4"] + answer_delta
    timing["static_cache"] = perf_counter() - begin
    policies = state["training"]["policies"]
    coef = {}
    diag = dict(
        available=state["available"],
        selected=selected,
        wrong={},
        validation=[],
        topology=cache.geo.info,
        operators=cache.operators,
        coefs=coef,
        members=probes.members,
        max_changed=cache.max_changed,
        margin_delta=cache.margin_delta,
    )
    if "query" in state:
        # In-process synthetic comparisons. Production joins these after inference.
        diag.update(query=state["query"], training=state["training"])
    rho_delta = float(cache.geo.info["rho"].mean() - state["rho"])
    lo, hi = state["rho_range"]
    diag.update(rho_delta=rho_delta, rho_range=[lo, hi], rho_out=not lo <= rho_delta <= hi)
    for key, p in policies.items():
        scores[key], coef[key], delta, g, terms = _run(
            probes, policies, key, record="Full" if key == "Full" else None
        )
        if key == "Full":
            masked = g.copy()
            masked[:, 2:] = 0
            masked_score, masked_coef, *_ = _run(probes, policies, key, masked)
            diag.update(probes.probe(coef[key], scores[key]))
            diag.update(
                delta=delta,
                lo=np.asarray(p["lo"]),
                hi=np.asarray(p["hi"]),
                scale=np.asarray(p["scale"]),
                g=g,
                terms=terms,
                masked_score=masked_score,
                masked_coef=masked_coef,
            )
    for a in "+-":
        for b in "+-":
            point = [0.25 if sign == "+" else -0.25 for sign in (a, b)]
            probes.members[a + b] = cache.predict(point, record=a + b)
    shift = (scores["Full"] - scores["E4"]).mean()
    scores.update(
        BiasOnly=scores["E4"] + shift, Centered=scores["Full"] - shift, Tuned=scores[chosen].copy()
    )
    start = perf_counter()
    for key, point in plan["fixed_actions"].items():
        if key != "G22":
            scores[key] = cache.predict(point).mean(1)
    timing["grid"] = perf_counter() - start
    timing["blind_total"] = perf_counter() - begin
    if set(scores) != set(plan["keys_per_track"]) - {"Wrong1", "Wrong2"}:
        raise ValueError("blind coverage")
    if not all(np.isfinite(x).all() for x in scores.values()):
        raise ArithmeticError("nonfinite blind predictions")
    return dict(scores=scores, diag=diag)


def wrong(state, t, graphs, source4, donor, g):
    """Isolated replay accepting only the specified ten-dimensional donor vector."""
    _target(state, t)
    donors = sorted(set(range(4)) - {state["source"], t})
    g = np.asarray(g, float)
    if donor not in donors or g.shape != (2, 5) or not np.isfinite(g).all() or (abs(g) > 1).any():
        raise ValueError("invalid donor")
    probes = _population(state, source4, graphs)
    score, coef, *_ = _run(probes, state["training"]["policies"], "Full", donor=g)
    return dict(key=f"Wrong{1+donors.index(donor)}", score=score, coef=coef, donor=donor)


_MEMBERS = {"E4": 4, "Full": 4, "Tuned": 4, "E28": 28, "E36": 36}


def preload(state, models, arm):
    """Construct just this arm's frozen members, without any target inputs."""
    from host13 import Resident

    if arm not in _MEMBERS or len(models) < _MEMBERS[arm] or state["nested"]:
        raise ValueError("invalid deployment prefix")
    return tuple(Resident(state["cfg"], state["track"], m) for m in models[: _MEMBERS[arm]])


def deploy(state, t, graphs, models, selected, arm):
    """Deployment latency path. Weight objects resident, no target features cached."""
    from host13 import Resident

    _target(state, t)
    if len(models) != _MEMBERS.get(arm) or not all(isinstance(m, Resident) for m in models):
        raise ValueError("deploy requires the preloaded arm")
    if set(state["ids"]).intersection(ids(graphs)):
        raise ValueError("deployment intersects source")
    if arm in ("E4", "E28", "E36"):
        return _static(state, graphs, models, int(arm[1:])).mean(1)
    if arm not in ("Full", "Tuned"):
        raise ValueError(arm)
    key = _selected(selected) if arm == "Tuned" else arm
    cache = Replay(state["cfg"], state["track"], models[:4], graphs, extra=False, verify_zero=False)
    return _run(Probes(cache), state["training"]["policies"], key)[0]
