"""Blind V22.1 adapter. One evaluation scope per frozen engine and ordered S,T."""
from collections import Counter
from itertools import product
import hashlib
import json

import numpy as np
from numpy.linalg import norm
from scipy.optimize import minimize, minimize_scalar

AXES = ("rank_cap", "mask_repetitions", "angle_cap_deg", "lambda",
        "groups", "semantic_loss", "alpha_set")


def grid_key(cfg):
    return json.dumps({k: cfg[k] for k in AXES}, sort_keys=True, separators=(",", ":"))


def _rng(seed, stream, *ids):
    return np.random.default_rng([int(seed), stream, *map(int, ids)])


def _basis(full, y, cap, graphs):
    m = np.stack([np.mean(f["u2"][np.argsort(g["node_ids"])], axis=0, dtype=float)
                  for f, g in zip(full, graphs, strict=True)])
    mu = m.mean(0)
    info = dict(numpy=np.__version__, repeated_roots=[], rank=0)
    if len(np.unique(y)) != 2:
        return None, mu, dict(info, reason="missing_class")
    d = m[y == 1].mean(0) - m[y == 0].mean(0)
    if norm(d) <= 1e-10:
        return None, mu, dict(info, reason="class_axis")
    a = d / norm(d)
    x = m - mu
    _, s, vt = np.linalg.svd(x - np.outer(x @ a, a), full_matrices=False)
    n = int((s > max(1e-12, 1e-10 * s[0])).sum())
    info["repeated_roots"] = np.flatnonzero(np.isclose(
        np.diff(s[:n]), 0, atol=1e-10 * s[0])).tolist()
    info["rank"] = min(n + 1, cap)
    if not n:
        return None, mu, dict(info, reason="rank")
    axes = [a]
    for v in vt[:min(n, cap - 1)]:
        # Remove roundoff along the class axis before fixing PCA signs.
        for col in axes:
            v = v - (v @ col) * col
        axes.append(v / norm(v) * (1 if v[np.argmax(abs(v))] >= 0 else -1))
    return np.column_stack(axes), mu, info


def _mask(g, seed, rep):
    ids = g["node_ids"]
    local = {v: i for i, v in enumerate(ids)}
    edges = sorted({tuple(sorted((ids[i], ids[j]))) for i, j in g["edges"] if i != j})
    order = _rng(seed, 1, rep, g["gid"]).permutation(len(edges))
    return [[tuple(local[v] for v in edges[k]) for k in order[h::2]] for h in (0, 1)]


def _cross(x, a):
    return (x - x.mean(0)).T @ (a - a.mean(0)) / len(x)


def _observations(engine, graphs, full, P, mu, seed, controls, target, costs):
    """Center across BOTH folds per graph. Project once and slice for lower ranks."""
    r, p = P.shape[1], full[0]["ref"].shape[1]
    out = {"C": [], "mask": []}
    if controls:
        out.update(B=[], D=[])
        if target:
            out["E"] = []
    variances = []
    for rep in range(2):
        masks = [_mask(g, seed, rep) for g in graphs]
        digest = hashlib.sha256()
        for g, folds in zip(graphs, masks):
            ids = g["node_ids"]
            digest.update(str((g["gid"], [[(ids[i], ids[j]) for i, j in fold]
                                         for fold in folds])).encode())
        out["mask"].append(digest.hexdigest())
        views = [engine.features(graphs, edge_sets=[m[1-h] for m in masks])
                 for h in (0, 1)]
        costs["masked_feature_calls"] += 2
        mats = {k: np.zeros((len(graphs), r, r if k == "B" else p))
                for k in out if k != "mask"}
        for i, (g, f, folds) in enumerate(zip(graphs, full, masks)):
            if not folds[0]:
                continue
            xs, ends = [], []
            for h, fold in enumerate(folds):
                if fold:
                    ij = np.asarray(fold).ravel()
                    ends.extend(ij)
                    xs.append((views[h][i]["u2"][ij] - mu) @ P)
            x = np.concatenate(xs)
            opposite = np.asarray(ends).reshape(-1, 2)[:, ::-1].ravel()
            a = np.asarray(f["ref"], float)[opposite]
            mats["C"][i] = _cross(x, a)
            if rep == 0:
                variances.append(float(a.var(0).sum()))
            if controls:
                w = x[::2] - x[1::2]
                mats["B"][i] = w.T @ w / len(w)
                mats["D"][i] = _cross((f["u2"][ends] - mu) @ P, a)
                if target:
                    perm = _rng(seed, 2, rep, g["gid"]).permutation(len(a))
                    mats["E"][i] = _cross(x, a[perm])
        for k, value in mats.items():
            out[k].append(value)
    nodes = sum(len(g["nodes"]) for g in graphs)
    missing = sum(len(g["nodes"]) if g["attr"] is None else
                  sum(v is None for v in g["attr"]) for g in graphs)
    out["info"] = dict(mask_sha256=out["mask"], edgeless=1 - len(variances)/len(graphs),
                       endpoint_variance=np.mean(variances) if variances else None,
                       missing_rate=missing/nodes,
                       oov_rate=sum(int((~np.any(f["ref"][:, :-1], axis=1)).sum())
                                    for f in full)/nodes)
    return out


def _rotation(v):
    """v stores only coordinates orthogonal to e1, in radians."""
    t = norm(v)
    q = np.eye(len(v) + 1)
    if t:
        u = v/t
        q[0, 0] = np.cos(t)
        q[1:, 0] = np.sin(t)*u
        q[0, 1:] = -q[1:, 0]
        q[1:, 1:] -= 2*np.sin(t/2)**2 * np.outer(u, u)
    return q


def _problem(S, y, T, second, eps):
    classes = [S[y == c] for c in (0, 1)]
    if any(not len(x) for x in classes):
        return None
    refs = np.stack([x.mean(0) for x in classes])
    obs = T.mean(0)

    def energy(x):
        return (x*x).sum()/len(x)

    scale = .5*energy(T) + .25*sum(map(energy, classes)) + eps
    # Orthogonal actions preserve the squared norm, leaving only inner products.
    if not second:
        coef = -2*(refs @ obs.T)/scale
        eye = np.eye(len(obs))

    def delta(v):
        q = _rotation(v)
        if second:
            return (-2/scale)*np.einsum("ijk,jk->i", refs, q @ obs @ q.T - obs)
        return np.einsum("ijk,jk->i", coef, q - eye)

    return delta


def _gate(v, delta, reg, num):
    change = delta(v)
    objective = change.max() + reg*(v @ v)
    return dict(delta=change.tolist(), objective=float(objective),
                endpoint_margin=(-num["endpoint_improvement"] - change).tolist(),
                feasible=bool(change.max() < -num["endpoint_improvement"]))


def _solve(delta, rank, cfg, num):
    reg = cfg["lambda"]
    cap = np.deg2rad(cfg["angle_cap_deg"])

    def slack(x):
        return np.r_[x[-1] - delta(x[:-1]), cap**2 - x[:-1] @ x[:-1]]

    result = minimize(lambda x: x[-1] + reg*(x[:-1] @ x[:-1]), np.zeros(rank),
                      method="SLSQP", constraints={"type": "ineq", "fun": slack},
                      options=dict(ftol=num["solver_ftol"], maxiter=num["solver_maxiter"]))
    v = result.x[:-1]
    info = dict(status=int(result.status), message=str(result.message), iterations=int(result.nit))
    if not np.isfinite(result.x).all():
        return None, dict(info, reason="nonfinite_solver")
    info.update(_gate(v, delta, reg, num), v=v.tolist(), theta=float(norm(v)),
                slack=slack(result.x).tolist())
    if not result.success:
        info["reason"] = "solver"
    elif norm(v) > cap + 1e-8 or min(info["slack"]) < -1e-8:
        info["reason"] = "constraint"
    elif info["objective"] >= -num["objective_improvement"]:
        info["reason"] = "no_descent"
    elif not info["feasible"]:
        info["reason"] = "endpoints"
    return (None if "reason" in info else v), info


def _angle(delta, v, reg, num):
    if delta is None:
        return 0., dict(reason="missing_class")
    cap = norm(v)
    u = v/cap

    def objective(t):
        return delta(t*u).max() + reg*t*t

    points = np.linspace(-cap, cap, 33).tolist()
    points[16] = 0.
    key = lambda t: (objective(t), abs(t), t)
    i = points.index(min(points, key=key))
    result = minimize_scalar(objective, bounds=(points[max(0, i-1)], points[min(32, i+1)]),
                             method="bounded", options=dict(xatol=num["solver_ftol"],
                                                            maxiter=num["solver_maxiter"]))
    if not result.success or not np.isfinite(result.fun):
        return 0., dict(reason="scalar_solver", status=int(result.status))
    t = min(points + [float(result.x)], key=key)
    info = dict(_gate(t*u, delta, reg, num), status=int(result.status))
    if info["objective"] >= -num["objective_improvement"] or not info["feasible"]:
        return 0., dict(info, reason="no_descent")
    return t, info


def _cos(x, y):
    d = norm(x)*norm(y)
    return float(np.vdot(x, y)/d) if d else None


def _rank(x):
    s = np.linalg.svd(x, compute_uv=False)**2
    if not s.sum():
        return 0.
    p = s[s > 0]/s.sum()
    return float(np.exp(-p @ np.log(p)))


def _relation(x, reps):
    m = x.mean(0)
    a = norm(x, axis=(1, 2)).mean()
    b = norm(m)
    return dict(mean_norm=float(a), domain_norm=float(b), eff_rank=_rank(m),
                cancellation=float(b/a) if a else None,
                axis_share=float((norm(m[0])/b)**2) if b else None,
                mask_cos=_cos(*(z.mean(0) for z in reps)),
                na_reason="zero_norm" if not b or any(not norm(z.mean(0)) for z in reps) else None)


def _health(z, emb, base, size):
    z, emb = np.asarray(z, float), np.asarray(emb, float)
    if z.shape != base.shape or len(emb) != len(z) or not np.isfinite(z).all() or not np.isfinite(emb).all():
        raise ValueError("invalid prediction")
    d = norm(emb, axis=1)
    x = emb[d > 0]/d[d > 0, None]
    n = len(x)
    pair = float((norm(x.sum(0))**2-n)/(n*(n-1))) if n > 1 else None
    p10, p50, p90 = np.percentile(z, [10, 50, 90])
    corr = _cos(z-z.mean(), size-size.mean()) if np.ptp(z) and np.ptp(size) else None
    return dict(p10=p10, p50=p50, p90=p90, std=float(z.std()),
                pred_pos_rate=float((z >= 0).mean()), flip_rate=float(((z >= 0) != (base >= 0)).mean()),
                mean_abs_change=float(abs(z-base).mean()), corr_log_size=corr,
                eff_rank=_rank(emb-emb.mean(0)), mean_cosine=pair, zero_norm=len(z)-n,
                rel_body_movement=0., target_body_grad_norm=None)


def _random_plane(v, rng):
    u = v/norm(v)
    complement = np.eye(len(u)) - np.outer(u, u)
    w = complement @ rng.standard_normal(len(u))
    if norm(w) <= 1e-12:
        w = complement[:, norm(complement, axis=0).argmax()]
    return w/norm(w)*norm(v)


def _groups(S, T, k, seed):
    if len(S) < k:
        return None, "too_few_graphs"
    center = S.mean(0)
    scores = np.einsum("ijk,jk->i", S-center, T.mean(0)-center)
    if np.ptp(scores) <= 1e-12:
        return None, "equal_projection"
    order = np.lexsort((_rng(seed, 3).permutation(len(S)), scores))
    return np.array_split(order, k), None


def _choose(logits, y, v, delta, cfg, plan):
    rows = []
    num = plan["numeric"]
    for a in plan["alpha_sets"][cfg["alpha_set"]]:
        bce = np.logaddexp(0., (1-2*y)*logits[a])
        loss = (bce.mean() if cfg["semantic_loss"] == "natural" else
                .5*sum(bce[y == c].mean() for c in (0, 1)))
        gate = _gate(a*v, delta, cfg["lambda"], num)
        rows.append(dict(gate, alpha=a, loss=float(loss), eligible=not a or gate["feasible"]))
    best = min(row["loss"] for row in rows if row["eligible"])
    return min(row["alpha"] for row in rows if row["eligible"] and
               row["loss"] <= best + num["loss_tie"]), rows


class _Scope:
    def __init__(self, engine, source, y, target, seed, plan, core):
        self.engine, self.source, self.y, self.target = engine, source, y, target
        self.seed, self.plan, self.num = seed, plan, plan["numeric"]
        self.cost = Counter(source_feature_calls=1, target_prediction_calls=1)
        self.previous = None
        self.reuse = Counter()
        self.batch_start = self.batch_counts()
        self.directions, self.simulations, self.predictions = {}, {}, {}
        self.matrices = {}
        self.source_base = None
        if target is not None:
            self.size = np.log([len(g["nodes"]) for g in target])
            z, emb = engine.predict(target)
            self.base = np.asarray(z)
            if self.base.shape != (len(target),):
                raise ValueError("logit shape")
            self.baseline = _health(z, emb, self.base, self.size)
        else:
            del self.cost["target_prediction_calls"]
        full = engine.features(source)
        self.P, self.mu, self.info = _basis(full, y, max(plan["grid"]["rank_cap"]), source)
        if self.P is not None:
            self.S = _observations(engine, source, full, self.P, self.mu, seed, core, False, self.cost)
            if target is None:
                return
            self.cost["target_feature_calls"] += 1
            self.T = _observations(engine, target, engine.features(target), self.P,
                                   self.mu, seed, core, True, self.cost)
            self.info.update(source=self.S["info"], target=self.T["info"], seed=int(seed))

    def batch_counts(self):
        # Snapshot cumulative engine counters. Never charge earlier checkpoints
        # or other invocations that share a frozen engine.
        counts = self.engine.forward_counts
        return Counter({key: int(counts[key]) for key in ("feature_batches", "prediction_batches")})

    def charge_batches(self):
        current = self.batch_counts()
        if any(current[k] < n for k, n in self.batch_start.items()):
            raise ValueError("engine forward counters decreased")
        self.cost.update(current - self.batch_start)
        self.batch_start = current

    def forward(self, v):
        if v is None or not norm(v):
            self.reuse["prediction_hits"] += 1
            return self.base, self.baseline
        q = _rotation(v)
        key = q.tobytes()
        if key not in self.predictions:
            z, emb = self.engine.predict(self.target, P=self.P[:, :len(q)], mu=self.mu, Q=q)
            self.cost["target_prediction_calls"] += 1
            self.predictions[key] = z, _health(z, emb, self.base, self.size)
        else:
            self.reuse["prediction_hits"] += 1
        return self.predictions[key]

    def matrix(self, arm, rank, rep):
        key = arm, rank, rep
        if key in self.matrices:
            return self.matrices[key]
        ids = np.arange(len(self.y))
        sk = arm if arm in ("B", "D") else "C"
        tk = "C" if arm == "H" else arm
        src = self.S[sk]

        if arm == "H":
            order = _rng(self.seed, 4, *(g["gid"] for g in self.source)).permutation(len(ids))
            obs, ids = np.split(order, [len(ids)//3])
            ids.sort()
            obs.sort()
            tgt = src
            if not len(obs) or len(ids) < 3:
                return None
        else:
            tgt = self.T[tk]
            obs = np.arange(len(self.target))

        def select(data, index):
            reps = [x[index, :rank, :rank if arm == "B" else None] for x in data]
            mat = (reps[0]+reps[1])/2 if rep == 2 else reps[1 if rep == -1 else 0]
            return mat, _relation(mat, reps)
        S, sh = select(src, ids)
        T, th = select(tgt, obs)
        info = dict(source_relation=sh, target_relation=th, n_reference=len(ids), n_observed=len(obs))
        if arm == "H":
            info["pseudo_sha256"] = hashlib.sha256(obs.tobytes()).hexdigest()
        self.matrices[key] = S, T, ids, info
        return self.matrices[key]

    def direction(self, key, cfg):
        if key not in self.directions:
            arm, rank, rep, _, _ = key
            data = self.matrix(arm, rank, rep)
            if data is None:
                return None, None, dict(reason="insufficient_split")
            S, T, ids, health = data
            delta = _problem(S, self.y[ids], T, arm == "B", self.num["moment_eps"])
            if delta is None:
                return None, None, dict(health, reason="missing_class")
            self.cost["direction_solves"] += 1
            v, info = _solve(delta, rank, cfg, self.num)
            self.directions[key] = v, delta, dict(health, **info)
        else:
            self.reuse["direction_hits"] += 1
        return self.directions[key]

    def simulate(self, key, v, cfg, single):
        k = cfg["groups"]
        cache_key = key, k, single
        if cache_key in self.simulations:
            self.reuse["simulation_hits"] += 1
            return self.simulations[cache_key]
        S, T, ids, _ = self.matrix(*key[:3])
        y = self.y[ids]
        groups, reason = _groups(S, T, k, self.seed)
        if reason:
            return None, dict(reason=reason)
        theta = norm(v)
        angles = np.zeros(len(ids))
        details = []
        failures = Counter(missing_class=0, scalar_solver=0, no_descent=0)
        for group in groups:
            ref = np.ones(len(ids), bool)
            ref[group] = False
            ref_mats, labels = S[ref], y[ref]
            for block in np.split(group, len(group)) if single else [group]:
                delta = _problem(ref_mats, labels, S[block], key[0] == "B", self.num["moment_eps"])
                if delta is not None:
                    self.cost["single_solves" if single else "group_solves"] += 1
                t, info = _angle(delta, v, cfg["lambda"], self.num)
                angles[block] = t
                if single:
                    if "reason" in info:
                        failures[info["reason"]] += 1
                else:
                    details.append(dict(info, size=len(group), angle=t))
        if self.source_base is None:
            self.source_base = np.asarray(self.engine.predict(self.source)[0], float)
            self.cost["source_prediction_calls"] += 1
        logits = {0: self.source_base[ids]}
        for a in sorted(set().union(*self.plan["alpha_sets"].values()) - {0}):
            z = logits[0].copy()
            for t in np.unique(angles[angles != 0]):
                at = np.flatnonzero(angles == t)
                graphs = [self.source[i] for i in ids[at]]
                q = _rotation((a*t/theta)*v)
                z[at] = self.engine.predict(graphs, P=self.P[:, :len(q)], mu=self.mu, Q=q)[0]
                self.cost["source_prediction_calls"] += 1
            logits[a] = z
        if not all(np.isfinite(z).all() for z in logits.values()):
            raise ValueError("nonfinite source logits")
        if single:
            # angles is local to semantic supervision. No indexed solver
            # record, group membership or graph-level trace enters the cache.
            low, mid, high = np.percentile(angles, [10, 50, 90])
            info = dict(singleton_summary=dict(
                n=len(angles), nonzero=int(np.count_nonzero(angles)),
                angle_p10=float(low), angle_p50=float(mid), angle_p90=float(high),
                failures=dict(failures)))
        else:
            info = dict(groups=details)
        if not angles.any():
            info["reason"] = "zero_group_angles"
        self.simulations[cache_key] = logits, info
        return logits, info


    def fit(self, arm, cfg):
        if self.P is None:
            return None, 0, dict(reason=self.info["reason"])
        rank = min(cfg["rank_cap"], self.P.shape[1])
        kind = arm if arm in ("B", "D", "E", "H") else "C"
        key = kind, rank, cfg["mask_repetitions"], cfg["angle_cap_deg"], cfg["lambda"]
        v, delta, direction = self.direction(key, cfg)
        info = dict(direction=direction, rank=rank)
        if v is None:
            return None, 0, dict(info, reason=direction["reason"])
        if arm == "F":
            return v, 1, info
        logits, sim = self.simulate(key, v, cfg, arm == "G")
        info.update(sim)
        if logits is None:
            return v, 0, info
        ids = self.matrix(*key[:3])[2]
        alpha, rows = _choose(logits, self.y[ids], v, delta, cfg, self.plan)
        info["strengths"] = rows
        if not alpha:
            info.setdefault("reason", "identity_loss" if any(
                r["eligible"] and r["alpha"] for r in rows) else "strength_endpoints")
        return v, alpha, info

    def source_control(self, cfg):
        # An immutable Inference instance identifies the source checkpoint.
        # Keep only the aggregate H fit across its three deployments.
        identity = hashlib.sha256()
        for g in self.source:
            identity.update(repr(tuple(g[k] for k in ("gid", "nodes", "node_ids", "attr", "edges"))).encode())
        identity.update(self.y.tobytes())
        key = (identity.hexdigest(), int(self.seed), grid_key(cfg),
               json.dumps([self.num, self.plan["alpha_sets"]], sort_keys=True))
        if self.h_cache is not None:
            key = hashlib.sha256(repr((self.checkpoint_id, key)).encode()).hexdigest()
            if key not in self.h_cache:
                v, a, info = self.fit("H", cfg)
                self.h_cache[key] = [None if v is None else v.tolist(), a, info]
            else:
                self.reuse["h_hits"] += 1
            v, a, info = self.h_cache[key]
            return None if v is None else np.asarray(v, float), a, info
        old = getattr(self.engine, "_v221_h", None)
        if old is not None and old[0] == key:
            self.reuse["h_hits"] += 1
            return old[1]
        fit = self.fit("H", cfg)
        self.engine._v221_h = key, fit
        return fit

    def row(self, name, arm, cfg):
        if self.previous is None:
            # First row owns scope initialization, including the baseline.
            self.previous = Counter()
        else:
            # A generator consumer may have used the engine between yields.
            self.batch_start = self.batch_counts()
        if arm == "A":
            v, a, info = None, 0, {}
        elif arm == "H":
            v, a, info = self.source_control(cfg)
        elif arm in ("I", "J"):
            v, a, c = self.main
            info = dict(inherited="C")
            if not a:
                info["reason"] = c["reason"]
            elif arm == "I" or len(v) == 1:
                v = -v
                if arm == "J":
                    info["duplicate"] = "I"
            else:
                rng = _rng(self.seed, 5, *(g["gid"] for g in self.target))
                v = _random_plane(v, rng)
        else:
            v, a, info = self.fit(arm, cfg)
        if name == "C":
            self.main = v, a, info
            if self.P is not None:
                key = ("C", min(cfg["rank_cap"], self.P.shape[1]))
                solves = [self.direction((*key, rep, cfg["angle_cap_deg"], cfg["lambda"]), cfg)
                          for rep in (1, -1)]
                x, y = [s[0] for s in solves]
                info["single_masks"] = [s[2] for s in solves]
                info["direction_cos"] = _cos(x, y) if x is not None and y is not None else None
        deployed = a*v if a else None
        beta = float(norm(deployed)) if a else 0.
        if arm == "I" or info.get("duplicate"):
            beta = -beta
        _, candidate = self.forward(v)
        z, final = self.forward(deployed)
        self.charge_batches()
        diag = dict(info, basis=self.info, alpha=a, beta=beta, updated=bool(a),
                    displacement=float(np.sqrt(8)*abs(np.sin(beta/2))),
                    baseline=self.baseline, candidate=candidate, final=final,
                    incremental_cost=dict(self.cost-self.previous),
                    incremental_reuse=dict(self.reuse))
        self.reuse.clear()
        self.previous = self.cost.copy()
        return name, z, diag


def evaluate_checkpoint(engine, source_graphs, y, target_graphs, seed, plan, *,
                        core=False, grid=False, cv=False, h_cache=None, checkpoint_id=None):
    """Combine flags to reuse work. Names A..J, A_cv/C_cv, source and JSON are disjoint.

    Caller supplies the already selected checkpoint and owns source/epoch key
    prefixes. To share H across engine reloads, pass a private source-local dict
    and verified checkpoint digest. All reported angles use radians. Costs are incremental per yield.
    """
    y = np.asarray(y, float)
    if (not source_graphs or not target_graphs or y.shape != (len(source_graphs),)
            or not np.isin(y, (0, 1)).all() or plan["K"] != 0):
        raise ValueError("expected nonempty domains, binary source labels and K=0")
    if not (core or grid or cv):
        return
    run = _Scope(engine, source_graphs, y, target_graphs, seed, plan, core)
    if h_cache is not None and not checkpoint_id:
        raise ValueError("shared H requires a checkpoint digest")
    run.h_cache, run.checkpoint_id = h_cache, checkpoint_id
    defaults = plan["defaults"]
    if core:
        for arm in "ABCDEFGHIJ":
            yield run.row(arm, arm, defaults)
    if cv:
        for arm in "AC":
            yield run.row(arm + "_cv", arm, defaults)
    if grid:
        yield run.row("source", "A", defaults)
        for values in product(*(plan["grid"][k] for k in AXES)):
            cfg = dict(zip(AXES, values))
            yield run.row(grid_key(cfg), "C", cfg)


def fit_source_control(engine, source_graphs, y, seed, plan, checkpoint_id):
    """Return private JSON (H cache, costs) for a single source checkpoint.

    Keep within the source permission boundary. Bind to the source receipt.
    """
    y = np.asarray(y, float)
    if (not source_graphs or y.shape != (len(source_graphs),) or not checkpoint_id
            or not np.isin(y, (0, 1)).all() or plan["K"] != 0):
        raise ValueError("invalid H source or checkpoint")
    run = _Scope(engine, source_graphs, y, None, seed, plan, False)
    run.h_cache, run.checkpoint_id = {}, checkpoint_id
    run.source_control(plan["defaults"])
    run.charge_batches()
    return run.h_cache, dict(run.cost)
