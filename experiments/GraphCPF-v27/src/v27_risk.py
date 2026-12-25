"""V27 source-only risk estimation and target-label-free selection.

freeze_episode() prepares candidate families before hidden source supervision.
fit() returns only coefficients, a fixed source head, and aggregate diagnostics.
select() consumes one full-source model's outputs on one unlabeled target.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from v27_scan import EPS, W, changed, evaluate, prefix, ranking, ranks, scan_grid


BETA0 = np.array([.5, .5, 0., 0., 0.])
CAPS = (48, 96, 192)
POWERS = (.5, 1., 2.)
REPEATS = ("R0", "R1", "R2")
G_FITS = tuple(product((3, 5), CAPS, (0., .5, .9, 1.), (.0002, .002, .02),
                       (0., .4, 1.), POWERS))
F_FITS = tuple(product(CAPS, POWERS))
HEADS = ("F00", "F01", "R0.A04", "R0.A01")
S_KEYS = frozenset(f"S{i:03}" for i in range(243))
G_ALIAS = {13486: 1, 13485: 2, 12028: 4, 12027: 5, 14215: 10, 13477: 11}


def keys(source_key="S121"):
    if source_key not in S_KEYS:
        raise ValueError("unknown S row")
    out = []
    if source_key == "S121":
        out.extend(f"F{i:02}" for i in range(8))
        out.extend(f"{r}.A{i:02}" for r in REPEATS for i in range(1, 23))
        out.extend(f"{r}.G{i:05}" for r in REPEATS for i in range(17496))
        out.extend(f"F{i:03}" for i in range(243))
    return out + [f"{source_key}.{h}" for h in HEADS]


def aliases(source_key="S121"):
    if source_key != "S121":
        return {}
    out = {f"{r}.G{i:05}": f"{r}.A{a:02}" for r in REPEATS for i, a in G_ALIAS.items()}
    out.update(F121="F01", F120="F02")
    out.update({f"S121.{h}": h for h in HEADS})
    return out


@dataclass(frozen=True)
class Episode:
    scores: np.ndarray
    ranked: tuple
    g: np.ndarray
    o: np.ndarray
    raw: dict


def freeze_episode(features, full=True):
    """No class input. Materialize all orders and cuts before supervision."""
    scores = ranks([features[k] for k in ("p", "j", "m")], 15 if full else 7)
    ranked = tuple(map(ranking, scores))
    g, o = (np.array(features[k], dtype=np.float64, copy=True) for k in ("g", "o"))
    raw = {cap: float(features["r_raw"][cap]) for cap in (CAPS if full else (96,))}
    if (g.shape != o.shape or g.shape != scores[0].shape or
            not np.isfinite(g).all() or not np.all((0 <= o) & (o <= 1)) or
            not np.isfinite(list(raw.values())).all()):
        raise ValueError("invalid episode inputs")
    for a in (scores, g, o, *(v for rank in ranked for v in (rank.order, rank.cuts))):
        a.flags.writeable = False
    return Episode(scores, ranked, g, o, raw)


def _coverage(ep, power):
    return np.zeros_like(ep.o) if power is None else ep.o ** power


def _design(ep, o, scale=1.):
    return (1-o[:, None]) * np.column_stack((*ep.scores[1:4], scale*ep.g, o*ep.scores[0]))


def _moments(ep, t, cap=96, power=1., extended=False):
    """Point, decision, sample-space diagonal, 15-direction decision moments.

    g is unscaled here. Its exact linear rescaling is applied to the two axes
    of each quadratic form in _solve. No clipping of the linear predictor.
    """
    o = _coverage(ep, power)
    d = np.column_stack((_design(ep, o), t - o*np.clip(ep.raw[cap], -1., 1.)))
    n = len(d)
    d0 = ep.scores[0] >= 0
    original = d[d0].sum(axis=0)
    dec = np.zeros((6, 6))
    diag = np.zeros(n)
    wide = np.zeros_like(dec)
    for j, rank in enumerate(ep.ranked[:15 if extended else 7]):
        order, k = rank.order, rank.cuts
        m = changed(order, k, d0)
        w = 1. / (n * len(k) * np.maximum(1, m))
        prefix_d = np.vstack((np.zeros((1, 6)), d[order].cumsum(axis=0)))
        u = prefix_d[k] - original
        u[m == 0] = 0.
        term = u.T @ (w[:, None]*u)
        if j < 7:
            dec += term
            if extended:
                # At zero-based position i, a positive is removed for k<=i,
                # a negative is added for k>i. Sum only those cut weights.
                pos = np.searchsorted(k, np.arange(n), side="right")
                removed = np.r_[0., w.cumsum()][pos]
                added = np.r_[w[::-1].cumsum()[::-1], 0.][pos]
                diag[order] += np.where(d0[order], removed, added)
        if extended:
            wide += term
    return np.stack((d.T @ d / n, dec / 7, d.T @ (diag[:, None]*d) / 7, wide / 15))


def _effective_rank(a):
    eig = np.linalg.eigvalsh(a)
    positive = eig[eig > 0]
    if not len(positive):
        return 0.
    p = positive / positive.sum()
    return float(np.exp(-p @ np.log(p)))


def _solve(log, key, moments, alpha=.9, ridge=.002, scale=.4, component=1):
    factors = np.array([1., 1., 1., scale, 1., 1.])
    point, decision = moments[[0, component]] * np.outer(factors, factors)
    p = alpha*decision + (1-alpha)*point
    system = p[:5, :5] + ridge*np.eye(5)
    rhs = p[:5, 5] + ridge*BETA0
    beta = np.linalg.solve(system, rhs)
    if not np.isfinite(beta).all():
        raise ArithmeticError("nonfinite risk fit")
    v = np.r_[beta, -1.]
    log.append(dict(key=key, action_loss=float(v @ decision @ v),
                    point_loss=float(v @ point @ v), beta=beta.tolist(),
                    action_rank=_effective_rank(decision), point_rank=_effective_rank(point),
                    beta_distance=float(np.linalg.norm(beta-BETA0)),
                    residual=float(np.linalg.norm(system @ beta - rhs, ord=np.inf)),
                    condition=float(np.linalg.cond(system))))
    return beta


def _logistic(log, examples):
    """A20, split/direction/graph weights already normalized in examples."""
    x, offset, weight = [], [], []
    for ep, t, w in examples:
        x.append(-t[:, None]*_design(ep, ep.o, .4))
        offset.append(-t*ep.o*np.clip(ep.raw[96], -1., 1.))
        weight.append(np.full(len(t), w))
    x, offset, weight = map(np.concatenate, (x, offset, weight))

    def objective(beta):
        return weight @ np.logaddexp(0., x @ beta + offset) + .002*((beta-BETA0)**2).sum()

    beta = BETA0.copy()
    for step in range(101):
        p = np.exp(-np.logaddexp(0., -(x @ beta + offset)))
        grad = x.T @ (weight*p) + .004*(beta-BETA0)
        hess = x.T @ ((weight*p*(1-p))[:, None]*x) + .004*np.eye(5)
        residual = float(np.linalg.norm(grad, ord=np.inf))
        old = objective(beta)
        if residual <= 1e-8:
            log.append(dict(key="A20", beta=beta.tolist(), steps=step, residual=residual,
                            beta_distance=float(np.linalg.norm(beta-BETA0)),
                            condition=float(np.linalg.cond(hess)), objective=float(old)))
            return beta
        if step == 100:
            break
        direction = np.linalg.solve(hess, grad)
        for shrink in range(41):
            rate = .5**shrink
            proposal = beta - rate*direction
            if objective(proposal) <= old - 1e-4*rate*(grad @ direction):
                beta = proposal
                break
        else:
            raise ArithmeticError("A20 Armijo search failed")
    raise ArithmeticError("A20 did not converge")


def _source_head(pooled, orders, examples):
    # A22 selects one absolute threshold from hidden *source* graphs only.
    target = np.concatenate([w*t for _, t, w in examples])
    d0 = pooled[0] >= 0
    baseline = target[d0].sum()
    best, head, count = 0., (0, 0., 1), 0
    for ref, rank in enumerate(orders):
        k = rank.feasible()
        count += len(k)
        if k.size:
            gain = target[rank.order].cumsum()[k-1] - baseline
            gain[changed(rank.order, k, d0) == 0] = 0.
            i = gain.argmax()
            if gain[i] > best + EPS:
                best = gain[i]
                head = (ref, float(rank.threshold(pooled[ref], k[i])), 0)
    return head, dict(candidates=count, sort_count=len(orders),
                      source_gain=float(best), rank_ref=head[0],
                      threshold=head[1], fallback=head[2])


def _freeze_splits(splits, full):
    if len(splits) != 5 or any(len(pair) > 2 for pair in splits):
        raise ValueError("expected five bidirectional splits")
    out = []
    for pair in splits:
        entries = []
        for features, y in pair:
            ep = features if isinstance(features, Episode) else freeze_episode(features, full)
            if full and len(ep.ranked) != 15:
                raise ValueError("missing expanded random simulation directions")
            entries.append((ep, y))
        out.append(entries)
    return out


def _supervise(splits, diagnostics):
    examples = []
    valid = sum(bool(pair) for pair in splits)
    for index, pair in enumerate(splits):
        rows = []
        for ep, y in pair:
            y = np.asarray(y, dtype=np.float64)
            if y.shape != ep.o.shape or not np.isin(y, (0., 1.)).all():
                raise ValueError("invalid hidden source response")
            rows.append((ep, 2*y-1, 1./(valid*len(pair)*len(y))))
        examples.append(rows)
        diagnostics.append(dict(split=index, valid_directions=len(rows),
                                hidden_graphs=sum(len(ep.o) for ep, _, _ in rows),
                                candidates=sum(len(r.cuts) for ep, _, _ in rows
                                               for r in ep.ranked[:7]),
                                wide_candidates=sum(len(r.cuts) for ep, _, _ in rows
                                                    if len(ep.ranked) == 15 for r in ep.ranked),
                                sort_count=sum(len(ep.ranked) for ep, _, _ in rows)))
    return examples


def _per_split(rows, cap=96, power=1., extended=False):
    return [np.mean([_moments(ep, t, cap, power, extended) for ep, t, _ in pair], axis=0)
            if pair else None for pair in rows]


def _combine(parts):
    valid = [part for part in parts if part is not None]
    return np.mean(valid, axis=0) if len(valid) >= 3 else None


def fit(episodes, structured, full=True):
    """Single repeat. The supplied pairs are all from the current source."""
    random = _freeze_splits(episodes, full)
    structure = _freeze_splits(structured, False) if full and structured is not None else None
    enough = sum(map(bool, random)) >= 3
    if full and enough:
        pooled = np.hstack([ep.scores[:7] for pair in random for ep, _ in pair])
        orders = tuple(map(ranking, pooled))
    diagnostics = dict(random=[], structured=[], solves=[], A22=None)
    log = diagnostics["solves"]
    rows = _supervise(random, diagnostics["random"])
    bundle = dict(full=full, diagnostics=diagnostics, mix=None, point=None)
    if not full:
        if enough:
            p = _combine(_per_split(rows))
            bundle.update(mix=_solve(log, "A01", p), point=_solve(log, "A04", p, 0.))
        return bundle

    grid = np.zeros((len(G_FITS), 5))
    valid = np.zeros(len(G_FITS), dtype=bool)
    diagnostics["G"] = dict(fits=0, skipped=len(G_FITS), rule_reuses_per_target=0)
    bundle.update(grid=grid, valid=valid, diagonal=None, pure=None, nocover=None,
                  wide=None, structured=None, logistic=None, loo=None, head=None)
    if structure is not None:
        s_rows = _supervise(structure, diagnostics["structured"])
        p = _combine(_per_split(s_rows))
        if p is not None:
            bundle["structured"] = _solve(log, "A18", p)
    if not enough:
        return bundle

    archive = {}
    for cap, power in F_FITS:
        extended = (cap, power) == (96, 1.)
        parts = _per_split(rows, cap, power, extended)
        if extended:
            main_parts = [p for p in parts if p is not None]
        for b in (3, 5):
            archive[b, cap, power] = _combine(parts[:b])
    for i, (b, cap, alpha, ridge, scale, power) in enumerate(G_FITS):
        p = archive[b, cap, power]
        if p is not None:
            grid[i] = _solve(log, f"G{i*27:05}", p, alpha, ridge, scale)
            valid[i] = True
    # Count the 26 other G rule evaluations sharing each solved linear system.
    diagnostics["G"].update(fits=int(valid.sum()), skipped=int((~valid).sum()),
                            rule_reuses_per_target=26*int(valid.sum()))
    # The three main fits already exist in G. Only the sample-space diagonal,
    # no-coverage, wide, structural, logistic and leave-one-out require refits.
    p = archive[5, 96, 1.]
    for name, alpha in (("mix", .9), ("point", 0.), ("pure", 1.)):
        bundle[name] = grid[G_FITS.index((5, 96, alpha, .002, .4, 1.))]
    bundle["diagonal"] = _solve(log, "A07", p, component=2)
    bundle["wide"] = _solve(log, "A17", p, component=3)
    bundle["nocover"] = _solve(log, "A13", _combine(_per_split(rows, power=None)))
    examples = [example for pair in rows for example in pair]
    bundle["logistic"] = _logistic(log, examples)
    if len(main_parts) >= 4:
        bundle["loo"] = np.stack([_solve(log, f"A21.{i}", _combine(main_parts[:i]+main_parts[i+1:]))
                                  for i in range(len(main_parts))])
    bundle["head"], diagnostics["A22"] = _source_head(pooled, orders, examples)
    return bundle


FIELDS = dict(rank_ref=np.int16, threshold=np.float64, k=np.int32, fallback=np.uint8,
              estimated=bool, Ghat=np.float64, U=np.float64, E=np.float64, candidates=np.int32)


def _signal(ep, beta, o, r, scale=.4, logistic=False):
    """Identical operation order for single, leave-one-out and grid forecasts."""
    keep = 1.-o
    p, j, m = ep.scores[1:4]
    z = ((keep*p)*beta[..., 0, None] + (keep*j)*beta[..., 1, None]
         + (keep*m)*beta[..., 2, None] + (keep*(scale*ep.g))*beta[..., 3, None]
         + (keep*(o*ep.scores[0]))*beta[..., 4, None] + o*r)
    if not np.isfinite(z).all():
        raise ArithmeticError("nonfinite target risk signal")
    if logistic:
        return 2*np.exp(-np.logaddexp(0., -z)) - 1
    return np.clip(z, -1., 1.)


def _grid(ep, prior, bundles):
    # Concatenate all repeats and F, preserving their separate coefficient fits.
    beta = np.vstack([bundles[r]["grid"] for r in REPEATS] + [np.tile(BETA0, (len(F_FITS), 1))])
    valid = np.concatenate([bundles[r]["valid"] for r in REPEATS]
                           + [np.ones(len(F_FITS), dtype=bool)])
    axes = [(cap, scale, power) for _, cap, _, _, scale, power in G_FITS]*3
    axes.extend((cap, .4, power) for cap, power in F_FITS)
    coverage = np.stack([_coverage(ep, power) for power in POWERS])
    power_id = np.array([POWERS.index(power) for _, _, power in axes])
    scale = np.array([scale for _, scale, _ in axes])[:, None]
    raw = np.array([ep.raw[cap] for cap, _, _ in axes])[:, None]
    r = np.clip(raw, -1., 1.)
    rho = np.array([0., .5, 1.])
    deltas = np.clip((1-rho)*raw + rho*prior, -1., 1.) - r
    signals = _signal(ep, beta, coverage[power_id], r, scale)
    return scan_grid(ep.scores, ep.ranked, signals, coverage, power_id, deltas, valid)


class _Target:
    def __init__(self, features, source_key):
        self.full = source_key == "S121"
        self.ep = freeze_episode(features, self.full)
        self.d0 = self.ep.scores[0] >= 0
        self.k0 = int(self.d0.sum())
        self.r = float(np.clip(self.ep.raw[96], -1., 1.))
        self.prior = float(features["r_S"])
        self.shrunk = float(np.clip((self.ep.raw[96]+self.prior)*.5, -1., 1.))
        raw_gin = np.asarray(features["a"], dtype=np.float64)
        if (not -1 <= self.prior <= 1 or raw_gin.shape != self.d0.shape
                or not np.isfinite(raw_gin).all()):
            raise ValueError("invalid prior or neural head")
        self.scores = np.vstack((self.ep.scores, raw_gin))
        self.ranked = dict(enumerate(self.ep.ranked))
        if self.full:
            # Direct scores and constrained A16 rankings share the same s.
            self.scores = np.vstack((self.scores, np.tile(self.scores[0], (3, 1))))
        self.rows = {}
        self.diag = {}
        self.block = dict(source_key=source_key, scores=self.scores, keys=keys(source_key),
                          aliases=aliases(source_key), diag=self.diag, o=self.ep.o,
                          r_S=self.prior, r_raw=self.ep.raw)
        for name in ("events", "bf2"):
            self.block[name] = {cap: features[name][cap] for cap in self.ep.raw}

    def direct(self, key, ref=0, tau=0., fallback=0):
        # Includes all non-estimating controls and simulation-insufficiency cases.
        k = int((self.scores[ref] >= tau).sum())
        self.rows[key] = (ref, tau, k, fallback, False, 0., 0., 0., 0)

    def choose(self, key, beta, refs=tuple(range(7)), lock=False, o=None, r=None,
               r_sh=None, logistic=False):
        if beta is None:
            self.direct(key, fallback=2)
            return
        if o is None:
            o = self.ep.o
        r = self.r if r is None else r
        r_sh = self.shrunk if r_sh is None else r_sh
        s = _signal(self.ep, beta, o, r, logistic=logistic)
        if self.full:
            self.diag[key] = dict(s=s, o=o, r=r, r_sh=r_sh, refs=refs, lock=lock)
        selected, tau, k, gain, u, exposure, count = 0, 0., self.k0, 0., 0., 0., 0
        for ref in refs:
            rank = self.ranked[ref]
            cuts, g, utility, e = evaluate(rank, s, o, self.d0, r, r_sh, lock)
            count += len(cuts)
            if len(cuts):
                i = utility.argmax()
                if utility[i] > u + EPS:
                    selected, k, gain, u, exposure = ref, cuts[i], g[i], utility[i], e[i]
                    tau = float(rank.threshold(self.scores[ref], k))
        self.rows[key] = (selected, tau, k, int(u == 0.), True, gain, u, exposure, count)

    def core(self, bundles):
        self.direct("F00")
        self.choose("F01", BETA0)
        if not self.full:
            self.choose("R0.A04", bundles["R0"]["point"])
            self.choose("R0.A01", bundles["R0"]["mix"])
            return
        self.choose("F02", BETA0, refs=(0,))
        self.choose("F03", BETA0, lock=True)
        for i, ref in enumerate((15, 3, 2, 1), start=4):
            self.direct(f"F{i:02}", ref)
        shuffled = np.random.Generator(np.random.PCG64(27019)).permutation(self.ep.o)
        for i, rep in enumerate(REPEATS):
            bundle = bundles[rep]
            mix = bundle["mix"]
            a = rep + ".A"
            for j, beta in ((1, mix), (4, bundle["point"]), (7, bundle["diagonal"])):
                self.choose(a + f"{j:02}", beta)
                self.choose(a + f"{j+1:02}", beta, refs=(0,))
                self.choose(a + f"{j+2:02}", beta, lock=True)
            self.choose(a + "10", bundle["pure"])
            self.choose(a + "11", mix, r_sh=self.r)
            self.choose(a + "12", mix, r=self.prior, r_sh=self.prior)
            self.choose(a + "13", bundle["nocover"], o=np.zeros_like(self.ep.o))
            self.choose(a + "14", mix, o=np.ones_like(self.ep.o))
            ref = 16+i
            if mix is None:
                self.direct(a + "15", fallback=2)
            else:
                self.scores[ref] = self.diag[a + "01"]["s"]
                self.ranked[ref] = ranking(self.scores[ref])
                self.direct(a + "15", ref)
            self.choose(a + "16", mix, refs=(ref,))
            self.choose(a + "17", bundle["wide"], refs=tuple(range(15)))
            self.choose(a + "18", bundle["structured"])
            self.choose(a + "19", mix, o=shuffled)
            self.choose(a + "20", bundle["logistic"], logistic=True)
            self.choose(a + "21", bundle["loo"])
            if bundle["head"] is None:
                self.direct(a + "22", fallback=2)
            else:
                self.direct(a + "22", *bundle["head"])

    def finish(self, bundles):
        self.core(bundles)
        labels = self.block["keys"]
        ordered = [self.rows[key] for key in labels[:74]] if self.full else []
        grid = _grid(self.ep, self.prior, bundles) if self.full else None
        source = [self.rows[head] for head in HEADS]
        for i, (name, dtype) in enumerate(FIELDS.items()):
            out = np.empty(len(labels), dtype=dtype)
            if self.full:
                out[:74] = [row[i] for row in ordered]
                out[74:-4] = grid[name]
            out[-4:] = [row[i] for row in source]
            self.block[name] = out
        if self.full:
            # Cross-check the batched scan against all registered scalar aliases.
            indexes = {key: i for i, key in enumerate(labels) if key in self.block["aliases"]}
            core = {key: i for i, key in enumerate(labels[:74])}
            for alias, canonical in self.block["aliases"].items():
                i, j = indexes[alias], core[canonical]
                for name in FIELDS:
                    arr = self.block[name]
                    if arr[i] != arr[j]:
                        raise ArithmeticError(f"{alias} differs from {canonical} in {name}")
                    arr[i] = arr[j]  # canonicalize signed zeros as well
        return self.block


def select(features, bundles, source_key="S121"):
    """A single compact block in registered logical order, aliases included."""
    full = source_key == "S121"
    if set(bundles) != (set(REPEATS) if full else {"R0"}):
        raise ValueError("wrong simulation repeats")
    if any(b["full"] != full for b in bundles.values()):
        raise ValueError("wrong simulation scope")
    return _Target(features, source_key).finish(bundles)


def check_merge(block, merged):
    """Compare every distinct selected affine head against the explicit merge."""
    width = 15 if block["source_key"] == "S121" else 7
    merged = np.asarray(merged, dtype=np.float64)
    if merged.shape != block["scores"][:width].shape or not np.isfinite(merged).all():
        raise ValueError("invalid merged head scores")
    error = 0.
    for ref, values in enumerate(merged):
        tau = np.unique(block["threshold"][block["rank_ref"] == ref])
        for start in range(0, len(tau), 128):
            t = tau[start:start+128, None]
            actual = values-t
            expected = block["scores"][ref]-t
            if not np.isfinite(actual).all() or not np.array_equal(actual >= 0, expected >= 0):
                raise ArithmeticError("merged hard decision mismatch")
            error = max(error, float(np.abs(expected-actual).max()))
    return error
