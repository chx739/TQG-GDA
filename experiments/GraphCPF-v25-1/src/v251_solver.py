"""One source, one unlabeled target. Only two parameter states go to wrong-domain inference."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
import torch

import v251_gin as gin


HEAD, LAYERS, EPS = 385, 3, 1e-8
DIM = HEAD + LAYERS
HEAD_IDS = np.arange(HEAD)
BODY_IDS = np.arange(HEAD, DIM)
ALL_IDS = np.arange(DIM)


def _finite(*values):
    if not all(np.isfinite(x).all() for x in values):
        raise FloatingPointError("non-finite V25.1 computation")


def _spd(a, b, ledger, kind):
    # No jitter, fallback to a pseudo-inverse or numerical model selection.
    x = cho_solve(cho_factor(a, lower=True), b)
    _finite(x)
    ledger[kind] += 1
    ledger["cholesky"] += 1
    return x


def _source_coordinates(z, y):
    if y.shape != (len(z),) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("source requires both binary classes in graph order")
    counts = np.bincount(y.astype(int))
    w = 0.5 / counts[y.astype(int)]
    mu = w @ z
    scale = np.sqrt(w @ np.sum((z - mu) ** 2, axis=1))
    _finite(mu, scale)
    return w, mu, scale


def _augment(z, mu, scale):
    return np.column_stack(((z - mu) / scale, np.ones(len(z))))


def _refit(x, y, w, ref, ledger):
    return _spd(0.25 * (x.T @ (w[:, None] * x)) + ref * np.eye(HEAD),
                x.T @ (w * (y - 0.5)), ledger, "reference_solves")


@torch.no_grad()
def _write_head(model, beta, mu, scale):
    w = beta[:-1] / scale
    b = beta[-1] - mu @ w
    _finite(w, b)
    model.head.weight.copy_(torch.as_tensor(w[None, :]))
    model.head.bias.fill_(float(b))


def _curvature(phi, p):
    return phi.T @ ((p * (1 - p))[:, None] * phi) / len(phi)


@dataclass
class System:
    s: np.ndarray
    t: np.ndarray
    g: np.ndarray
    hs: np.ndarray
    ht: np.ndarray


def _system(s, t, y, ps, pt):
    g = s.T @ (y - ps) / len(s)
    hs, ht = _curvature(s, ps), _curvature(t, pt)
    _finite(g, hs, ht)
    return System(s, t, g, hs, ht)


def _residualize(sys, y, ps, pt, ledger):
    x, j = sys.s[:, :HEAD], sys.s[:, HEAD:]
    p = _spd(x.T @ x / len(x) + EPS * np.eye(HEAD),
             x.T @ j / len(x), ledger, "projection_solves")

    def residual(phi):
        a = phi.copy()
        a[:, HEAD:] -= phi[:, :HEAD] @ p
        return a

    return _system(residual(sys.s), residual(sys.t), y, ps, pt), p


def _block_target(ht):
    blocked = np.zeros_like(ht)
    blocked[:HEAD, :HEAD] = ht[:HEAD, :HEAD]
    blocked[BODY_IDS, BODY_IDS] = ht[BODY_IDS, BODY_IDS]
    return blocked


def _matrix(sys, eta, head, body):
    # Pure-source solutions have no dependence on any target statistic.
    h = sys.hs if eta == 0 else (1 - eta) * sys.hs + eta * sys.ht
    return h + np.diag([head] * HEAD + [body] * LAYERS)


def _restricted(a, g, ids, ledger):
    v = np.zeros(DIM)
    v[ids] = _spd(a[np.ix_(ids, ids)], g[ids], ledger, "update_solves")
    return v


def _line_step(a, g, direction):
    if not direction.any():
        return 0.0
    den = direction @ a @ direction
    _finite(den)
    if den <= 0:
        raise ValueError("nonpositive directional curvature")
    return (direction @ g) / den


def _bce(f, y):
    return np.mean(np.logaddexp(0.0, (1 - 2 * y) * f))


def _temperature(f, y, ledger):
    def criterion(k):
        ledger["temperature_candidates"] += 1
        return _bce(f / (2 ** (k / 8)), y), abs(k), k

    return 2 ** (min(range(-32, 33), key=criterion) / 8)


@dataclass
class Step:
    system: System
    v: np.ndarray
    eta: float
    head: float
    body: float
    ids: np.ndarray
    projection: np.ndarray = None
    tau: float = None

    def head_delta(self):
        u = self.v[:HEAD]
        return u if self.projection is None else u - self.projection @ self.v[HEAD:]


def _steps(sys, y, ps, pt, defaults, primary_ref, final, cells, ledger):
    eta, head, body = (defaults[k] for k in ("eta", "head", "body"))

    def update(weight, ids=ALL_IDS, h=head, b=body, system=sys):
        a = _matrix(system, weight, h, b)
        return Step(system, _restricted(a, system.g, ids, ledger), weight, h, b, ids)

    if primary_ref:
        source = update(0)
        yield "S03", source
        yield "S01", update(eta)
        yield "S05", update(eta, HEAD_IDS)
    if primary_ref and final:
        head_only = update(0, HEAD_IDS)
        yield "S12", head_only
        for key, base in (("S04", head_only), ("S13", source)):
            ledger["half_step_reuses"] += 1
            yield key, replace(base, v=base.v / 2, tau=0.5)
        tau = _line_step(_matrix(sys, eta, head, body), sys.g, source.v)
        ledger["line_steps"] += 1
        yield "S06", replace(source, v=tau * source.v, eta=eta, tau=tau)
        yield "S07", update(eta, BODY_IDS)
        for i, index in enumerate(BODY_IDS):
            yield f"S{8 + i:02d}", update(eta, np.append(HEAD_IDS, index))
        residual, p = _residualize(sys, y, ps, pt, ledger)
        yield "S11", replace(update(eta, system=residual), projection=p)
        yield "S14", update(eta, system=replace(sys, ht=_block_target(sys.ht)))
        yield "S15", update(0, np.array([HEAD - 1]))
    for key, weight, h, b in cells:
        yield key, update(weight, h=h, b=b)


def _grid(cfg, grid):
    axes = cfg["grid"]["axes"]
    fields = ("ref", "eta", "head", "body")
    points = list(product(*(axes[k] for k in fields)))
    if len(points) != 135 or len(grid) != len(points):
        raise ValueError("incomplete grid")
    aliases = cfg["grid"]["aliases"]
    defaults = cfg["defaults"]
    groups = {r: [] for r in axes["ref"]}
    for i, (row, point) in enumerate(zip(grid, points)):
        key, alias = row["grid_id"], row["alias"] or ""
        if (key != f"G{i:03d}" or tuple(float(row[k]) for k in fields) != point
                or alias != aliases.get(key, "")):
            raise ValueError("grid order, coordinates or alias mismatch")
        ref, eta, head, body = point
        if alias:
            expected = dict(defaults, eta={"S01": defaults["eta"], "S03": 0}[alias])
            if point != tuple(expected[k] for k in fields):
                raise ValueError("inconsistent reused arm")
        else:
            groups[ref].append((key, eta, head, body))
    return groups


def _health(source, target, y, sizes):
    z, f = target
    p10, p50, p90 = np.quantile(f, (0.1, 0.5, 0.9))
    size = np.log(sizes)
    size -= size.mean()
    centered = f - f.mean()
    den = np.linalg.norm(centered) * np.linalg.norm(size)
    unit = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    n = len(z)
    pairs = (np.sum(unit.sum(axis=0) ** 2) - np.sum(unit ** 2))
    return dict(source_bce=_bce(source[1], y), p10=p10, p50=p50, p90=p90,
                std=f.std(), pred_pos_rate=np.mean(f >= 0),
                log_size_corr=centered @ size / den if den else None,
                mean_cosine=pairs / (n * (n - 1)) if n > 1 else None)


def _change(f, delta):
    return np.mean(np.logaddexp(0, f + delta) - np.logaddexp(0, f) - expit(f) * delta)


def _diagnose(before, after, y, sizes, meta, step, movement, temp):
    s, t = before
    ds, dt = after[0][1] - s[1], after[1][1] - t[1]
    row = dict(meta, temperature=temp, rel_body_movement=movement,
               source_B=np.mean((y - expit(s[1])) * ds),
               source_C=_change(s[1], ds), target_C=_change(t[1], dt),
               target_flip_rate=np.mean((t[1] >= 0) != (after[1][1] >= 0)),
               target_body_grad_norm=0, alpha1=None, alpha2=None, alpha3=None,
               eta=None, head=None, body=None, tau=None, update_dim=0,
               projection_residual_ratio=None, linearization_mae=None,
               source_linearization_mae=None, head_delta_norm=None,
               g_dot_v=None, source_cost=None, target_cost=None, damping_cost=None)
    for prefix, pair in (("before_", before), ("after_", after)):
        row.update({prefix + k: x for k, x in _health(*pair, y, sizes).items()})
    if step is not None:
        v, sys = step.v, step.system
        alpha = v[HEAD:]
        # Gradient in the normalized layer coordinates of the active subproblem.
        active = step.ids[step.ids >= HEAD]
        ht_v = sys.ht @ v
        row.update(eta=step.eta, head=step.head, body=step.body, tau=step.tau,
                   update_dim=len(step.ids), alpha1=alpha[0], alpha2=alpha[1], alpha3=alpha[2],
                   head_delta_norm=np.linalg.norm(step.head_delta()),
                   g_dot_v=sys.g @ v, source_cost=0.5 * (v @ sys.hs @ v),
                   target_cost=0.5 * (v @ ht_v),
                   damping_cost=0.5 * (step.head * np.sum(v[:HEAD] ** 2)
                                       + step.body * np.sum(alpha ** 2)),
                   target_body_grad_norm=step.eta * np.linalg.norm(ht_v[active]),
                   linearization_mae=np.mean(np.abs(dt - sys.t @ v)),
                   source_linearization_mae=np.mean(np.abs(ds - sys.s @ v)))
        if step.projection is not None:
            residual = sys.s[:, HEAD:]
            j = residual + sys.s[:, :HEAD] @ step.projection
            norm = np.linalg.norm(j)
            row["projection_residual_ratio"] = np.linalg.norm(residual) / norm if norm else None
    _finite([x for x in row.values() if x is not None])
    return {k: None if x is None else float(x) for k, x in row.items()}


def _body_vector(model):
    return torch.nn.utils.parameters_to_vector(model.layers.parameters()).detach().double()


def _evaluate(model, data):
    z, f = gin.evaluate(model, data)
    if z.shape != (len(data.sizes), HEAD - 1) or f.shape != (len(z),):
        raise ValueError("invalid GIN output dimensions")
    _finite(z, f)
    return z, f


def solve(ck, graphs, y, target, device, cfg, grid):
    """Run all physical arms. Forward counts are whole-domain evaluations, excluding AD."""
    groups = _grid(cfg, grid)
    defaults = cfg["defaults"]
    y = np.asarray(y, dtype=np.float64)
    src = gin.make_graphs(graphs, ck["stat"], device)
    dst = gin.make_graphs(target, ck["stat"], device)
    pred, diag, exports = {}, {}, {}
    ledger = Counter(dict.fromkeys((
        "reference_solves", "projection_solves", "update_solves", "cholesky",
        "line_steps", "temperature_candidates", "half_step_reuses", "degenerate_tags",
        "fallback_predictions", "gradient_sets", "jvp_domains", "domain_forwards",
        "writeback_forwards", "eval_batches", "gradient_batches", "jvp_batches",
        "grid_solves", "physical_predictions", "failures"), 0))

    def evaluate_pair(model, writeback=False):
        pair = _evaluate(model, src), _evaluate(model, dst)
        ledger["domain_forwards"] += 2
        ledger["eval_batches"] += len(src.blocks) + len(dst.blocks)
        ledger["writeback_forwards"] += 2 * int(writeback)
        return pair

    def record(key, model, before, after, meta, step=None, movement=0.0, temp=None):
        if key in pred:
            raise ValueError("duplicate prediction")
        pred[key] = after[1][1].copy()
        diag[key] = _diagnose(before, after, y, dst.sizes, meta, step, movement, temp)
        ledger["physical_predictions"] += 1
        if key in cfg["wrong"]:
            exports[key] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for tag in ("A75", *cfg["prefixes"]):
        final = tag == "A75"
        prefix = "" if final else tag + "_"
        ref_model = gin.load_model(ck, tag, device).eval()
        raw = evaluate_pair(ref_model)
        zs, zt = raw[0][0], raw[1][0]
        w, mu, scale = _source_coordinates(zs, y)
        params = sum(p.numel() for p in ref_model.parameters())
        small = scale < EPS
        ledger["degenerate_tags"] += int(small)
        if not small:
            xs, xt = _augment(zs, mu, scale), _augment(zt, mu, scale)
        for ref in (groups if final else (defaults["ref"],)):
            primary_ref = ref == defaults["ref"]
            cells = groups[ref] if final else []
            meta = dict(ref=ref, scale=scale, degenerate=int(small),
                        model_parameters=params, active_parameters=params - ref_model.token.embedding_dim,
                        body_parameters=sum(p.numel() for p in ref_model.layers.parameters()),
                        views=1, layers=LAYERS, width=128, c1=None, c2=None, c3=None,
                        source_jvp_coverage=None, target_jvp_coverage=None,
                        original_source_bce=_bce(raw[0][1], y))
            if small:
                keys = list(cfg["arms"] if final else cfg["early"]) if primary_ref else []
                keys.extend(cell[0] for cell in cells)
                for key in keys:
                    record(prefix + key, ref_model, raw, raw, meta)
                    ledger["fallback_predictions"] += int(key != "S02")
                continue

            beta = _refit(xs, y, w, ref, ledger)
            _write_head(ref_model, beta, mu, scale)
            before = evaluate_pair(ref_model)
            ps, pt = expit(before[0][1]), expit(before[1][1])
            dirs = gin.directions(ref_model, src, y)
            ledger["gradient_sets"] += 1
            ledger["gradient_batches"] += len(src.blocks)
            js, jt = gin.jvp(ref_model, src, dirs), gin.jvp(ref_model, dst, dirs)
            ledger["jvp_domains"] += 2
            ledger["jvp_batches"] += len(src.blocks) + len(dst.blocks)
            _finite(js, jt)
            c = np.maximum(EPS, np.sqrt(np.mean(js ** 2, axis=0)))
            meta.update(c1=c[0], c2=c[1], c3=c[2],
                        source_jvp_coverage=np.mean(np.abs(js) > 0),
                        target_jvp_coverage=np.mean(np.abs(jt) > 0))
            sys = _system(np.column_stack((xs, js / c)), np.column_stack((xt, jt / c)),
                          y, ps, pt)
            if primary_ref:
                record(prefix + "S00", ref_model, before, before, meta)
                record(prefix + "S02", ref_model, before, raw, meta)
                if final:
                    temp = _temperature(before[0][1], y, ledger)
                    scaled = tuple((z, f / temp) for z, f in before)
                    record("S16", ref_model, before, scaled, meta, temp=temp)

            model = deepcopy(ref_model)
            base = _body_vector(ref_model)
            norm = base.norm().clamp_min(EPS)
            steps = _steps(sys, y, ps, pt, defaults, primary_ref, final, cells, ledger)
            for key, step in steps:
                # Every arm starts at exactly the same reference for its tag and ref.
                model.layers.load_state_dict(ref_model.layers.state_dict())
                _write_head(model, beta + step.head_delta(), mu, scale)
                gin.move(model, dirs, step.v[HEAD:] / c)
                movement = float((_body_vector(model) - base).norm() / norm)
                after = evaluate_pair(model, writeback=True)
                ledger["grid_solves"] += int(key.startswith("G"))
                record(prefix + key, model, before, after, meta, step, movement)

    ledger["grid_alias_reuses"] = len(cfg["grid"]["aliases"])
    if (len(pred) != cfg["physical_keys"] or set(exports) != {"S01", "O25_S01"}
            or set(pred) != set(diag)):
        raise ValueError("incomplete blind outputs")
    return pred, diag, dict(ledger), exports


def infer_export(ck, target, device, exports):
    """Apply immutable wrong-domain deployment states to this target only."""
    if set(exports) != {"S01", "O25_S01"}:
        raise ValueError("unexpected wrong-domain state keys")
    data = gin.make_graphs(target, ck["stat"], device)
    result = {}
    for key, tag in (("S01", "A75"), ("O25_S01", "O25")):
        state = {"stat": ck["stat"], "states": {tag: exports[key]}}
        result[key] = _evaluate(gin.load_model(state, tag, device).eval(), data)[1]
    return result
