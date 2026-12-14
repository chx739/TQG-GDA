"""One source state per checkpoint and one blind publication per task."""

import pickle, io
from common import (
    np,
    require,
    digest,
    sha,
    encode,
    read,
    publish,
    monotonic,
    unit,
    ARMS,
    PURE,
    KEYS,
    tensor_sha,
    error,
)
from geometry import modules, extract, scales
from transfer import build, context, neighbors, distance, history, absorption, fuse, expit
from model import fit, predict


class StateReader(pickle.Unpickler):
    def find_class(self, module, name):
        require(
            (module, name)
            in {
                ("types", "SimpleNamespace"),
                ("transport", "EdgeRows"),
                ("numpy", "dtype"),
                ("numpy", "ndarray"),
                ("numpy.core.multiarray", "_reconstruct"),
                ("numpy.core.numeric", "_frombuffer"),
                ("numpy.core.multiarray", "scalar"),
            },
            module + "." + name,
        )
        return super().find_class(module, name)


def pack_state(state):
    return pickle.dumps(state, protocol=5)


def load_state(path, expected):
    payload = path.read_bytes()
    require(sha(payload) == expected)
    return StateReader(io.BytesIO(payload)).load()


def fit_set(row, ctx, arms, y):
    weights, trace = {}, {}
    for arm in arms:
        weights[arm], trace[arm] = fit(row, ctx, arm, y)
        trace[arm]["hash"] = tensor_sha({arm: weights[arm]})
    return weights, trace


def simulate_votes(r, fixture, y):
    a = absorption(*r.A, y)
    r.h, r.z = a.h, a.z
    r.m = np.array(fixture["margin"]["C"])
    r.temp = r.m / 2
    r.d = 0.17
    c = expit(r.m)
    r.p = {
        "C": c,
        "OneHop": fuse(c, a.one_h, a.one_z),
        "Damp": fuse(c, a.h, a.z, 0.5),
        "Prior-D": expit(r.temp + r.d),
    }


def run(pool, i, s, t, src, tgt, y, device, synthetic, out, source_dir, pins, old):
    start = monotonic()
    nets = modules(i, s, src["ids"], device, synthetic)
    archive = monotonic() - start
    start = monotonic()
    g = extract(nets, src if t is None else tgt, device)
    forward = monotonic() - start
    name = f"{i}-M{s}" if t is None else unit(i, s, t)
    files = {}
    publication = 0.0

    def save(ext, b):
        nonlocal publication
        st = monotonic()
        files[name + ext] = publish(out / (name + ext), b)
        publication += monotonic() - st

    if t is None:
        sc = scales(g, nets[-1])
        ss = build(pool, g, sc)
        start = monotonic()
        ctx = context(ss.bank, g.ids, ss.pairs)
        omega_time = monotonic() - start
        weights, trace = fit_set(ss, ctx, PURE, y)
        # Timing is diagnostic only. Reused tensors have a stable byte identity.
        lp = ss.meta
        ss.meta = {}
        save(".state", pack_state((g, ss, sc, weights)))
        diag = dict(
            lp=lp,
            geometry=g.audit,
            scale=ss.scale.tolist(),
            scales=sc,
            missing_scale=sc[-1] is None,
            candidates=len(ss.i),
            positive=int((ss.geom[:, 0] > 0).sum()),
            hub=ctx[2],
        )
    else:
        start = monotonic()
        path = source_dir / f"{i}-M{s}.state"
        h, ss, sc, reused = load_state(path, pins[f"source{s}.{i}/" + path.name])
        require(h.ids == src["ids"] and (synthetic or sc == nets[-1]))
        r = None if synthetic else history(i, s, t, h.ids, g.ids)
        archive += monotonic() - start
        ts = build(pool, h, sc, ss, g, r)
        if synthetic:
            simulate_votes(ts.history, read(old), y)
        start = monotonic()
        bank = neighbors(g, g, distance(g, g, sc)) | neighbors(h, g, distance(h, g, sc))
        cs = context(bank, g.ids, ss.pairs)
        ct = context(bank, g.ids, ts.pairs)
        source_context = context(ts.bank, h.ids, ts.pairs)
        omega_time = monotonic() - start
        weights, trace = fit_set(ss, cs, ARMS[:2], y)
        weights.update(reused)
        pred, diag, pairs = predict(ss, ts, cs, ct, source_context, weights, y, g)
        pred.update(unit=name, source_ids=h.ids, weights={a: tensor_sha({a: v}) for a, v in weights.items()})
        validate(pred, name, h.ids, g.ids)
        save(".pred", encode(pred))
        save(".pairs", pack_state(pairs))
        save(".fit", encode({k: weights[k].tolist() for k in trace}))
        diag["source_context_hub"] = source_context[2]
    diag.update(
        name=name, trace=trace, forward=forward, archive=archive, omega=omega_time, publication=publication
    )
    save(".diag", encode(diag))
    return files, {name + "/" + a: v["hash"] for a, v in trace.items()}


def validate(row, name, src, tgt):
    require(
        row["unit"] == name
        and row["ids"] == tgt
        and row["source_ids"] == src
        and set(row["prob"]) == set(KEYS)
    )
    p = np.array(list(row["prob"].values()))
    require(p.shape == (15, len(tgt)) and ((p >= 0) & (p <= 1)).all())
    m, h = np.array(row["m"]), np.array(row["h"])
    require(m.shape == h.shape == (len(tgt),) and ((h >= 0) & (h < 0.9)).all() and np.isfinite(m).all())
    require((abs(m) <= h).tolist() == row["possible"])
    for k, v in row["graph"].items():
        delta = np.array(v["delta"])
        require((abs(delta) <= h + 1e-12).all())
        error(expit(m + delta), row["prob"][k], absolute=True)
