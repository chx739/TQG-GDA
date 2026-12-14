"""One source or target job. The V8 optimizer, context, and 15 predictions are unchanged."""

from registry import NCI, PREFIX, require, unit, encode, source_key
from common import publish, tensor_sha, blob, load, ARMS, PURE, clock
from engine import fit_set, validate, pack_state, load_state
from base import archive, build_source, source, pair
from geometry import extract, scales
from support import restore_support, fresh_support, fixture_archive
from transfer import build, context, neighbors, distance
from model import predict


def name_for(i, s, t):
    return f"{i}-{PREFIX}{s}" if t is None else unit(i, s, t)


def run(pool, i, s, t, src, tgt, y, device, synthetic, out, source_dir, pins):
    name = name_for(i, s, t)
    files = {}
    times = {}

    def save(ext, data):
        files[name + ext] = publish(out / (name + ext), data)

    start = clock(device)
    reuse = NCI and not synthetic
    if reuse:
        row = archive(source_key(i, s))
    elif t is None:
        row = build_source(src, y, i, s, device, synthetic)
        save(".base", blob(row))
        row = load(out / (name + ".base"))
    else:
        row = load(source_dir / (name_for(i, s, None) + ".base"))
    base = source(row, src, i, s, device)
    times["archive" if reuse else "base_source"] = clock(device) - start
    start = clock(device)
    g = extract(base.nets, src if t is None else tgt, device)
    times["forward"] = clock(device) - start
    if t is None:
        sc = scales(g, base.nets[-1])
        ss = build(pool, g, sc)
        start = clock(device)
        ctx = context(ss.bank, g.ids, ss.pairs)
        times["omega"] = clock(device) - start
        weights, trace = fit_set(ss, ctx, PURE, y)
        lp, ss.meta = ss.meta, {}
        start = clock(device)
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
            base=(
                "authenticated NCI1"
                if reuse
                else dict(
                    temperature=row["temperature"],
                    source_moments=None if NCI else row["backbone"]["moments"].tolist(),
                    epochs=len(row["diagnostics"]["U0"]),
                    folds=len(row["diagnostics"]["fold_fits"]),
                )
            ),
        )
    else:
        start = clock(device)
        path = source_dir / (name_for(i, s, None) + ".state")
        h, ss, sc, reused = load_state(path, pins[f"source{s}.{i}/" + path.name])
        require(h.ids == src["ids"] and sc == base.nets[-1])
        fwd = pair(base, src, tgt, y, i, s, t, synthetic)
        if reuse:
            r = restore_support(i, s, t, h, g, sc, base, fwd)
        else:
            r = fresh_support(pool, h, g, sc, fwd, y)
            if NCI:
                require(synthetic)
                record = fixture_archive(r, h, g, sc, base)
                restored = restore_support(i, s, t, h, g, sc, base, fwd, record)
                restored.audit.update(r.audit)
                r = restored
            save(
                ".base",
                blob(
                    dict(
                        seed=i,
                        source=s,
                        target=t,
                        source_ids=h.ids,
                        ids=g.ids,
                        states=fwd.weights,
                        margin=r.m.tolist(),
                        temp=r.temp.tolist(),
                        delta=r.d,
                        relation=g.margin.tolist(),
                        networks=[
                            [
                                dict(
                                    indptr=x.indptr.tolist(),
                                    indices=x.indices.tolist(),
                                    data=x.data.tolist(),
                                    shape=x.shape,
                                )
                                for x in blocks
                            ]
                            for blocks in (r.K, r.Q, r.A)
                        ],
                    )
                ),
            )
        times["pair"] = clock(device) - start
        ts = build(pool, h, sc, ss, g, r)
        start = clock(device)
        bank = neighbors(g, g, distance(g, g, sc)) | neighbors(h, g, distance(h, g, sc))
        cs = context(bank, g.ids, ss.pairs)
        ct = context(bank, g.ids, ts.pairs)
        source_context = context(ts.bank, h.ids, ts.pairs)
        times["omega"] = clock(device) - start
        weights, trace = fit_set(ss, cs, ARMS[:2], y)
        weights.update(reused)
        pred, diag, pairs = predict(ss, ts, cs, ct, source_context, weights, y, g)
        pred.update(
            unit=name, source_ids=h.ids, weights={a: tensor_sha({a: v}) for a, v in weights.items()}
        )
        validate(pred, name, h.ids, g.ids)
        start = clock(device)
        save(".pred", encode(pred))
        save(".pairs", pack_state(pairs))
        save(".fit", encode({k: weights[k].tolist() for k in trace}))
        diag["source_context_hub"] = source_context[2]
        diag["paired_schedule"] = {
            k: {a: b for a, b in v.items() if a != "loss"} for k, v in fwd.trace.items()
        }
    times["publication"] = clock(device) - start
    diag.update(name=name, trace=trace, **times)
    save(".diag", encode(diag))
    return files, {name + "/" + k: v["hash"] for k, v in trace.items()}
