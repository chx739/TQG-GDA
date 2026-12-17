"""One role per call. File permissions and provenance are assigned by flow12."""

from assets12 import *
from statistics import median


def models(m):
    return ["strong", *[f"aux{j}" for j in range(m)], *[f"ensemble{j}" for j in range(m)]]


def bank(g, y, s, clock):
    import source12 as source

    b = source.prepare(C, g, y, s, timings=clock)
    b["rhoS"] = b["B"].T @ b.pop("b_star")
    require(0 <= len(b["families"]) <= 36)
    return b


def fit(g, y, b, s, i, k, device, epochs, clock):
    import source12 as source

    m = len(b["families"])
    seed = i
    if k.startswith("aux"):
        y = (b["B"][:, int(k[3:])] > 0).astype(np.int64)
    elif k.startswith("ensemble"):
        seed = 1001 + 100 * i + int(k[8:])
    state = source.fit(C, g, y, s, seed, device, epochs=epochs, timings=clock)
    if not b["single_class"]:
        require(state["diag"]["updates"] == epochs * ((len(g) + 63) // 64), "source updates")
    return state


def split_training(a, p0, b, common):
    f = b["families"]
    select = f <= 10
    return dict(
        common,
        A=a[:, select].copy(),
        P0=p0[:, select].copy(),
        B=b["B"][:, select].copy(),
        families=f[select].copy(),
    )


def predict(g, b, states, clock):
    import source12 as source
    import stats12

    families = np.asarray(b["families"])
    m = len(families)
    p, x = source.predict(C, states["strong"], g)
    a = source.labels(b, g)
    stat = source.static(b, g)
    ps = [p]
    aux = []
    source_aux = []
    for j in range(m):
        st = states[f"aux{j}"]
        ps.append(source.predict(C, states[f"ensemble{j}"], g)[0])
        aux.append(source.predict(C, st, g)[0])
        source_aux.append(
            dict(st["diag"]["source_metrics"], family=int(families[j]), b=float(b["b"][j]))
        )
    p0 = np.column_stack(aux) if m else np.empty((len(g), 0))
    require(a.shape == p0.shape == (len(g), m))
    stat.update(
        Strong=p,
        WL_Fusion=(stat["WL"] + p) / 2,
        Descriptor_Fusion=(stat["Descriptor_LR"] + p) / 2,
        Ensemble=np.mean(ps, axis=0),
    )
    common = dict(vS=source.vS(b, g), cont=b["continuous"])
    data = dict(
        common,
        A=a,
        P0=p0,
        p=p,
        B=b["B"],
        W=b["W"],
        w_star=b["w_star"],
        a_bar=b["a_bar"],
        families=families,
        ell=np.log1p(edges(g)),
        pca=source.pca(states["strong"], x),
        single_class=b["single_class"],
    )
    h = families >= 11
    # Copy each slice. A torch/numpy view must never serialize a full hidden backing store.
    train = split_training(a, p0, b, common)
    target_aux = stats12.auxiliary(a, p0, families, b["b"])
    main = dict(
        data=data,
        static=stat,
        detail=dict(E=a - p0, rhoS=b["rhoS"], w_star=b["w_star"], families=families, b=b["b"]),
        source_diag=b["diag"],
        blind_diag=dict(source_aux=source_aux, target_aux=target_aux),
    )
    return dict(
        main=main,
        train=train,
        held_source=(b["B"][:, h].copy(), families[h].copy()),
        held_target=(a[:, h].copy(), p0[:, h].copy()),
        base=(p, common["vS"]),
    )


def adapt(g, s, i, main, device, steps, clock):
    import transfer12 as transfer

    start = monotonic()
    out = transfer.adapt(C, g, s, i, main.pop("data"), device, steps=steps)
    clock["adapt"] = monotonic() - start
    scores = main.pop("static")
    scores.update(out["scores"])
    main["detail"].update(out["detail"])
    main["blind_diag"].update(transfer=out["diag"], steps=steps, epochs=2 if steps == 2 else 200)
    return dict(main, ids=np.array([x["id"] for x in g]), edges=edges(g), scores=scores), out["donor"]


def wrong(g, base, donor, device):
    import transfer12

    return transfer12.wrong(C, g, *base, donor, device), donor is None or len(g) < 2


def deploy(g, strong, base, donor, device, clock):
    import source12

    times = []
    for _ in range(6):
        start = monotonic()
        p = source12.predict(C, strong, g)[0]
        require(p.tobytes() == base[0].tobytes(), "Strong replay")
        score = wrong(g, (p, base[1]), donor, device)[0]
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(monotonic() - start)
    clock["deployment_median"] = median(times[1:])
    return score


def validate(row, i, s, t, roster, e):
    require((row["seed"], row["s"], row["t"]) == (i, s, t) and s != t, "unit identity")
    require(np.array_equal(row["ids"], roster) and np.array_equal(row["edges"], e), "roster")
    require(set(row["scores"]) == set(C["keys"]), "keys")
    for v in row["scores"].values():
        require(v.dtype == np.float64 and v.shape == (len(e),) and np.isfinite(v).all(), "scores")


def merge(i, s, t, row, holdout, wrongs, replay, smoke):
    import stats12

    require(replay.tobytes() == row["scores"]["Full"].tobytes(), "deployment")
    diag = row["blind_diag"]
    diag["wrong_fallback"] = {}
    for j, (score, fallback) in enumerate(wrongs, 1):
        key = f"Wrong{j}"
        row["scores"][key] = score
        diag["wrong_fallback"][key] = fallback
    diag["scores"] = stats12.score_diagnostics(row["scores"])
    row.update(seed=i, s=s, t=t, holdout=holdout)
    if smoke:
        require(holdout["n_families"] == 2 and not diag["transfer"]["fallback"], "fixture coverage")
    return row
