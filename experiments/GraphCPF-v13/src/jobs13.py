"""Role bodies. Paths are opened only after the broker installs a per-job ruleset."""

from runtime13 import REPO, np, require, sha, monotonic

D, I = range(4), range(3)


def ids(gs):
    return np.array([g["id"] for g in gs], dtype=np.int64)


def take(gs, index):
    return [gs[j] for j in index]


def fitsets(cfg, r, gs, nested):
    import search13

    base = take(gs, search13.holdout(gs)[0]) if nested else gs
    splits = search13.episodes(base, cfg["tracks"][r]["host"]["layers"])
    return base, [take(base, a) for a, _ in splits] + ([base] if nested else [])


def labels(pair, gs):
    index, y = pair
    require(
        np.array_equal(ids(gs), index) and len(y) == len(gs) and np.isin(y, [0, 1]).all(), "label order"
    )
    return y


def graphs(j, r):
    import inputs13 as inp

    cfg = j.cfg
    all_graphs = None if j.smoke else inp.load_graphs(cfg, r, j.raw)
    for s in D:
        index = inp.domain_ids(cfg, REPO, s, smoke=j.smoke)
        gs = inp.fixture(cfg, r, s) if j.smoke else take(all_graphs, index)
        require(np.array_equal(ids(gs), index), "graph order")
        j.save(str(s), gs)


def topology(j, r):
    import ops13

    gs = [g for s in D for g in j.load(f"graphs{r}/{s}")]
    depth = j.cfg["tracks"][r]["host"]["layers"]
    a = ops13.topology(gs, depth)
    val = [
        round(100 * float(np.mean(np.asarray(a["cos2_" + k])[np.array(a["valid_" + k], bool)])), 2)
        for k in "RD"
    ]
    val.append(int(np.sum(a["covered"])))
    expected = {
        ("NCI1", 2): [94.41, 95.97, 2],
        ("NCI1", 3): [97.12, 90.0, 2],
        ("PROTEINS", 3): [98.07, 82.37, 134],
        ("Mutagenicity", 3): [94.50, 84.09, 43],
    }
    require(val == expected[j.cfg["dataset"], depth], val)
    if j.cfg["dataset"] == "PROTEINS":
        require(sum(a["covered"][-279:]) == 132)
    j.times["topology"] = val


def prepare(j, s):
    import inputs13 as inp

    index = inp.domain_ids(j.cfg, REPO, s, smoke=j.smoke)
    y = np.arange(len(index)) % 2 if j.smoke else inp.source_labels(j.cfg, REPO, j.raw, s, index)
    require(len(np.unique(y)) == 2, "single class source")
    j.save("labels", (index, y))
    j.times["ids"] = sha(index.tobytes())


def split(j, r, s, phase):
    import search13

    gs = j.load(f"graphs{r}/{s}")
    y = labels(j.load(f"prepare{s}/labels"), gs)
    index = dict(zip(ids(gs), y))

    def shard(key, subset):
        j.save("graphs" + key, subset)
        j.save(key, (ids(subset), np.array([index[k] for k in ids(subset)])))

    nested = phase == "inner"
    base, sets = fitsets(j.cfg, r, gs, nested)
    for e, subset in enumerate(sets):
        shard(str(e), subset)
    if nested:
        _, lo, hi = search13.holdout(gs)
        shard("low", take(gs, lo))
        shard("high", take(gs, hi))
    else:
        import answers13

        j.save("rules", answers13.fit_answers(j.cfg, r, gs, y))


def inference_models(models):
    return [
        {k: x[k] for k in ("dataset", "track", "seed", "s", "continuous", "scales", "final")}
        | {"head": {"theta": x["head"]["theta"]}}
        for x in models
    ]


def historical(j, r, s, i):
    import history13

    gs = j.load(f"graphs{r}/{s}")
    if j.smoke:
        import host13

        y = labels(j.load(f"prepare{s}/labels"), gs)
        models = [
            host13.fit(j.cfg, r, gs, y, s, seed, None, device=j.device, epochs=2)
            for seed in [i, *range(1001 + 100 * i, 1036 + 100 * i)]
        ]
    else:
        models = history13.replay(j.cfg, r, REPO, s, i, gs)
    require(len(models) == 36)
    j.times["replayed"] = len(models)
    j.save("record", [dict(diag=x["diag"], digest=x.get("member_sha256")) for x in models])
    models = inference_models(models)
    j.save("models", models)
    j.save("first4", models[:4])


def train(j, r, s, phase, e, seed=None):
    import host13

    nested = phase == "inner"
    subset = j.load(f"split{phase}{r}{s}/graphs{e}")
    y = labels(j.load(f"split{phase}{r}{s}/{e}"), subset)
    for i in I if seed is None else [seed]:
        states = []
        if len(np.unique(y)) == 2:
            for m in range(4):
                init, batch = host13.teacher_seeds(
                    j.cfg, s, i, e, m, 13004 if e == 8 else 13003 if nested else 13002
                )
                timing = {}
                states.append(
                    host13.fit(
                        j.cfg,
                        r,
                        subset,
                        y,
                        s,
                        init,
                        batch,
                        device=j.device,
                        epochs=j.epochs,
                        timings=timing,
                    )
                )
                j.times[f"{i}-{m}"] = timing
        j.save(f"{i}-record", [x["diag"] for x in states])
        j.save(str(i), inference_models(states))


def control(j, r, s, phase, i):
    import policy13

    nested = phase == "inner"
    base = j.load(f"splitinner{r}{s}/graphs8" if nested else f"graphs{r}/{s}")
    y = labels(j.load(f"splitinner{r}{s}/8" if nested else f"prepare{s}/labels"), base)
    teachers = {e: a for e in range(8) if (a := j.load(f"train{phase}{r}{s}{e}/{i}"))}
    models = j.load(f"traininner{r}{s}8{i}/{i}" if nested else f"history{r}{s}{i}/first4")
    state = policy13.fit(
        j.cfg,
        j.plan,
        r,
        s,
        i,
        base,
        y,
        teachers,
        models[:4],
        nested=nested,
        device=j.device,
        steps=j.steps,
        timing=j.times,
    )
    if state["available"]:
        numerics = state["training"]["numerics"]
        require(numerics["probability_max"] < 1e-4, "frozen prefix tolerance")
        j.times["numerics"] = numerics
    j.save("state", state)
    j.save("inference", policy13.inference_state(state))
    if not nested:
        j.save("wrong", policy13.inference_state(state, wrong_only=True))
        j.save("diagnostics", {key: state[key] for key in ("training", "query")})


def validation(j, r, s, i):
    import policy13

    low, high = [j.load(f"splitinner{r}{s}/graphs{side}") for side in ("low", "high")]
    state = j.load(f"controlinner{r}{s}{i}/inference")
    models = j.load(f"traininner{r}{s}8{i}/{i}")
    pred = policy13.validate(state, models, low, high)
    j.save("pred", pred)
    j.save("diagnostics", pred["validation"])


def select(j, r, s, commitments):
    import search13

    low, high = [j.load(f"splitinner{r}{s}/{side}") for side in ("low", "high")]
    predictions = [j.load(f"validate{r}{s}{i}/pred") for i in I]
    lock = search13.select(
        j.cfg,
        j.plan,
        r,
        s,
        predictions,
        low[1],
        high[1],
        dict(commitments, low=low[0].tolist(), high=high[0].tolist()),
    )
    require(lock["selected"] in j.plan["search"]["candidates"])
    j.save("search_lock.json", lock)
    j.save("choice", lock["selected"])


def blind(j, r, s, t, i):
    import policy13, answers13

    start = monotonic()
    gs = j.load(f"graphs{r}/{t}")
    state = j.load(f"controlfinal{r}{s}{i}/inference")
    models = j.load(f"history{r}{s}{i}/models")
    selected = j.load(f"lock{r}{s}/choice")
    rules = j.load(f"splitfinal{r}{s}/rules")
    j.times["load"] = monotonic() - start
    delta = answers13.answer_delta(j.cfg, r, rules, gs)
    out = policy13.blind(state, j.plan, t, gs, models, delta, selected, timing=j.times)
    j.save("main", out)
    j.save("g", np.asarray(out["diag"]["g"]))
    if not j.smoke or (s, t, i) == (0, 1, 0):
        import probe13

        j.times["deployment"] = probe13.benchmark(
            state, t, gs, models, selected, repeats=5, scores=out["scores"], timing=j.times
        )
        j.times["graphs"] = len(gs)


def wrong(j, r, s, t, i):
    import policy13

    gs = j.load(f"graphs{r}/{t}")
    state = j.load(f"controlfinal{r}{s}{i}/wrong")
    models = j.load(f"history{r}{s}{i}/first4")
    results = []
    for d in D:
        if d in (s, t):
            continue
        g = j.load(f"blind{r}{s}{d}{i}/g")
        require(g.shape == (2, 5) and np.isfinite(g).all())
        results.append(policy13.wrong(state, t, gs, models[:4], d, g))
    j.save("wrong", results)


def unit(j, r, s, t, i):
    gs = j.load(f"graphs{r}/{t}")
    data = j.load(f"blind{r}{s}{t}{i}/main")
    scores = data["scores"]
    require(len(scores) == 68)
    data["diag"]["wrong"] = {}
    data["diag"].update(j.load(f"controlfinal{r}{s}{i}/diagnostics"))
    data["diag"]["validation"] = j.load(f"validate{r}{s}{i}/diagnostics")
    ds = [d for d in D if d not in (s, t)]
    for k, a in enumerate(j.load(f"wrong{r}{s}{t}{i}/wrong")):
        key = a["key"]
        require(key == f"Wrong{k+1}" and a["donor"] == ds[k])
        scores[key] = a["score"]
        data["diag"]["wrong"][key] = dict(coef=a["coef"], donor=a["donor"])
    require(set(scores) == set(j.plan["keys_per_track"]) and len(scores) == 70)
    for x in scores.values():
        a = np.asarray(x)
        require(a.shape == (len(gs),) and a.dtype == np.float64 and np.isfinite(a).all(), "bad scores")
    selected = j.load(f"lock{r}{s}/choice")
    require(np.array_equal(scores["Tuned"], scores["Full" if selected == "H09" else selected]))
    edges = np.array([g["edge_index"].shape[1] // 2 for g in gs])
    j.save("unit", dict(ids=ids(gs), edges=edges, data=data))
