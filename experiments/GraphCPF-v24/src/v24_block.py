"""One isolated source / destination / seed. No target categories enter this module."""
import gzip
import itertools
import json
import time

import numpy as np

from v24_design import encode, keys, need


def _tree(obj, store):
    if isinstance(obj, np.ndarray):
        need(obj.dtype.kind in "buif" and np.isfinite(obj).all(), "invalid diagnostic array")
        return {"@array": store(obj)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        need("@array" not in obj and len(set(map(str, obj))) == len(obj), "ambiguous keys")
        return {str(k): _tree(v, store) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_tree(v, store) for v in obj]
    return obj


def save_block(file, block):
    """JSON descriptors + raw numeric NPY frames. Avoid pickle and repeated response matrices."""
    seen, arrays = {}, []

    def store(a):
        if id(a) not in seen:
            seen[id(a)] = len(arrays)
            arrays.append(a)
        return seen[id(a)]

    tree = _tree(block, store)
    with file.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=2) as f:
        f.write(encode([len(arrays), tree]) + b"\n")
        for a in arrays:
            np.lib.format.write_array(f, a, allow_pickle=False)


def load_block(file):
    with gzip.open(file, "rb") as f:
        n, tree = json.loads(f.readline())
        arrays = [np.lib.format.read_array(f, allow_pickle=False) for _ in range(n)]
        need(not f.read(1), "unexpected frames")

    def expand(o):
        if isinstance(o, dict):
            if set(o) == {"@array"}:
                return arrays[o["@array"]]
            return {k: expand(v) for k, v in o.items()}
        if isinstance(o, list):
            return [expand(v) for v in o]
        return o

    return expand(tree)


def endpoints(main, seed):
    """Use S01's proposing folds, not all teachers, for the matched-mask control."""
    w, t = main["w"], main["t"]
    base = np.stack([f["logits"][:, 0] for f in main["folds"]]).astype(np.float64)
    proposal = np.stack([f["proposal"] for f in main["folds"]]).astype(bool)
    masked = np.where(w > 0, (proposal * base).sum(0) / np.maximum(1, proposal.sum(0)), 0.)
    rng = np.random.Generator(np.random.PCG64([seed, 24, 6, 0]))
    perm = rng.permutation(len(w))
    while len(w) > 1 and np.any(perm == np.arange(len(w))):
        perm = rng.permutation(len(w))
    return {
        "S04": dict(w=w, t=masked),
        "S05": dict(w=np.ones_like(w), t=base.mean(0)),
        "S06": dict(w=w[perm], t=t[perm]),
        "S10": dict(w=w, t=np.where(w > 0, np.where(t >= 0, 1., -1.), 0.))
    }


def validate_policy(policy, n):
    active, values = [], []
    need(len(policy["folds"]) == 2, "teacher folds")
    for f in policy["folds"]:
        z, pick, group = f["logits"], f["selected"], f["group"]
        need(z.shape == (n, 7) and np.isfinite(z).all() and pick.shape == group.shape == (n,)
             and np.isin(pick, np.arange(7)).all() and np.isin(group, np.arange(3)).all(),
             "teacher geometry")
        actions = [(int(a["g"]), int(a["k"])) for a in f["actions"]]
        need(sorted(actions) == list(itertools.product(np.unique(group), range(7)))
             and all(len(set(pick[group == g])) == 1 for g in np.unique(group)), "group actions")
        v = z[np.arange(n), pick]
        flip = (v >= 0) != (z[:, 0] >= 0)
        need(np.array_equal(flip, f["proposal"]), "proposal")
        active.append(flip)
        values.append(v.astype(np.float64))
    conflicts = active[0] & active[1] & ((values[0] >= 0) != (values[1] >= 0))
    count = np.sum(active, axis=0)
    w = np.where(conflicts, 0., count * .5)
    t = np.where(w > 0, np.sum(np.multiply(active, values), 0) / np.maximum(count, 1), 0.)
    teacher = np.mean([np.where(a & ~conflicts, v, f["logits"][:, 0])
                       for f, v, a in zip(policy["folds"], values, active)], axis=0)
    need(np.array_equal(w, policy["w"]) and np.allclose(t, policy["t"], rtol=0, atol=1e-12)
         and np.allclose(teacher, policy["teacher"], rtol=0, atol=1e-12), "teacher fusion")


def validate(block, cfg, grid, identity, gids):
    students, policies, predictions = keys(cfg, grid)
    pred = block["pred"]
    n = len(gids)
    need(block["identity"] == identity and block["gids"] == gids
         and len(set(gids)) == n > 0, "graph or task order")
    need(sorted(pred) == sorted(predictions) and sorted(block["policies"]) == sorted(policies)
         and sorted(block["curves"]) == sorted(block["cost"]) == sorted(students), "incomplete roster")
    for key, arr in pred.items():
        need(arr.shape == (n,) and np.isfinite(arr).all(), f"predictions {key}")
    for key, p in block["policies"].items():
        validate_policy(p, n)
        need(np.array_equal(p["teacher"], pred["T01:" + key]), "teacher identity")
        for f in p["folds"]:
            need("support" in f and "selected_sq" in f and "selected_sum" in f, "support diagnostics")
            if key == "S01":
                need(f["matched"].shape == (n, 7, 3), "matched mass diagnostics")
    p = block["policies"]["S01"]
    need(np.array_equal(pred["T00"], np.mean([f["logits"][:, 0].astype("f8")
                                             for f in p["folds"]], 0)), "teacher base")
    for key, expected in endpoints(p, identity["seed"]).items():
        for name in ("w", "t"):
            need(np.array_equal(block["aux"][key][name], expected[name]), "endpoint control")
    need(np.isfinite(block["temperature"]) and block["temperature"] > 0, "temperature")
    for post, raw in (("C00", "S00"), ("C01", "S01")):
        need(np.array_equal(pred[post], pred[raw].astype("f8") / block["temperature"]), "calibration")
    for key in students:
        curves = block["curves"][key]
        need(len(curves) == 3 and block["cost"][key]["fit_id"], "curve or fit missing")
        if block["cost"][key]["reused_from"] == "S00":
            need(pred[key].tobytes() == pred["S00"].tobytes(), "invalid fallback")


def run_direction(checkpoint, graphs, y, target, device, cfg, grid, identity, log=lambda row: None):
    from v24_gin import prepare
    from v24_policy import PolicyEngine, feature_aux

    start = time.monotonic()
    seed = identity["seed"]
    need(seed == checkpoint["seed"], "source seed")
    ctx = prepare(checkpoint, graphs, y, target, device=device)
    engine = PolicyEngine(ctx.folds, seed)
    log(dict(stage="prepare", seconds=time.monotonic()-start))
    students, policies, _ = keys(cfg, grid)
    recipes = {r["policy_id"]: r for r in grid}
    by_student = {r["grid_id"]: r for r in grid}
    results = {}
    pred = {}
    for key in policies:
        tic = time.monotonic()
        if key.startswith("P"):
            row = recipes[key]
            params = {k: float(row[k]) for k in ("r", "epsilon", "rho", "c_empty")}
        else:
            params = {}
        results[key] = engine.evaluate(key, **params)
        validate_policy(results[key], len(target))
        pred["T01:" + key] = results[key]["teacher"]
        log(dict(stage="policy", key=key, seconds=time.monotonic()-tic))
    main = results["S01"]
    pred["T00"] = np.mean([f["logits"][:, 0].astype("f8") for f in main["folds"]], 0)
    alt = endpoints(main, seed)
    curves, costs, feature_cost = {}, {}, {}
    for key in students:
        tic = time.monotonic()
        row = by_student.get(key)
        policy = key if row is None else cfg["grid"]["policy_aliases"].get(row["policy_id"], row["policy_id"])
        lam = cfg["defaults"]["lambda"] if row is None else float(row["lambda"])
        if policy in results:
            aux = {name: results[policy][name] for name in ("w", "t")}
        elif key in alt:
            aux = alt[key]
        elif key in ("S25", "S26"):
            aux = feature_aux(key, ctx.hs, ctx.ht, y, ctx.ft)
            feature_cost[key] = aux.pop("cost")
        else:
            need(key in ("S00", "S02", "S03", "S28"), f"missing auxiliary {key}")
            aux = None
        source_id = f"{identity['dataset']}/{identity['s']}/{seed}"
        suffix = key if key in ("S00", "S28") else f"{identity['t']}/{key}"
        fit_id = source_id + "/" + suffix
        log(dict(stage="open", key=key, fit_id=fit_id))
        z, curve, detail = ctx.student(key, aux, lam)
        reused = detail.get("alias", "")
        if reused:
            need(reused == "S00" and aux is not None and not np.any(aux["w"])
                 and key not in ("S25", "S26"), "unregistered reuse")
            fit_id = source_id + "/S00"
        if aux is not None and "t" in aux and not np.any(aux["w"]):
            need(z.tobytes() == pred["S00"].tobytes(), "zero auxiliary drift")
        pred[key], curves[key] = np.asarray(z), curve
        costs[key] = dict(detail, fit_id=fit_id, reused_from=reused, seconds=time.monotonic()-tic)
        log(dict(stage="student", key=key, **_tree(costs[key], lambda _: None)))
    for k in ("00", "01"):
        pred["C"+k] = pred["S"+k].astype("f8") / ctx.temperature
    gids = [int(g["gid"]) for g in target]
    block = dict(identity=identity, gids=gids, pred=pred, policies=results, aux=alt, curves=curves,
                 source_curves=checkpoint["curves"], source_cost=checkpoint["cost"],
                 prepare_cost=ctx.cost, feature_cost=feature_cost, cost=costs,
                 temperature=float(ctx.temperature))
    validate(block, cfg, grid, identity, gids)
    return block
