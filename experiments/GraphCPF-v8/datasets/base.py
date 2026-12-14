"""Train the missing source/paired states or strictly restore an authenticated state."""

from types import SimpleNamespace
from scipy.optimize import minimize_scalar

from registry import P, NCI, RUN, torch, np, require, WORK, old_key
from inputs import Backbone
from common import tensor_sha, error, sha, regular, io
from geometry import unpack
from graphcpf_context import chunks, freeze_graphs
from graphcpf_data import batch_graphs
from graphcpf_train import Coordinates, regularized_model
from training import coordinates, fit_r1, make_pool, train_reference, train_adapt, state, restore
from relation import Relation, relation_inputs, features, train
from replay import model_margins
from transport import edge_scale, positive_median
from scipy.spatial.distance import pdist
from predict import prior_probabilities


def archive(key):
    data = regular(WORK / key).read_bytes()
    require(sha(data) == P["assets"][key], key)
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def config(synthetic):
    return P if not synthetic else {**P, "settings": {**P["settings"], "epochs": 2}}


def fit_heads(cfg, model, graphs, frozen, y, i, s, device):
    coords = coordinates(frozen)
    head, r1 = fit_r1(cfg, frozen, y)
    pool, cache = make_pool(model, graphs, frozen, coords, head, device)
    psi, w, ref = train_reference(cfg, 64, s, i, pool, y, device)
    pool.cache_reference(psi, 64, w)
    b, bc = train_adapt(cfg, 64, s, i, pool, y, psi, w)
    require(all(ref[k] == bc[k] for k in ("indices_sha256", "lr_sha256", "steps")))
    return coords, head, psi, w, b, cache, dict(R1=r1, M_ref=ref, B_can=bc)


def oof_temperature(cfg, model, graphs, frozen, y, i, s, device):
    oof = np.full(len(y), np.nan)
    traces = []
    rng = np.random.RandomState(RUN["fold_seed"])
    folds = np.empty_like(y)
    offset = 0
    for label in (y[0], 1 - y[0]):
        n = int((y == label).sum())
        require(n >= RUN["folds"], "insufficient stratified source")
        folds[y == label] = rng.permutation(np.sort(np.arange(offset, offset + n) % RUN["folds"]))
        offset += n
    for fold in range(RUN["folds"]):
        tr, va = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        subset = lambda rows, ix: [rows[j] for j in ix]
        coords, head, psi, w, b, _, diag = fit_heads(
            cfg, model, subset(graphs, tr), subset(frozen, tr), y[tr], i, s, device
        )
        pool, _ = make_pool(model, subset(graphs, va), subset(frozen, va), coords, head, device)
        pool.cache_reference(psi, 64, w)
        require(np.isnan(oof[va]).all())
        oof[va] = model_margins(b, pool)
        traces.append(dict(validation=va.tolist(), fits=diag))
    require(np.isfinite(oof).all())
    loss = lambda beta: np.logaddexp(0, (1 - 2 * y) * oof * beta).mean()
    result = minimize_scalar(loss, bounds=(0.1, 10.0), method="bounded", options={"xatol": 1e-12})
    require(result.success and np.isfinite(result.fun))
    beta = min((0.1, result.x, 10.0), key=loss)
    return float(1 / beta), torch.from_numpy(oof), traces


def build_source(src, y, i, s, device, synthetic):
    require(synthetic or not NCI)
    cfg = config(synthetic)
    graphs = unpack(src)
    torch.manual_seed(i)
    model = Backbone(graphs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=RUN["backbone_lr"], weight_decay=RUN["weight_decay"])
    rng = np.random.default_rng([i, s])
    labels = torch.as_tensor(y, device=device)
    losses = []
    for _ in range(2 if synthetic else RUN["backbone_epochs"]):
        total = 0.0
        for ix in chunks(rng.permutation(len(y)), 64):
            batch = batch_graphs([graphs[j] for j in ix], device)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(batch), labels[ix])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ix)
        losses.append(total / len(y))
    require(np.isfinite(losses).all())
    model.freeze()
    frozen = freeze_graphs(model, graphs, 64, device)
    coords, head, psi, w, b, cache, diag = fit_heads(cfg, model, graphs, frozen, y, i, s, device)
    temp, oof, folds = oof_temperature(cfg, model, graphs, frozen, y, i, s, device)
    data = relation_inputs(graphs, cache, b.psi, P["transport"], device)
    rel, trace = train(cfg, data, y, 64, i, s, device)
    ev, edges, _, _ = features(rel, data, src["ids"])
    diag.update(
        U0=losses,
        fold_fits=folds,
        relation=trace,
        edge_scale=edge_scale(edges),
        task_scales=[positive_median(pdist(x, "chebyshev")) for x in ev],
    )
    return dict(
        width=64,
        seed=i,
        source=s,
        ids=src["ids"],
        backbone=state(model),
        coords=dict(replacement=coords.replacement, mu=torch.from_numpy(coords.mu2), sigma=coords.sigma2),
        head=torch.from_numpy(head),
        psi=state(psi),
        w=w.cpu(),
        b=state(b),
        relation=state(rel),
        temperature=temp,
        oof=oof,
        diagnostics=diag,
    )


def source(row, src, i, s, device):
    require(
        (row["width"], row["seed"], row["source"], row["ids"]) == (64, i, s, src["ids"]), "source identity"
    )
    graphs = unpack(src)
    model = Backbone(graphs)
    if not NCI:
        require(torch.equal(row["backbone"]["moments"], model.moments))
    model.load_state_dict(row["backbone"], strict=True)
    model.to(device).freeze()
    psi, w, b = restore(P, 64, device, row)
    rel = Relation(64, i)
    rel.load_state_dict(row["relation"], strict=True)
    rel.to(device).eval().requires_grad_(False)
    for key, net in [("backbone", model), ("psi", psi), ("b", b), ("relation", rel)]:
        require(tensor_sha(row[key]) == tensor_sha(state(net)), key)
    c = row["coords"]
    tensor_sha(c)
    require(c["sigma"] > 0 and c["mu"].shape == (64,) and c["replacement"].shape == (64,))
    coords = Coordinates(c["replacement"], c["mu"].numpy(), c["sigma"])
    head = row["head"].numpy()
    require(head.shape == (65,) and np.isfinite(head).all() and 0.1 <= row["temperature"] <= 10.0)
    diag = row["diagnostics"]
    sc = (*diag["task_scales"], diag["edge_scale"])
    nets = (model, b.psi, rel, coords, sc)

    def pool(archive):
        data = unpack(archive)
        frozen = freeze_graphs(model, data, 64, device)
        p, _ = make_pool(model, data, frozen, coords, head, device)
        p.cache_reference(psi, 64, w)
        return p

    return SimpleNamespace(nets=nets, psi=psi, w=w, pool=pool, temperature=row["temperature"])


def pair(base, src, tgt, y, i, s, t, synthetic):
    fit = synthetic or not NCI
    source_pool = base.pool(src) if y is not None else None
    target_pool = base.pool(tgt)
    weights = {} if fit else archive(old_key(i, s, t)[:-4] + "pt")
    trace = {}
    for key in ("B_pair", "C"):
        use = key == "C"
        if fit:
            fitted, trace[key] = train_adapt(
                config(synthetic),
                64,
                s,
                i,
                source_pool,
                y,
                base.psi,
                base.w,
                target=target_pool,
                target_id=t,
                use_target=use,
            )
            weights[key] = state(fitted)
        model = regularized_model(base.psi, base.w, P["optimizer"]["gamma"], target=use)
        model.load_state_dict(weights[key], strict=True)
        model.eval().requires_grad_(False)
        require(tensor_sha(state(model)) == tensor_sha(weights[key]))
        if fit:
            error(model_margins(model, target_pool), model_margins(fitted, target_pool), 1e-12, True)
    if fit:
        require(all(trace["B_pair"][k] == trace["C"][k] for k in ("indices_sha256", "lr_sha256", "steps")))
    m = model_margins(model, target_pool)
    temp = m / base.temperature
    d = None
    if y is not None:
        source = model_margins(model, source_pool) / base.temperature
        *_, prior = prior_probabilities(source, temp, y, np.zeros(len(y)), np.zeros(len(m)), src["ids"])
        d = 0.5 * prior["whole"]
        from scipy.special import expit, logit

        check = 0.0
        if np.unique(y).size == 2:
            f, r = [expit(source[y == label]).mean() for label in (0, 1)]
            if r - f > 0.05:
                pi = np.clip((expit(temp).mean() - f) / (r - f), 1e-4, 1 - 1e-4)
                check = 0.5 * np.clip(
                    logit(pi) - logit(np.clip(y.mean(), 1e-4, 1 - 1e-4)), -np.log(3), np.log(3)
                )
        error(d, check, 1e-12, True)
    return SimpleNamespace(
        m=m, temp=temp, d=d, weights={k: weights[k] for k in ("B_pair", "C")}, trace=trace
    )
