"""V20 source trajectory capture, source-fold curves, and receiver-conditional execution operators."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from v20_config import CANDIDATE_EPOCHS, CURVE_EPOCHS, EPOCH_SELECTION, FOLDS, INNER_FOLDS, need


def embed_health(h):
    """Compute effective rank (Roy & Vetterli), top-1 variance ratio, and mean pairwise cosine."""
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 2 or len(h) < 2:
        return 0.0, 1.0, 1.0
    hc = h - h.mean(0, keepdims=True)
    s = np.linalg.svd(hc, compute_uv=False)
    s = s[s > 1e-12]
    if len(s) == 0:
        return 0.0, 1.0, 1.0
    p = s / s.sum()
    eff_rank = float(np.exp(-(p * np.log(p)).sum()))
    top1_sv = float((s[0] ** 2) / (s ** 2).sum())
    norms = np.linalg.norm(h, axis=1, keepdims=True)
    hn = h / np.maximum(norms, 1e-12)
    sim = hn @ hn.T
    n = len(h)
    avg_cos = float((sim.sum() - n) / max(n * (n - 1), 1))
    return eff_rank, top1_sv, avg_cos


def _eval_source_head(net, head, graphs, y, device, batch_size, with_health=False):
    import torch
    import models
    net.eval()
    head.eval()
    with torch.no_grad():
        hs = [
            net(models.Batch.pack(graphs[i:i + batch_size], device))
            for i in range(0, len(graphs), batch_size)
        ]
        h_all = torch.cat(hs, 0)
        logits = head(h_all).flatten().cpu().numpy().astype(np.float64)
        h_np = h_all.cpu().numpy().astype(np.float64) if with_health else None
    w = models.weights(y)
    bce_vec = np.logaddexp(0.0, logits) - y * logits
    pred = (logits >= 0.0).astype(np.int64)
    out = dict(
        loss=float((w * bce_vec).mean()),
        nll=float(bce_vec.mean()),
        acc=float((pred == y).mean() * 100.0),
        bal_acc=float(balanced_accuracy_score(y, pred) * 100.0),
        auroc=float(roc_auc_score(y, logits) * 100.0),
        abs_logit=float(np.abs(logits).mean()),
        logit_std=float(logits.std()),
    )
    if with_health:
        er, t1, cos = embed_health(h_np)
        out.update(eff_rank=er, top1_sv_ratio=t1, avg_cos=cos)
    return out


def choose_epoch(inner):
    """Rule E uses unrounded AUROC in percentage points and rounds only the mean NLL."""
    grid = {(r['fold'], r['epoch']): r for r in inner}
    expected = {(j, e) for j in range(INNER_FOLDS) for e in CANDIDATE_EPOCHS}
    if set(grid) != expected or len(inner) != len(expected):
        raise ValueError('expected three complete inner curves')
    for r in inner:
        if not (0 <= r['auroc'] <= 100 and 0 <= r['nll'] < np.inf):
            raise ValueError('invalid inner metric')
    means = [
        dict(epoch=e,
             auroc=float(np.mean([grid[j, e]['auroc'] for j in range(INNER_FOLDS)])),
             nll=float(np.mean([grid[j, e]['nll'] for j in range(INNER_FOLDS)])))
        for e in CANDIDATE_EPOCHS
    ]
    cutoff = max(r['auroc'] for r in means) - EPOCH_SELECTION['auc_delta_pp']
    winner = min((r for r in means if r['auroc'] >= cutoff),
                 key=lambda r: (round(r['nll'], EPOCH_SELECTION['nll_digits']), r['epoch']))
    return winner['epoch'], means


def trajectory_epochs(T):
    points = (round(T / 3), round(2 * T / 3), T)
    need(0 < points[0] < points[1] < points[2], 'three distinct source checkpoints required')
    return points


def _base_epochs(graphs, sizes, y, seed, device, epochs):
    """One fresh V19 training trajectory; observation between epochs never restarts AdamW."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    import models
    from diagnostics import Usage

    models.deterministic(seed)
    net = models.GINE(sizes, models.WIDTH).to(device)
    head = nn.Linear(models.WIDTH * models.DEPTH, 1).to(device)
    usage = Usage([*net.parameters(), *head.parameters()])
    optim = torch.optim.AdamW(usage.params, **models.BASE_OPT)
    target = torch.as_tensor(y, dtype=torch.float32, device=device)
    weight = torch.as_tensor(models.weights(y), dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        net.train()
        head.train()
        order = rng.permutation(len(graphs))
        for start in range(0, len(graphs), models.BATCH):
            ix = order[start:start + models.BATCH]
            batch = models.Batch.pack([graphs[i] for i in ix], device)
            logits = head(net(batch)).flatten()
            loss = F.binary_cross_entropy_with_logits(logits, target[ix], weight[ix])
            models.require(bool(torch.isfinite(loss)), 'nonfinite base loss')
            optim.zero_grad(set_to_none=True)
            loss.backward()
            usage.observe()
            optim.step()
            usage.check()
        yield ep, net, head, usage


def inner_trajectory(train, valid, y, v, seed, fold, device):
    """Fit the encoder and all LR normalization on this inner training partition only."""
    import torch
    import models
    from features import SourceEncoder

    enc = SourceEncoder.fit(train)
    tr = list(map(enc.transform, train))
    va = list(map(enc.transform, valid))
    rows = []
    for epoch, net, head, _ in _base_epochs(tr, enc.sizes, y, seed, device, CANDIDATE_EPOCHS[-1]):
        if epoch in CANDIDATE_EPOCHS:
            net.eval()
            head.eval()
            with torch.random.fork_rng(devices=[device] if str(device).startswith('cuda') else []):
                h = models.embedding(net, tr, device)
                hv = models.embedding(net, va, device)
                mu = h.mean(0)
                scale = models.row_scale(h, mu)
                probe = models.logistic((h - mu) / scale, y, EPOCH_SELECTION['probe_C'])
                z = ((hv - mu) / scale) @ probe.coef_[0] + probe.intercept_[0]
                rows.append(dict(fold=fold, epoch=epoch,
                                 auroc=float(roc_auc_score(v, z) * 100.),
                                 nll=float((np.logaddexp(0., z) - v * z).mean())))
    return rows


def select_epoch(train, y, base, device):
    """The entire input to nested selection is S_k, before encoding its graphs."""
    y = np.asarray(y, dtype=np.int64)
    need(y.shape == (len(train),) and set(y) == {0, 1} and np.bincount(y).min() >= INNER_FOLDS,
         'insufficient source training classes for inner CV')
    cv = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=base + 777)
    inner = []
    for j, (a, b) in enumerate(cv.split(np.zeros(len(train)), y)):
        inner.extend(inner_trajectory([train[i] for i in a], [train[i] for i in b],
                                      y[a], y[b], base + 17 * j, j, device))
    return choose_epoch(inner)


def v19fit(source, y, seed, device, record_curves=True):
    """Choose T within each S_k, then refit from scratch inside the original V19 Frozen.fit."""
    import torch
    import models
    from features import SourceEncoder

    y = np.asarray(y, dtype=np.int64)
    need(y.shape == (len(source),) and len({g.graph.gid for g in source}) == len(y)
         and set(y) == {0, 1} and np.bincount(y).min() >= FOLDS, 'invalid source or insufficient classes')
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    splits = list(cv.split(np.zeros(len(y)), y))
    fold_idx = [0]
    records = []
    fold_curves = []
    selections = []
    min_val_cls = min(int(np.bincount(y[va], minlength=2).min()) for _, va in splits)

    orig_train_base = models.train_base

    def train_base_watched(graphs, sizes, y0, s0, d0):
        k = fold_idx[0]
        fold_idx[0] += 1
        tr_ix, va_ix = splits[k]
        need(s0 == seed + 100 * k and np.array_equal(y0, y[tr_ix]), 'source fold mismatch')
        train = [source[i] for i in tr_ix]
        T, means = select_epoch(train, y0, s0, d0)
        checkpoints = trajectory_epochs(T)
        selections.append(dict(fold=k, T=T, checkpoints=list(checkpoints), candidates=means))
        if record_curves:
            y_va = y[va_ix]
            enc = SourceEncoder.fit(train)
            va_graphs = list(map(enc.transform, [source[i] for i in va_ix]))

        trace = []
        curves = {}
        for ep, net, head, usage in _base_epochs(graphs, sizes, y0, s0, d0, T):
            # The final state at T is already the frozen teacher for this fold.
            if ep in checkpoints[:-1]:
                trace.append({key: a.detach().cpu().numpy().copy() for key, a in net.state_dict().items()})

            if record_curves and (ep in CURVE_EPOCHS or ep == T):
                with torch.random.fork_rng(devices=[d0] if str(d0).startswith('cuda') else []):
                    tr_m = _eval_source_head(net, head, graphs, y0, d0, models.BATCH, False)
                    va_m = _eval_source_head(net, head, va_graphs, y_va, d0, models.BATCH, True)
                curves[ep] = dict(
                    tr_loss=tr_m['loss'],
                    va_loss=va_m['loss'],
                    va_nll=va_m['nll'],
                    tr_acc=tr_m['acc'],
                    va_acc=va_m['acc'],
                    tr_auroc=tr_m['auroc'],
                    va_auroc=va_m['auroc'],
                    va_bal_acc=va_m['bal_acc'],
                    tr_abs_logit=tr_m['abs_logit'],
                    va_abs_logit=va_m['abs_logit'],
                    va_logit_std=va_m['logit_std'],
                    eff_rank=va_m['eff_rank'],
                    top1_sv_ratio=va_m['top1_sv_ratio'],
                    avg_cos=va_m['avg_cos'],
                )

        need(len(trace) == 2, 'source trajectory incomplete')
        records.append(trace)
        fold_curves.append(curves)
        return net.eval().requires_grad_(False), usage.stats(net)

    models.train_base = train_base_watched
    try:
        frozen, _ = models.Frozen.fit(source, y, seed, device)
    finally:
        models.train_base = orig_train_base

    need(len(records) == FOLDS, 'four folds required')
    agg_curves = {}
    for ep in sorted({e for fc in fold_curves for e in fc}):
        active = [fc[ep] for fc in fold_curves if ep in fc]
        agg_curves[str(ep)] = dict(n_folds=len(active), **{
            m: float(np.mean([row[m] for row in active])) for m in active[0]
        })
    profile = dict(
        n_total=int(len(y)),
        n_pos=int(y.sum()),
        pos_rate=float(y.mean() * 100.0),
        min_val_cls=int(min_val_cls),
        beta_g=float(frozen.beta[2, 0]),
        beta_k=float(frozen.beta[2, 1]),
        beta_0=float(frozen.beta[2, 2]),
        epoch_selection=selections,
    )
    return frozen, records, agg_curves, profile


def _capture20(net, b, receivers, messages):
    """Run original V19 GINE prefix, reading layer-2/3 receiver states and incoming message sums."""
    import torch
    src, dst = b.edge_index
    h = net.node(b.nodes) + net.attr(b.attrs)
    edge = net.edge(b.types)
    x, m = [], []
    for i in range(3):
        if i and receivers:
            x.append(torch.nn.functional.layer_norm(h, (h.shape[1],)).cpu().numpy())
        if i == 2 and not messages:
            break
        z = torch.relu(h.index_select(0, src) + edge)
        if i and messages:
            m.append(torch.zeros_like(h).index_add(0, dst, z).cpu().numpy())
        if i < 2:
            h = net.layers[i](h.index_add(0, dst, z))
    return x, m


def _weights20(b):
    """Equal weight per graph, then equal weight across non-isolated nodes within each graph."""
    owner = b.owner.cpu().numpy()
    degree = np.bincount(b.edge_index[1].cpu().numpy(), minlength=len(owner))
    active = degree > 0
    n = np.bincount(owner[active], minlength=len(b.root_size))
    return active / np.maximum(1, n[owner]), np.sqrt(np.maximum(1, degree))[:, None]


def _centers20(x, w, groups, seed):
    ok = w > 0
    if groups == 1 or not np.any(ok):
        return np.zeros((1, x.shape[1]), dtype=np.float64)
    seen = set()
    for i in np.flatnonzero(ok):
        seen.add(x[i].tobytes())
        if len(seen) >= groups:
            break
    km = KMeans(n_clusters=len(seen), init='k-means++', n_init=1, random_state=seed)
    return km.fit(x[ok].astype(np.float64), sample_weight=w[ok]).cluster_centers_


def _members20(x, centers):
    if len(centers) == 1:
        return np.zeros(len(x), dtype=np.int64)
    return np.argmin(np.square(centers).sum(1) - 2.0 * (x.astype(np.float64) @ centers.T), axis=1)


def _pivot20(K):
    """Pivoted Cholesky channel selection matching design §3.3 (ties broken by smallest index)."""
    residual = (K + K.T) * 0.5
    chosen = []
    threshold = max(1e-10, 1e-6 * float(np.diag(residual).max()))
    for _ in range(len(K)):
        diag = np.diag(residual).copy()
        diag[chosen] = -np.inf
        j = int(diag.argmax())
        if diag[j] <= threshold:
            break
        chosen.append(j)
        residual -= np.outer(residual[:, j], residual[j]) / diag[j]
        residual = (residual + residual.T) * 0.5
    return np.asarray(chosen, dtype=np.int64)


def stats20(nets, batches, seed, groups, source=None):
    """Accumulate label-free trajectory and static sufficient statistics once per fold/domain."""
    import torch
    ks = sorted(set(map(int, groups)))
    need(len(nets) == 4 and len(batches) > 0 and len(ks) > 0 and min(ks) >= 1,
         'Expected four V20 checkpoints, nonempty batches, and positive group counts')
    for net in nets:
        net.eval()
    d = int(nets[-1].node.weight.shape[1])
    total = sum(len(b.nodes) for b in batches)
    wt = [_weights20(b) for b in batches]
    w = np.concatenate([v[0] for v in wt])
    w /= max(float(w.sum()), 1.0)
    run = [k for k in ks if k != 1] or [1]
    rec = [{}, {}]

    with torch.no_grad():
        if source is None and max(run) > 1:
            rx = np.empty((2, total, d), np.float32)
            pos = 0
            for b in batches:
                end = pos + len(b.nodes)
                rx[:, pos:end] = _capture20(nets[-1], b, True, False)[0]
                pos = end
        for ell in range(2):
            for k in run:
                if source is not None:
                    centers = source[ell]['groups'][k]['centers']
                elif k == 1:
                    centers = np.zeros((1, d), dtype=np.float64)
                else:
                    centers = _centers20(rx[ell], w, k, (int(seed) + ell) % (2 ** 32))
                ng = len(centers)
                rec[ell][k] = dict(
                    centers=centers,
                    ids=np.zeros(total, np.int64),
                    mass=np.zeros(ng, dtype=np.float64),
                    first=np.zeros((ng, 4, d), dtype=np.float64),
                    second=np.zeros((ng, 4, d, d), dtype=np.float64),
                )
                if source is None and ng > 1:
                    rec[ell][k]['ids'][:] = _members20(rx[ell], centers)
        if source is None and max(run) > 1:
            del rx

        pos = 0
        for b, (_, root) in zip(batches, wt):
            end = pos + len(b.nodes)
            wb = w[pos:end]
            # Channels 0:3 are consecutive trajectory increments; 3 is the static M^B control.
            states = [
                _capture20(net, b, source is not None and t == 3, True)
                for t, net in enumerate(nets)
            ]
            for ell in range(2):
                seq = np.asarray([s[1][ell] for s in states], dtype=np.float64)
                seq[:3] = np.diff(seq, axis=0)
                seq /= root
                for m in rec[ell].values():
                    ids = m['ids'][pos:end]
                    if source is not None:
                        ids[:] = _members20(states[-1][0][ell], m['centers'])
                    for i in range(len(m['mass'])):
                        take = (ids == i) & (wb > 0)
                        if not np.any(take):
                            continue
                        weights = wb[take]
                        m['mass'][i] += weights.sum()
                        z = np.ascontiguousarray(seq[:, take])
                        m['first'][i] += weights @ z
                        z *= np.sqrt(weights)[None, :, None]
                        m['second'][i] += z.transpose(0, 2, 1) @ z
            del states, seq
            pos = end

    out = []
    for ell in range(2):
        m = rec[ell][run[0]]
        full = m['second'].sum(axis=0)
        need(bool(np.isfinite(full).all()), 'Nonfinite V20 message statistics')
        if 1 in ks and 1 not in run:
            rec[ell][1] = dict(
                centers=np.zeros((1, d), dtype=np.float64),
                ids=np.zeros(total, np.int64),
                mass=m['mass'].sum(keepdims=True),
                first=m['first'].sum(0, keepdims=True),
                second=full[None],
            )
        if source is None:
            gamma = np.sqrt(np.maximum(0.0, np.trace(full, axis1=1, axis2=2)))
            live = np.flatnonzero(gamma[:3] >= 1e-8)
            cov = (
                (full[live] / gamma[live, None, None] ** 2).mean(0)
                if len(live)
                else np.zeros((d, d), dtype=np.float64)
            )
            out.append(dict(
                groups=rec[ell],
                gamma=gamma,
                pick=_pivot20(cov),
                rms=np.sqrt(np.maximum(np.diag(full[3]), 0.0)),
            ))
        else:
            out.append(dict(groups=rec[ell]))
    return out


def _solve20(m, gamma, pick, cfg, variant, ell, seed=3405):
    """Solve group-wise orthogonal ridge completion matrices in FP64 (design §3.4 & §3.8)."""
    ng, _, d = m['first'].shape
    r = len(pick)
    out = np.zeros((ng, d, r), dtype=np.float64)
    phases = np.array([3]) if variant == 'static' else np.arange(3)
    live = phases[gamma[phases] >= 1e-8]
    mass = m['mass'] + 0.02 * m['mass'].sum()
    if not r or not len(live) or not mass.sum():
        return out

    V = np.take(m['second'][:, live], pick, axis=-1)
    V = (V + 0.02 * V.sum(0)) / mass[:, None, None, None]
    cross = (V / gamma[live][None, :, None, None] ** 2).mean(1)
    if variant == 'ind':
        first = m['first'][:, live]
        avg = (first + 0.02 * first.sum(0)) / mass[:, None, None] / gamma[live][None, :, None]
        independent = (avg[:, :, :, None] * avg[:, :, None, pick]).mean(1)

    for i in range(ng):
        A = cross[i, pick, :]
        J = (independent if variant == 'ind' else cross)[i].copy()
        J[pick] = 0.0
        ridge = float(cfg['ridge']) * float(np.trace(A)) / r + 1e-10
        c = np.linalg.solve(A + ridge * np.eye(r), J.T).T
        c[pick] = 0.0
        spec = float(np.linalg.norm(c, ord=2))
        out[i] = c / max(1.0, spec / float(cfg['cap']))

    if variant == 'sign':
        signs = np.random.default_rng(int(seed) + 31337 + int(ell)).choice([-1.0, 1.0], d)
        signs[pick] = 1.0
        out *= signs[None, :, None]

    need(bool(np.isfinite(out).all()) and not np.any(out[:, pick]), 'Invalid V20 completion matrix')
    return out


def ops20(src, tgt, cfg, n_hold_nodes, seed=3405):
    """Assemble layer-2 and layer-3 operator packages for normal or ablation variants."""
    k = int(cfg['groups'])
    variant = cfg.get('variant', 'normal')
    need(variant in ('normal', 'static', 'ind', 'sign', 'free_lora'), f'Unknown V20 variant {variant}')
    layers = []
    for ell in range(2):
        s, t = src[ell]['groups'][k], tgt[ell]['groups'][k]
        need(n_hold_nodes <= len(s['ids']) and np.array_equal(s['centers'], t['centers']),
             'Inconsistent source/target grouping')
        rms_all = np.asarray(src[ell]['rms'], dtype=np.float64)
        pick = src[ell]['pick'][:int(cfg['r'])]
        gamma = src[ell]['gamma']
        mat = np.eye(len(rms_all), dtype=np.float64)[:, pick]
        if variant == 'free_lora':
            cs = np.zeros((1, len(rms_all), len(pick)), dtype=np.float64)
            ct = np.zeros((1, len(rms_all), len(pick)), dtype=np.float64)
        else:
            src_var = 'static' if variant == 'static' else 'normal'
            cs = _solve20(s, gamma, pick, cfg, src_var, ell, seed=seed)
            ct = _solve20(t, gamma, pick, cfg, variant, ell, seed=seed)
        layers.append(dict(
            P=mat,
            s=float(cfg['amp']) * rms_all[pick],
            s_full=float(cfg['amp']) * rms_all,
            CS=cs,
            CT=ct,
            hold=s['ids'][:n_hold_nodes],
            query=t['ids'],
        ))
    return layers
