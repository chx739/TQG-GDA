"""V27.1-F. The projection and joint heads share one unit embedding.

Only the source role may own fit_patterns/prepare outputs. A split_head pair
contains a source encoder and primal coefficients, with neither training rows
nor dual coefficients. encode/predict need only this pair and one blind batch.
"""
import hashlib
import math
import time
from collections import Counter

import numpy as np
import torch
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from scipy.stats import rankdata
from torch import nn


CAPS = (48, 96, 192)


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _finite(*arrays):
    _need(all(np.isfinite(a).all() for a in arrays), "nonfinite source model or feature")


def _labels(y, n, both=True):
    y = np.asarray(y)
    _need(y.shape == (n,) and n > 0 and np.isin(y, (0, 1)).all(), "binary source labels")
    _need(not both or y.min() != y.max(), "training requires both source classes")
    return y.astype(np.int64)


def _source_key(graphs):
    """Bind the ordered, unlabeled inputs of this source or half-source."""
    digest = hashlib.sha256()
    for nodes, edges in graphs:
        digest.update(np.asarray([len(nodes), edges.size], dtype="<i8").tobytes())
        digest.update(np.asarray(nodes, dtype="<i8").tobytes())
        digest.update(np.asarray(edges, dtype="<i8").tobytes())
    return digest.hexdigest()


def _validate(graphs):
    # The trusted adapter has already symmetrized and deduplicated adjacency.
    _need(len(graphs) > 0, "empty batch")
    for nodes, edges in graphs:
        _need(nodes.ndim == 1 and len(nodes) and nodes.dtype.kind in "iu", "node types")
        _need(edges.ndim == 2 and edges.shape[0] == 2 and edges.dtype.kind in "iu"
              and (not edges.size or (edges.min() >= 0 and edges.max() < len(nodes))),
              "edge indices")


def _vocab(graphs):
    ordered = dict.fromkeys(int(x) for nodes, _ in graphs for x in nodes)
    return {k: i for i, k in enumerate(ordered)}


def _pack(graphs, vocab, device):
    """A single disjoint union, sorted by receiving node then sending node."""
    _validate(graphs)
    sizes = np.asarray([len(x) for x, _ in graphs], np.int64)
    offsets = sizes.cumsum() - sizes
    symbols = np.fromiter((vocab.get(int(t), -1) for x, _ in graphs for t in x),
                          np.int64, count=int(sizes.sum()))
    x = np.zeros((len(symbols), len(vocab)), np.float32)
    known = np.flatnonzero(symbols >= 0)
    x[known, symbols[known]] = 1.
    dst, src = np.concatenate([e.astype(np.int64, copy=False) + shift
                               for (_, e), shift in zip(graphs, offsets)], axis=1)
    src = src[np.lexsort((src, dst))]
    degree = np.bincount(dst, minlength=len(x))
    return tuple(torch.as_tensor(a, device=device) for a in (x, src, degree, sizes))


def _sum(x, lengths):
    return torch.segment_reduce(x, "sum", lengths=lengths, unsafe=True)


def _aggregate(x, src, degree):
    return x * 1.5 + _sum(x.index_select(0, src), degree)


class GIN(nn.Module):
    def __init__(self, width_in):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 64), nn.LayerNorm(64, elementwise_affine=False),
                          nn.ReLU(), nn.Linear(64, 64),
                          nn.LayerNorm(64, elementwise_affine=False), nn.ReLU())
            for d in (width_in, 64))
        self.head = nn.Linear(128, 1)

    def forward(self, batch):
        x, src, degree, sizes = batch
        x = self.layers[0](_aggregate(x, src, degree))
        z = self.layers[1](_aggregate(x, src, degree))
        h = _sum(torch.cat((x, z), dim=1), sizes) / sizes.float().sqrt()[:, None]
        return self.head(h).flatten(), h


def _determinism():
    # The role launcher sets CUBLAS_WORKSPACE_CONFIG before loading torch.
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _snapshot(model, source, vocab, seed):
    weights = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    _finite(*weights.values())
    digest = hashlib.sha256(source.encode())
    for v in weights.values():
        digest.update(v.tobytes())
    return dict(source=source, vocab=vocab, seed=int(seed), weights=weights,
                params=sum(v.size for v in weights.values()), model_key=digest.hexdigest())


@torch.no_grad()
def _evaluate(state, data):
    model = GIN(len(state["vocab"]))
    model.load_state_dict({k: torch.from_numpy(v) for k, v in state["weights"].items()})
    a, h = model.to(data[0].device).eval()(data)
    a, h = a.cpu().numpy().astype(np.float64), h.cpu().numpy().astype(np.float64)
    _finite(a, h)
    return a, h


def _diagnostics(y, a, prefix):
    losses = np.logaddexp(0., (1 - 2 * y) * a)
    groups = [y == c for c in (0, 1)]
    balanced = (float(np.mean([losses[g].mean() for g in groups]))
                if all(g.any() for g in groups) else None)
    return {prefix + "_loss": balanced,
            prefix + "_acc": 100 * float(((a >= 0) == y).mean()),
            prefix + "_abs_logit": float(np.abs(a).mean())}


_VALIDATION = ("val_loss", "val_nll", "val_acc", "val_auroc", "val_bal_acc",
               "val_abs_logit", "val_logit_std", "eff_rank", "mean_cosine",
               "min_val_cls", "val_pos_rate", "calibration_slope")


def train(graphs, y, seed, updates, lr, weight_decay, device, validation=None):
    """Only S and y_S. validation=True retains transient post-update snapshots.

    One full-batch forward supplies both the post-step diagnostics and the next
    gradient. The first gradient is evaluated on PyTorch's default initialization.
    """
    _need(validation is None or validation is True, "pass only a validation flag")
    _need(updates > 0 and lr > 0 and weight_decay >= 0, "invalid schedule")
    _determinism()
    y = _labels(y, len(graphs))
    vocab = _vocab(graphs)
    data = _pack(graphs, vocab, device)
    source = _source_key(graphs)
    weights = torch.as_tensor(.5 / np.bincount(y)[y], device=device, dtype=torch.float32)
    sign = torch.as_tensor(1 - 2 * y, device=device, dtype=torch.float32)
    torch.manual_seed(int(seed))
    model = GIN(len(vocab)).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay,
                            betas=(.9, .999), eps=1e-8, foreach=False)
    rows = []
    start = time.perf_counter()
    logits = model(data)[0]
    for t in range(updates):
        rate = lr * (1 + math.cos(math.pi * t / updates)) / 2
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        loss = (nn.functional.softplus(sign * logits) * weights).sum()
        loss.backward()
        opt.step()
        epoch = t + 1
        with torch.set_grad_enabled(epoch != updates):
            logits = model(data)[0]
        a = logits.detach().cpu().numpy().astype(np.float64)
        _finite(a)
        row = dict(epoch=epoch, lr=rate, params=params, active_params=params,
                   views=1, width=64, depth=2, vocab=len(vocab), edge_features=0,
                   continuous_features=0, n_total=len(y), pos_rate=float(y.mean()),
                   **_diagnostics(y, a, "train"), **dict.fromkeys(_VALIDATION))
        if validation and (epoch == 1 or epoch % 10 == 0 or epoch == updates):
            row["_frozen"] = _snapshot(model, source, vocab, seed)
        row["seconds"] = time.perf_counter() - start
        rows.append(row)
        start = time.perf_counter()
    state = rows[-1]["_frozen"] if validation else _snapshot(model, source, vocab, seed)
    return state, rows


def _calibration_slope(a, y):
    """Post-hoc logistic slope with intercept. Undefined for separation."""
    if y.min() == y.max() or np.ptp(a) == 0:
        return None
    if a[y == 0].max() <= a[y == 1].min() or a[y == 1].max() <= a[y == 0].min():
        return None
    scale = a.std()
    X = np.column_stack((np.ones(len(a)), (a - a.mean()) / scale))
    w = np.zeros(2)
    for _ in range(60):
        p = expit(X @ w)
        grad = X.T @ (p - y)
        if np.max(np.abs(grad)) < 1e-9:
            return float(w[1] / scale)
        fisher = X.T @ ((p * (1 - p))[:, None] * X)
        if np.linalg.matrix_rank(fisher) < 2:
            return None
        w -= np.linalg.solve(fisher, grad)
    return None


def embedding_stats(h):
    """Entropy rank of centered representations and mean pairwise cosine."""
    sv = np.linalg.svd(h - h.mean(0), compute_uv=False)
    p = sv[sv > 0]
    if p.size:
        p /= p.sum()
    rank = float(np.exp(-p @ np.log(p))) if p.size else 0.
    norms = np.linalg.norm(h, axis=1)
    unit = h[norms > 0] / norms[norms > 0, None]
    n = len(unit)
    cosine = (float((np.sum(unit.sum(0) ** 2) - np.sum(unit ** 2)) / (n * (n - 1)))
              if n > 1 else None)
    return dict(eff_rank=rank, mean_cosine=cosine)


def validation_curves(curves, graphs, y, device):
    """Called for hidden source halves only after freezing their candidates."""
    _determinism()
    y = _labels(y, len(graphs), both=False)
    data = _pack(graphs, curves[-1]["_frozen"]["vocab"], device)
    n0, n1 = np.bincount(y, minlength=2)
    rows = []
    for original in curves:
        row = original.copy()
        checkpoint = row.pop("_frozen", None)
        if checkpoint is not None:
            a, h = _evaluate(checkpoint, data)
            row.update(_diagnostics(y, a, "val"), **embedding_stats(h))
            row.update(val_nll=float(np.logaddexp(0., a * (1 - 2 * y)).mean()),
                       min_val_cls=int(min(n0, n1)), val_pos_rate=float(y.mean()),
                       val_logit_std=float(a.std()), calibration_slope=_calibration_slope(a, y))
            if n0 and n1:
                correct = (a >= 0) == y
                row["val_bal_acc"] = 50 * float(correct[y == 0].mean() + correct[y == 1].mean())
                rank_sum = rankdata(a, method="average")[y == 1].sum()
                row["val_auroc"] = 100 * float((rank_sum - n1 * (n1 + 1) / 2) / (n0 * n1))
        rows.append(row)
    return rows


def _wl(graphs, tables=None):
    """Four sparse histograms. Code -1 remains unmatched at every later round.

    Training symbols always use contiguous nonnegative codes. Thus a tuple
    containing -1 cannot match any training symbol, even when raw types can
    themselves be negative. No dictionary writes occur for a prediction batch.
    """
    _validate(graphs)
    fit = tables is None
    if fit:
        tables = [{} for _ in range(4)]
    sizes = np.asarray([len(nodes) for nodes, _ in graphs], np.int64)
    columns = [[] for _ in tables]
    values = [[] for _ in tables]
    pointers = [[0] for _ in tables]
    for nodes, edges in graphs:
        adj = [[] for _ in nodes]
        for dst, src in edges.T.tolist():
            adj[dst].append(src)
        symbols = nodes.tolist()
        for ell, table in enumerate(tables):
            if fit:
                codes = [table.setdefault(k, len(table)) for k in symbols]
            else:
                codes = [table.get(k, -1) for k in symbols]
            hist = Counter(codes)
            hist.pop(-1, None)
            columns[ell].extend(hist.keys())
            values[ell].extend(hist.values())
            pointers[ell].append(len(columns[ell]))
            if ell < 3:
                symbols = [(c, tuple(sorted(codes[j] for j in nbrs)))
                           for c, nbrs in zip(codes, adj)]
    counts = []
    for table, col, val, ptr in zip(tables, columns, values, pointers):
        matrix = sparse.csr_matrix((val, col, ptr), shape=(len(graphs), len(table)),
                                   dtype=np.float64)
        matrix.sort_indices()
        counts.append(matrix)
    missed = sizes - counts[2].sum(axis=1).A1
    return tables, counts, sizes, missed / sizes


def _phi(counts):
    blocks = []
    for matrix in counts:
        block = matrix.copy()
        known = np.maximum(1., matrix.sum(axis=1).A1)
        block.data = .5 * np.sqrt(matrix.data / np.repeat(known, np.diff(matrix.indptr)))
        blocks.append(block)
    return sparse.hstack(blocks, format="csr")


def _events(counts, sizes, y):
    """Source selection in (round, first occurrence, event kind) order."""
    n = len(sizes)
    counts = sparse.hstack(counts, format="csc")
    docs = np.diff(counts.indptr).astype(np.int64)
    unique = {}
    for j in np.flatnonzero(100 * docs > 6 * n):
        freq = counts[:, j].toarray().ravel() / sizes
        cuts = []
        if 100 * docs[j] < 94 * n:
            cuts.append(0.)
        if 100 * docs[j] >= 65 * n:
            cuts.append(float(np.median(freq)))
        for threshold in cuts:
            bits = freq > threshold
            key = np.packbits(bits).tobytes()
            if key not in unique:
                a = int(bits.sum())
                unique[key] = (a * (n - a), j, threshold, bits)
    ordered = sorted(unique.values(), key=lambda row: -row[0])[:max(CAPS)]
    # std > 0.1 iff 100 a (n - a) > n². Sorting makes these a prefix.
    keep = [row for row in ordered if 100 * row[0] > n * n]
    cols = np.array([row[1] for row in keep], dtype=np.int64)
    thresholds = np.array([row[2] for row in keep])
    F = np.asarray([row[3] for row in keep], dtype=np.float64).reshape(len(keep), n).T
    return dict(cols=cols, thresholds=thresholds,
                mu0=F[y == 0].mean(0), mu1=F[y == 1].mean(0))


def _project_events(spec, counts, sizes):
    """One unlabeled event matrix, three nested caps. Retain untruncated ratios."""
    cols = spec["cols"]
    freq = sparse.hstack(counts, format="csr")[:, cols].toarray() / sizes[:, None]
    mu = (freq > spec["thresholds"]).mean(0)
    b = spec["mu1"] - spec["mu0"]
    v = mu - (spec["mu0"] + spec["mu1"]) / 2
    raw, bf2, n = {}, {}, {}
    for cap in CAPS:
        n[cap] = min(len(b), cap)
        bf2[cap] = float(b[:cap] @ b[:cap])
        raw[cap] = 2 * float(v[:cap] @ b[:cap]) / max(bf2[cap], 1e-12)
    return raw, bf2, n


def _first_pc(X):
    """Resolve a repeated largest eigenvalue by projecting coordinate axes."""
    H = X - X.mean(0)
    eigen, vectors = np.linalg.eigh(H.T @ H)
    tol = 64 * np.finfo(np.float64).eps * len(eigen)
    U = vectors[:, eigen[-1] - eigen <= tol * abs(eigen[-1])]
    axis = np.flatnonzero(np.linalg.norm(U, axis=1) > tol)[0]
    v = U @ U[axis]
    v /= np.linalg.norm(v)
    pivot = np.flatnonzero(np.abs(v).max() - np.abs(v) <= tol)[0]
    return H @ (v if v[pivot] > 0 else -v)


def structural_splits(graphs):
    """A18 auxiliary statistics are discarded. Only ordered indices escape."""
    _, C, sizes, _ = _wl(graphs)
    distinct = np.diff(C[2].indptr) / sizes
    entropy = []
    for i, n in enumerate(sizes):
        p = C[1].data[C[1].indptr[i]:C[1].indptr[i + 1]] / n
        entropy.append(-math.fsum(p * np.log(p)))
    rare = np.diff(C[2].tocsc().indptr) < 5
    frequency = (C[2] @ rare.astype(np.float64)) / sizes
    pc = _first_pc(C[0].toarray() / sizes[:, None])
    splits = []
    for values in (sizes, distinct, entropy, frequency, pc):
        ix = np.argsort(values, kind="stable")
        cut = len(ix) // 2
        splits.append((np.sort(ix[:cut]), np.sort(ix[cut:])))
    return splits


def _unit(h):
    return h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9)


def fit_patterns(graphs, y):
    """Private source-only cache for one identical ordered training subset."""
    y = _labels(y, len(graphs))
    tables, counts, sizes, _ = _wl(graphs)
    phi = _phi(counts)
    t = 2. * y - 1.
    return dict(source=_source_key(graphs), tables=tables, events=_events(counts, sizes, y),
                t=t, ratio=np.bincount(y)[y] / len(y), r_S=float(t.mean()),
                phi=phi, km=1. + (phi @ phi.T).toarray(), m_cache={})


def prepare(graphs, y, state, device, patterns=None):
    """Per-GIN private cache for the nine (kernel, projection) variants."""
    _determinism()
    y = _labels(y, len(graphs))
    if patterns is None:
        patterns = fit_patterns(graphs, y)
    _need(state["source"] == _source_key(graphs) == patterns["source"]
          and state["vocab"] == patterns["tables"][0]
          and np.array_equal(2. * y - 1., patterns["t"]), "inconsistent source cache")
    a, h = _evaluate(state, _pack(graphs, state["vocab"], device))
    hbar = _unit(h)
    mu = hbar.mean(0)
    H = hbar - mu
    return dict(patterns=patterns, state=state, scale=max(float(a.std()), 1e-8),
                hbar=hbar, mu=mu, H=H, kj=patterns["km"] + hbar @ hbar.T,
                j_cache={}, p_cache={})


def _solve(K, regularizer, target):
    A = K.copy()
    A[np.diag_indices_from(A)] += regularizer
    result = cho_solve(cho_factor(A, lower=True), target)
    _finite(result)
    return result


def fit_head(base, kernel, projection):
    """Solve dual systems once, exporting only primal coefficients and bias."""
    kernel, projection = float(kernel), float(projection)
    _need(kernel > 0 and projection > 0, "nonpositive regularizer")
    s = base["patterns"]
    R = kernel * s["ratio"]
    if kernel not in s["m_cache"]:
        alpha = _solve(s["km"], R, s["t"])
        common = dict(kernel=kernel, source=s["source"], tables=s["tables"],
                      events=s["events"], r_S=s["r_S"],
                      m_phi=s["phi"].T @ alpha, m_bias=float(alpha.sum()))
        s["m_cache"][kernel] = common, s["km"] @ alpha
    common, m = s["m_cache"][kernel]
    if kernel not in base["j_cache"]:
        alpha = _solve(base["kj"], R, s["t"])
        base["j_cache"][kernel] = dict(j_phi=s["phi"].T @ alpha,
                                      j_h=base["hbar"].T @ alpha, j_bias=float(alpha.sum()))
    joint = base["j_cache"][kernel]
    key = (kernel, projection)
    if key not in base["p_cache"]:
        H = base["H"]
        lam = projection * max(float(np.sum(H * H)), 1e-10)
        wp = _solve(H.T @ H, lam, H.T @ (m - m.mean()))
        base["p_cache"][key] = dict(kernel=kernel, projection=projection,
                                    state=base["state"], scale=base["scale"], **joint,
                                    p_h=wp, mu_h=base["mu"], mu_m=float(m.mean()))
    return join_head(common, base["p_cache"][key])


def fit_counts(base):
    return dict(m=len(base["patterns"]["m_cache"]), j=len(base["j_cache"]),
                p=len(base["p_cache"]))


def split_head(head):
    """Store common once per kernel and pickle all nine remainders together."""
    return head["common"], head["rest"]


def join_head(common, rest):
    _need(common["source"] == rest["state"]["source"]
          and common["kernel"] == rest["kernel"]
          and common["tables"][0] == rest["state"]["vocab"], "wrong source head pairing")
    return dict(common=common, rest=rest, kernel=rest["kernel"], projection=rest["projection"])


def target_basis(head, graphs, device="cpu"):
    """Local to this (source, unlabeled batch) worker, shared over its seeds."""
    common = head["common"]
    _, counts, sizes, o = _wl(graphs, common["tables"])
    raw, bf2, events = _project_events(common["events"], counts, sizes)
    return dict(source=common["source"], batch_key=_source_key(graphs),
                inputs=_pack(graphs, common["tables"][0], device), spec=common["events"],
                phi=_phi(counts), o=o, r_raw=raw, bf2=bf2, events=events)


def encode(head, graphs, device, frozen=None):
    """Run one GIN once per blind batch across all its fitted heads."""
    _determinism()
    common, rest = split_head(head)
    state = rest["state"]
    if frozen is None:
        frozen = target_basis(head, graphs, device)
    else:
        _need(common["source"] == frozen["source"] and frozen["batch_key"] == _source_key(graphs)
              and all(np.array_equal(a, frozen["spec"][k]) for k, a in common["events"].items()),
              "wrong source or batch in cached target basis")
    a, h = _evaluate(state, tuple(t.to(device) for t in frozen["inputs"]))
    return dict(model_key=state["model_key"], a=a, h=h, hbar=_unit(h), g=a / rest["scale"],
                r_S=common["r_S"], **{k: frozen[k] for k in ("phi", "o", "r_raw", "bf2", "events")})


def _check_batch(head, batch):
    _need(head["rest"]["state"]["model_key"] == batch["model_key"],
          "batch encoded by a different source model")


def predict(head, graphs, device):
    """Frozen source scores. No labels, changes to fitted objects or target fit."""
    batch = graphs if isinstance(graphs, dict) else encode(head, graphs, device)
    _check_batch(head, batch)
    c, r = split_head(head)
    m = batch["phi"] @ c["m_phi"] + c["m_bias"]
    j = batch["phi"] @ r["j_phi"] + batch["hbar"] @ r["j_h"] + r["j_bias"]
    p = (batch["hbar"] - r["mu_h"]) @ r["p_h"] + r["mu_m"]
    _finite(p, j, m, batch["g"], batch["o"], *batch["r_raw"].values())
    fields = ("g", "o", "a", "r_raw", "r_S", "h", "bf2", "events")
    return dict(p=p, j=j, m=m, **{name: batch[name] for name in fields})


def merge_head(head, w, tau=0.):
    """Compile a fixed, factored affine map. Flat coefficients are audit-only."""
    c, r = split_head(head)
    p, j, m = np.asarray(w, np.float64)
    return dict(h=np.zeros_like(r["p_h"]), hbar=p * r["p_h"] + j * r["j_h"],
                phi=j * r["j_phi"] + m * c["m_phi"],
                bias=p * (r["mu_m"] - r["mu_h"] @ r["p_h"])
                + j * r["j_bias"] + m * c["m_bias"] - tau,
                weights=(p, j, m), threshold=float(tau),
                projection=(r["mu_h"], r["p_h"], r["mu_m"]),
                joint=(r["j_phi"], r["j_h"], r["j_bias"]),
                pattern=(c["m_phi"], c["m_bias"]))


def apply_affine(model, u, phi):
    """Evaluate from deployment features alone, without candidate scores.

    Do not reassociate these FP64 reductions. In particular a rounded flat
    vector can lose an entire term when two channels share the same feature.
    """
    a, b, c = model["weights"]
    mu, P, mp = model["projection"]
    Jf, Ju, bj = model["joint"]
    M, bm = model["pattern"]
    tau = model["threshold"]
    _need(np.array_equal(model["h"], np.zeros_like(P))
          and np.array_equal(model["hbar"], a * P + b * Ju)
          and np.array_equal(model["phi"], b * Jf + c * M)
          and model["bias"] == a * (mp - mu @ P) + b * bj + c * bm - tau,
          "invalid affine coefficients")
    projected = (u - mu) @ P + mp
    joint = (phi @ Jf + u @ Ju) + bj
    pattern = phi @ M + bm
    if (a, b, c) == (.5, .5, 0.):
        score = (projected + joint) / 2.
    elif (a, b, c) == (1., 0., 0.):
        score = projected
    elif (a, b, c) == (0., 1., 0.):
        score = joint
    elif (a, b, c) == (0., 0., 1.):
        score = pattern
    else:
        score = (a * projected + b * joint) + c * pattern
    _finite(projected, joint, pattern, score, score - tau)
    return score - tau


def merged_scores(head, batch, w):
    """All selected thresholds are checked separately by risk.check_merge."""
    _check_batch(head, batch)
    return apply_affine(merge_head(head, w), batch["hbar"], batch["phi"])


def verify_merge(head, batch, w, tau, margin):
    merged = merged_scores(head, batch, w) - tau
    _finite(merged, margin)
    _need(np.array_equal(merged >= 0, np.asarray(margin) >= 0), "merged decision mismatch")
    return float(np.max(np.abs(merged - margin)))
