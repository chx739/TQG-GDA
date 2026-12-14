"""Directed, padded graph-pair blocks. Only actual query edges enter the cache."""

import warnings
from dataclasses import dataclass
from torch.nn.utils.rnn import pad_sequence
from common import torch, np, require, stats, corr, tensor_sha, sha, encode, P
from geometry import retrieve


def recover(v, x, y, w, m, s):
    scale = (x.square() + 2 * abs(x * m) + s).clamp_min(1)
    bad = (v < -1e-10 * scale).any(-1)
    count = int(bad.sum())
    peak = 0.0
    if count:
        i, j = bad.nonzero(as_tuple=True)
        for a, b in zip(i.tolist(), j.tolist()):
            direct = w[a, b] @ (x[a, b] - y[a]).square()
            peak = max(peak, float(abs(direct - v[a, b]).max()))
            v[a, b] = direct
        require(bool((v[bad] >= 0).all()))
    return v.clamp_min(0), dict(clipped=int((v < 0).sum()), recomputed=count, peak=peak)


def moments(x, y, q, r, tx, ty, mask, scale, kernel, query_mask=None):
    # q and r are [pair, edge, endpoint, channel], types are [u,v,bond].
    require(x.dtype == y.dtype == q.dtype == r.dtype == torch.float64 and scale > 0)

    def equal(a, b):
        return (a == b) | (a < 0) | (b < 0)

    a, b = tx[:, :, None, :], ty[:, None, :, :]
    common = mask[:, None, :] & equal(a[..., 2], b[..., 2])
    if query_mask is not None:
        common = common & query_mask[:, :, None]
    direct = common & equal(a[..., 0], b[..., 0]) & equal(a[..., 1], b[..., 1])
    reverse = common & equal(a[..., 0], b[..., 1]) & equal(a[..., 1], b[..., 0])
    compatible = direct | reverse
    if kernel == "TypeRef":
        k = compatible.double()
    else:
        require(kernel == "Full")

        def cost(z, ok):
            return ((q[:, :, None] - z[:, None]).square().sum(-1).sum(-1) / 2).masked_fill(~ok, torch.inf)

        k = (1 - torch.minimum(cost(r, direct), cost(r.flip(2), reverse)) / scale).clamp_min(0)
    z = k.sum(-1, keepdim=True)
    valid = z > 0
    w = k / torch.where(valid, z, 1.0)
    rho = k.amax(-1, keepdim=True) if k.shape[-1] else z
    m, s = w @ y, w @ y.square()
    d = torch.where(valid, x - m, 0.0)
    v = torch.where(valid, x.square() - 2 * x * m + s, 0.0)
    v, audit = recover(v, x, y, w, m, s)
    var = s - m.square()
    diff = abs(v - d.square() - var)
    audit["variance_abs"] = float(diff.max()) if diff.numel() else 0.0
    audit["variance_rel"] = audit["variance_abs"] / max(1.0, float(abs(var).max()) if var.numel() else 0.0)
    audit["row_sum"] = float(abs(w.sum(-1, keepdim=True) - valid.double()).max()) if z.numel() else 0.0
    require(
        audit["variance_rel"] < 1e-10 and audit["row_sum"] < 1e-10 and bool(torch.isfinite(v).all()),
        str(audit),
    )
    ok = valid.squeeze(-1)
    has = compatible.any(-1)
    strength = rho.squeeze(-1)
    diag = torch.stack(
        [
            has,
            ok,
            strength,
            1 - strength,
            (k > 0).sum(-1),
            torch.where(ok, 1 / w.square().sum(-1), torch.nan),
            d.norm(dim=-1),
            v.norm(dim=-1),
            abs(v - d.square()).sum(-1),
            ~has,
            has & ~ok,
        ],
        -1,
    )
    return torch.cat([d, v, rho], -1), diag, audit, w


FIELDS = "compatible support rho unmatched positive effective d_norm v_norm variance incompatible truncated".split()


def average(x, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=axis)


def thirds(sizes, ids):
    return dict(zip(("small", "mid", "large"), np.array_split(np.lexsort((ids, sizes)), 3)))


@dataclass
class Bank:
    cache: torch.Tensor
    neighbors: np.ndarray
    distance: np.ndarray
    rho: np.ndarray
    vectors: np.ndarray
    report: dict

    def mutual(self, other):
        reverse = [set(row[:16]) for row in other.neighbors]
        self.report["mutual16"] = stats(
            [[int(i in reverse[j]) for j in row[:16]] for i, row in enumerate(self.neighbors)]
        )


def table(g, h, order, dist, edge, pairs):
    n, k = order.shape
    sizes = g.sizes
    refs = h.sizes[order]
    count = np.bincount(order.ravel(), minlength=len(h.ids))
    gap = dist[:, 16] - dist[:, 15] if dist.shape[1] > 16 else []
    ties = np.diff(dist, axis=1) == 0
    result = dict(
        queries=n,
        empty=int((sizes == 0).sum()),
        neighbors=k,
        distances=stats(dist[:, :k]),
        edge_ratio=stats(refs / np.where(sizes[:, None], sizes[:, None], np.nan)),
        selected=stats(count),
        distinct=int((count > 0).sum()),
        tie=stats(ties[:, :k]),
        gap=stats(gap),
        boundary_ties=stats(np.asarray(gap) == 0),
    )
    top = pairs[:, :16]
    rho = top[:, :, 2]
    x = np.broadcast_to(np.log1p(sizes[:, None]), rho.shape)
    y = np.log1p(refs[:, :16])
    result["size_association"] = {
        key: corr(rho, z) for key, z in dict(query=x, reference=y, gap=abs(x - y)).items()
    }
    rows = average(top, 1)
    result["thirds"] = {
        name: dict(n=len(ii), rho=stats(rows[ii, 2]), coverage=stats(rows[ii, 1]))
        for name, ii in thirds(sizes, g.ids).items()
    }
    result["metrics"] = {
        name: dict(graph=stats(rows[:, j]), pairs=stats(top[:, :, j]), edge=stats(edge[:, :16, j]))
        for j, name in enumerate(FIELDS)
    }
    result["zero_support"] = int((edge[:, :, 1] == 0).sum())
    return result, rows[:, 2]


def build(g, h, scales, role, kernel, device):
    order, dist = retrieve(g, h, scales, 32 if role[1] == "S" and kernel == "Full" else 16)
    n, k = order.shape
    require(k > 0)

    def pad(domain):
        return [
            pad_sequence(values, batch_first=True).to(device)
            for values in (domain.a, domain.q, domain.types)
        ]

    left, right = pad(g), pad(h)
    sizes = g.sizes
    hs = h.sizes
    cache = torch.empty((int(sizes.sum()), k, 257), device=device)
    diags = []
    pairs = []
    vectors = []
    audits = []
    step = P["settings"]["pair_chunk"] // k
    pos = 0
    for i in range(0, n, step):
        j = min(n, i + step)
        l = np.repeat(np.arange(i, j), k)
        r = order[i:j].flatten()
        a, b = int(sizes[l].max()), int(hs[r].max())
        valid = torch.as_tensor(np.arange(b) < hs[r, None], device=device)
        x, q, tx = [u[l, :a] for u in left]
        y, z, ty = [u[r, :b] for u in right]
        query_mask = torch.as_tensor(np.arange(a) < sizes[l, None], device=device)
        block, diag, audit, _ = moments(x, y, q, z, tx, ty, valid, scales[-1], kernel, query_mask)
        audits.append(audit)
        take = torch.as_tensor(np.arange(a) < sizes[i:j, None], device=device)
        real = block.reshape(j - i, k, a, 257).transpose(1, 2)[take]
        m = len(real)
        cache[pos : pos + m] = real.float()
        pos += m
        diags.append(diag.reshape(j - i, k, a, len(FIELDS)).transpose(1, 2)[take].cpu().numpy())
        # Each row is one graph pair. Keep unsupported edges in its denominator.
        mask = take[:, None, :, None]
        pairs.append(
            average(diag.view(j - i, k, a, len(FIELDS)).masked_fill(~mask, torch.nan).cpu().numpy(), 2)
        )
        first = block.view(j - i, k, a, 257)[:, :16]
        d, v, rho = first.split((128, 128, 1), -1)
        vec = torch.stack((d, d * rho, v), -2).masked_fill(~mask[..., None], 0.0).sum(2)
        denom = torch.as_tensor(np.where(sizes[i:j], sizes[i:j], np.nan), device=device)
        vectors.append((vec / denom[:, None, None, None]).mean(1).cpu().numpy())
    require(pos == len(cache))
    report, rho = table(g, h, order, dist, np.concatenate(diags), np.concatenate(pairs))
    report["numerics"] = {
        key: (sum if key in ("clipped", "recomputed") else max)(a[key] for a in audits) for key in audits[0]
    }
    report["namespace"] = sha(
        encode(
            [
                g.identity(),
                h.identity(),
                role,
                kernel,
                scales,
                "fp64->fp32",
                np.asarray(h.ids)[order].tolist(),
            ]
        )
    )
    report["cache"] = tensor_sha({str(i): c for i, c in enumerate(cache.split(1024))})
    return Bank(cache, order, dist, rho, np.concatenate(vectors), report)


def cosine(x, y):
    a, b = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    return dict(
        norm_left=a if np.isfinite(a) else None,
        norm_right=b if np.isfinite(b) else None,
        cosine=float(x @ y / (a * b)) if np.isfinite(a + b) and min(a, b) > 1e-12 else None,
    )


def sign(banks):
    vec = {r: average(b.vectors, 0) for r, b in banks.items()}
    out = {key: cosine(vec["ST"][j], vec["TS"][j]) for j, key in enumerate(("d", "rho_d", "v"))}
    out["mixed"] = cosine((vec["SS"][0] + vec["ST"][0]) / 2, (vec["TS"][0] + vec["TT"][0]) / 2)
    out["role_norms"] = {
        r: [float(np.linalg.norm(x)) if np.isfinite(x).all() else None for x in v] for r, v in vec.items()
    }
    out["coverage"] = {
        r: dict(
            valid=int(np.isfinite(b.rho).sum()),
            total=len(b.rho),
            support=b.report["metrics"]["support"]["graph"],
        )
        for r, b in banks.items()
    }
    return out
