"""Fast exploratory 3x128 pure-source backbone tournament (Mutagenicity / NCI1 / PROTEINS Edge Shift)."""
import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit

REPO = Path("/root/autodl-tmp/TQG-GDA")
DATA_ROOT = Path("/root/autodl-tmp/datasets")


def load_dataset(name):
    raw = DATA_ROOT / name
    g = np.loadtxt(raw / f"{name}_graph_indicator.txt", dtype=np.int64) - 1
    u, v = (np.loadtxt(raw / f"{name}_A.txt", dtype=np.int64, delimiter=",") - 1).T
    x = np.loadtxt(raw / f"{name}_node_labels.txt", dtype=np.int64)
    y = np.loadtxt(raw / f"{name}_graph_labels.txt", dtype=np.int64)
    if name == "Mutagenicity":
        ea = np.loadtxt(raw / f"{name}_edge_labels.txt", dtype=np.int64)
        n_node_cls, n_edge_cls, cont = 14, 3, None
    elif name == "NCI1":
        x = x - 1
        ea, n_node_cls, n_edge_cls, cont = None, 37, 0, None
    elif name == "PROTEINS":
        y = y - 1
        cont = np.loadtxt(raw / f"{name}_node_attributes.txt", dtype=np.float64)
        if cont.ndim == 1:
            cont = cont[:, None]
        ea, n_node_cls, n_edge_cls = None, 3, 0
    else:
        raise ValueError(name)

    order = np.lexsort((v, u, g[u]))
    bounds = np.searchsorted(g, np.arange(g[-1] + 2))
    offsets = np.searchsorted(g[u[order]], np.arange(g[-1] + 2))
    graphs = []
    for i in range(len(y)):
        s0, s1 = bounds[i], bounds[i + 1]
        ix = order[offsets[i] : offsets[i + 1]]
        graphs.append(
            dict(
                x=x[s0:s1],
                edge_index=np.stack([u[ix], v[ix]]) - s0 if len(ix) else np.zeros((2, 0), dtype=np.int64),
                edge_attr=ea[ix] if ea is not None else None,
                cont=cont[s0:s1] if cont is not None else None,
            )
        )
    idx = [np.load(REPO / f"data/idx_{name}_{d}.npy") for d in range(4)]
    return graphs, y, idx, n_node_cls, n_edge_cls, cont is not None


def make_batch(graphs, device, cont_stats=None):
    xs, es, eas, cs, bidx, sizes = [], [], [], [], [], []
    off = 0
    for gi, g in enumerate(graphs):
        n = len(g["x"])
        xs.append(g["x"])
        es.append(g["edge_index"] + off)
        if g["edge_attr"] is not None:
            eas.append(g["edge_attr"])
        if g["cont"] is not None:
            mu, sd = cont_stats
            cs.append(((g["cont"] - mu) / sd).astype(np.float32))
        bidx.append(np.full(n, gi, dtype=np.int64))
        sizes.append(n)
        off += n
    x_t = torch.as_tensor(np.concatenate(xs), dtype=torch.long, device=device)
    e_t = torch.as_tensor(np.concatenate(es, axis=1), dtype=torch.long, device=device)
    ea_t = torch.as_tensor(np.concatenate(eas), dtype=torch.long, device=device) if eas else None
    c_t = torch.as_tensor(np.concatenate(cs, axis=0), dtype=torch.float32, device=device) if cs else None
    b_t = torch.as_tensor(np.concatenate(bidx), dtype=torch.long, device=device)
    return x_t, e_t, ea_t, c_t, b_t, sizes


def pool_tensor(h, bidx, sizes, mode):
    n_g = len(sizes)
    s_t = torch.as_tensor(sizes, dtype=h.dtype, device=h.device).unsqueeze(1)
    sums = torch.zeros((n_g, h.size(1)), dtype=h.dtype, device=h.device)
    sums.index_add_(0, bidx, h)
    if mode == "mean":
        return sums / s_t
    if mode == "sum":
        return sums
    if mode == "sum_sqrt":
        return sums / torch.sqrt(s_t)
    if mode == "max":
        return torch.stack([c.amax(dim=0) for c in h.split(sizes, dim=0)], dim=0)
    if mode == "mean_max":
        mx = torch.stack([c.amax(dim=0) for c in h.split(sizes, dim=0)], dim=0)
        return torch.cat([sums / s_t, mx], dim=1)
    if mode == "sum_sqrt_max":
        mx = torch.stack([c.amax(dim=0) for c in h.split(sizes, dim=0)], dim=0)
        return torch.cat([sums / torch.sqrt(s_t), mx], dim=1)
    if mode == "mean_sum_sqrt_max":
        mx = torch.stack([c.amax(dim=0) for c in h.split(sizes, dim=0)], dim=0)
        return torch.cat([sums / s_t, sums / torch.sqrt(s_t), mx], dim=1)
    raise ValueError(mode)


class LNGNN(nn.Module):
    def __init__(self, n_node_cls, n_edge_cls, has_cont, hidden=128, layers=3,
                 pool="mean_max", direct_msg=False, jk=False, norm="ln", train_eps=False):
        super().__init__()
        self.node_emb = nn.Embedding(n_node_cls, hidden)
        self.edge_emb = nn.Embedding(n_edge_cls, hidden) if n_edge_cls > 0 else None
        self.cont_proj = nn.Linear(1, hidden, bias=False) if has_cont else None
        self.direct_msg = direct_msg
        self.pool_mode = pool
        self.jk = jk
        self.norm_type = norm
        self.eps = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in range(layers)]) if train_eps else None
        self.mlps = nn.ModuleList()
        for _ in range(layers):
            if norm == "ln":
                self.mlps.append(nn.Sequential(
                    nn.Linear(hidden, hidden), nn.ReLU(),
                    nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                ))
            elif norm == "bn":
                self.mlps.append(nn.Sequential(
                    nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                    nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                ))
        mult = {"mean": 1, "sum": 1, "sum_sqrt": 1, "max": 1,
                "mean_max": 2, "sum_sqrt_max": 2, "mean_sum_sqrt_max": 3}[pool]
        feat_dim = hidden * mult * (layers if jk else 1)
        self.head = nn.Linear(feat_dim, 2)

    def feat(self, x_t, e_t, ea_t, c_t, b_t, sizes):
        h = self.node_emb(x_t)
        if self.cont_proj is not None:
            h = h + self.cont_proj(c_t)
        e_feat = self.edge_emb(ea_t) if (self.edge_emb is not None and ea_t is not None) else None
        src, dst = e_t
        pooled = []
        for li, mlp in enumerate(self.mlps):
            agg = torch.zeros_like(h)
            if src.numel() > 0:
                if e_feat is not None:
                    msg = F.relu(h[src] + e_feat)
                elif self.direct_msg:
                    msg = h[src]
                else:
                    msg = F.relu(h[src])
                agg.index_add_(0, dst, msg)
            c = (1.0 + self.eps[li]) * h if self.eps is not None else h
            h = mlp(c + agg)
            if self.jk:
                pooled.append(pool_tensor(h, b_t, sizes, self.pool_mode))
        if self.jk:
            return torch.cat(pooled, dim=1)
        return pool_tensor(h, b_t, sizes, self.pool_mode)

    def forward(self, x_t, e_t, ea_t, c_t, b_t, sizes):
        return self.head(self.feat(x_t, e_t, ea_t, c_t, b_t, sizes))


def fit_lr_fp64(X, y, C=1.0):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = X.shape[1]
    def obj(w):
        z = X @ w[:d] + w[d]
        loss = np.logaddexp(0.0, z).sum() - (y * z).sum() + 0.5 / C * (w[:d] @ w[:d])
        p = expit(z) - y
        grad = np.empty_like(w)
        grad[:d] = X.T @ p + w[:d] / C
        grad[d] = p.sum()
        return loss, grad
    res = minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-6})
    return res.x


def eval_logits(logits, y):
    pred = (logits > 0.0).astype(np.int64)
    acc = float((pred == y).mean() * 100.0)
    nll = float((np.logaddexp(0.0, logits) - y * logits).mean())
    return acc, nll


G_STATE = None


def worker_init(ds_name, gpu_index):
    global G_STATE
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    G_STATE = load_dataset(ds_name)


def run_job(job):
    cfg_name, cfg, s, seed = job
    graphs, y_all, idx, n_node_cls, n_edge_cls, has_cont = G_STATE
    device = torch.device("cuda:0")
    src_ids = idx[s]
    src_graphs = [graphs[i] for i in src_ids]
    src_y = y_all[src_ids]

    cont_stats = None
    if has_cont:
        all_c = np.concatenate([g["cont"] for g in src_graphs], axis=0)
        mu = all_c.mean(axis=0)
        sd = np.maximum(all_c.std(axis=0), 1e-6)
        cont_stats = (mu, sd)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    model = LNGNN(
        n_node_cls, n_edge_cls, has_cont,
        hidden=128, layers=3,
        pool=cfg["pool"],
        direct_msg=cfg.get("direct_msg", False),
        jk=cfg.get("jk", False),
        norm=cfg.get("norm", "ln"),
        train_eps=cfg.get("train_eps", False),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 1e-4))
    bs = cfg.get("bs", 128)
    milestones = (60, 100, 200)
    max_ep = max(milestones)

    # Pre-build eval batches for all 4 domains
    dom_batches = {}
    for d in range(4):
        d_graphs = [graphs[i] for i in idx[d]]
        dom_batches[d] = (make_batch(d_graphs, device, cont_stats), y_all[idx[d]])

    res = {}
    n_src = len(src_graphs)
    for ep in range(1, max_ep + 1):
        model.train()
        perm = rng.permutation(n_src)
        for st in range(0, n_src, bs):
            sub = perm[st : st + bs]
            b_graphs = [src_graphs[k] for k in sub]
            b_y = torch.as_tensor(src_y[sub], dtype=torch.long, device=device)
            batch = make_batch(b_graphs, device, cont_stats)
            opt.zero_grad(set_to_none=True)
            out = model(*batch)
            loss = F.cross_entropy(out, b_y)
            loss.backward()
            opt.step()

        if ep in milestones:
            model.eval()
            with torch.no_grad():
                feats = {}
                r0_logits = {}
                for d in range(4):
                    batch, _ = dom_batches[d]
                    f_d = model.feat(*batch)
                    lg_d = model.head(f_d)
                    feats[d] = f_d.detach().cpu().numpy().astype(np.float64)
                    r0_logits[d] = (lg_d[:, 1] - lg_d[:, 0]).detach().cpu().numpy().astype(np.float64)
            # Fit frozen FP64 LR on source (L2 C=1.0, RMS-scaled to mean RMS 1.0)
            rms = max(float(np.sqrt(np.mean(feats[s] ** 2))), 1e-6)
            w_lr = fit_lr_fp64(feats[s] / rms, src_y, C=1.0)
            ep_out = {}
            for t in range(4):
                if t == s:
                    continue
                yt = dom_batches[t][1]
                acc0, nll0 = eval_logits(r0_logits[t], yt)
                lr_lg = (feats[t] / rms) @ w_lr[:-1] + w_lr[-1]
                acc1, nll1 = eval_logits(lr_lg, yt)
                ep_out[t] = (acc0, nll0, acc1, nll1)
            res[ep] = ep_out
    return cfg_name, s, seed, res


CONFIGS = {
    "LN_GINE_MeanMax_wd1e4":        dict(pool="mean_max", wd=1e-4, norm="ln"),
    "LN_GINE_SumSqrt_wd1e4":        dict(pool="sum_sqrt", wd=1e-4, norm="ln"),
    "LN_GINE_SumSqrtMax_wd1e4":     dict(pool="sum_sqrt_max", wd=1e-4, norm="ln"),
    "LN_GINE_MeanSumSqrtMax_wd1e4": dict(pool="mean_sum_sqrt_max", wd=1e-4, norm="ln"),
    "LN_GINE_MeanSumSqrtMax_wd1e3": dict(pool="mean_sum_sqrt_max", wd=1e-3, norm="ln"),
    "LN_GINE_JK_SumSqrt_wd1e4":     dict(pool="sum_sqrt", jk=True, wd=1e-4, norm="ln"),
    "LN_Direct_SumSqrtMax_wd1e4":   dict(pool="sum_sqrt_max", direct_msg=True, wd=1e-4, norm="ln"),
    "SEGA128_BN_JK_Sum_wd0":        dict(pool="sum", jk=True, norm="bn", train_eps=True, direct_msg=True, wd=0.0),
    "SEGA128_BN_JK_SumSqrt_wd1e4":  dict(pool="sum_sqrt", jk=True, norm="bn", train_eps=True, direct_msg=True, wd=1e-4),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["Mutagenicity", "NCI1", "PROTEINS"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    jobs = [(cname, cfg, s, seed) for cname, cfg in CONFIGS.items() for s in range(4) for seed in range(5)]
    acc = {cname: {ep: {} for ep in (60, 100, 200)} for cname in CONFIGS}
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("spawn"),
        initializer=worker_init,
        initargs=(args.dataset, args.gpu),
    ) as pool:
        for cname, s, seed, res in pool.map(run_job, jobs, chunksize=1):
            for ep, ep_out in res.items():
                for t, vals in ep_out.items():
                    acc[cname][ep].setdefault((s, t), []).append(vals)

    summary = []
    for cname in CONFIGS:
        for ep in (60, 100, 200):
            dirs = sorted(acc[cname][ep])
            r0_accs, r0_nlls, lr_accs, lr_nlls = [], [], [], []
            per_dir_r0, per_dir_lr = {}, {}
            for d in dirs:
                arr = np.array(acc[cname][ep][d])  # (5, 4)
                r0_accs.append(arr[:, 0].mean())
                r0_nlls.append(arr[:, 1].mean())
                lr_accs.append(arr[:, 2].mean())
                lr_nlls.append(arr[:, 3].mean())
                per_dir_r0[f"{d[0]}->{d[1]}"] = round(float(arr[:, 0].mean()), 2)
                per_dir_lr[f"{d[0]}->{d[1]}"] = round(float(arr[:, 2].mean()), 2)
            summary.append(dict(
                dataset=args.dataset, config=cname, epoch=ep,
                r0_acc=round(float(np.mean(r0_accs)), 4),
                r0_nll=round(float(np.mean(r0_nlls)), 4),
                lr_acc=round(float(np.mean(lr_accs)), 4),
                lr_nll=round(float(np.mean(lr_nlls)), 4),
                per_dir_r0=per_dir_r0,
                per_dir_lr=per_dir_lr,
            ))
    elapsed = round(time.monotonic() - t0, 2)
    Path(args.out).write_text(json.dumps(dict(dataset=args.dataset, elapsed_s=elapsed, rows=summary), indent=2))
    print(f"DONE {args.dataset} elapsed={elapsed}s")
    top = sorted(summary, key=lambda r: max(r["r0_acc"], r["lr_acc"]), reverse=True)[:10]
    for r in top:
        print(f"  {r['config']:30s} ep={r['epoch']:3d} | R0={r['r0_acc']:6.2f}% (NLL {r['r0_nll']:.3f}) | LR={r['lr_acc']:6.2f}% (NLL {r['lr_nll']:.3f})")


if __name__ == "__main__":
    main()
