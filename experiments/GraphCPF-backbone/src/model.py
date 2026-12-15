from assets import *
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn
import torch._dynamo


def messages(h, edge_index, edge, direct):
    src, dst = edge_index
    z = h[src]
    if edge is not None:
        require(not direct)
        z = z + edge
    return h + torch.zeros_like(h).index_add(0, dst, z if direct else z.relu())


class Model(original.SourceGINE):
    def __init__(self, arm, seed, rows=None):
        spec = A["variants"][arm]
        w = spec["width"]
        torch.random.default_generator.manual_seed(seed)
        super().__init__([len(C["node_categories"])], [3] if M else [], w)
        self.direct = spec["message"] == "GIN"
        if P_DATA:
            v = torch.cat([x[:, 1] for x, _, _ in rows]) if rows else torch.zeros(1, dtype=torch.double)
            self.register_buffer("moments", torch.stack([v.mean(), v.std(correction=0).clamp_min(1e-6)]))
            self.projection = nn.Linear(1, w, bias=False)
        if spec["layers"] == 3:
            self.layers.append(
                nn.Sequential(nn.Linear(w, w), nn.ReLU(), nn.Linear(w, w), nn.LayerNorm(w), nn.ReLU())
            )

    def encode_inputs(self, g):
        v = self.nodes(g.x[:, :1].long(), None)
        if P_DATA:
            v = v + self.projection(((g.x[:, 1:2] - self.moments[0]) / self.moments[1]).float())
        return v

    def node_representations(self, g):
        h = self.encode_inputs(g)
        edge = self.edges(g.edge_attr.discrete, None)
        for layer in self.layers:
            h = layer(messages(h, g.edge_index, edge, self.direct))
        return h


def schedule(i, s, n, epochs):
    rng = np.random.default_rng([i, s] if P_DATA else i)
    return np.stack([rng.permutation(n) for _ in range(epochs)])


def train(net, rows, y, order, device, bench=False):
    net.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    labels = torch.tensor(y, dtype=torch.long, device=device)
    start = monotonic()
    times = []
    for epoch, ix in enumerate(order):
        total = 0
        for j in range(0, len(rows), 64):
            then = monotonic()
            ids = ix[j : j + 64]
            g = batch([rows[k] for k in ids], device)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(g), labels[ids])
            loss.backward()
            opt.step()
            total += loss.detach() * len(ids)
            if bench:
                torch.cuda.synchronize()
                times.append(monotonic() - then)
        ce = float(total / len(rows))
        require(np.isfinite(ce))
    elapsed = monotonic() - start
    info = dict(
        seconds=elapsed,
        steps=len(order) * ((len(rows) + 63) // 64),
        last_ce=ce,
        peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
    )
    if bench:
        samples = times[(len(rows) + 63) // 64 :]
        info.update(mean_step=np.mean(samples), slowest_step=max(samples))
    require(all(torch.isfinite(p).all() for p in net.parameters()), "training nonfinite")
    net.cpu()
    return info


@torch.no_grad()
def forward(net, rows):
    vectors = []
    margins = []
    stat = np.zeros(4)
    for j in range(0, len(rows), 64):
        g = batch(rows[j : j + 64])
        if not M:
            z = net.encode_inputs(g)[g.edge_index[0]].double()
            stat += [
                z.numel(),
                int((z < 0).sum()),
                float(z.square().sum()),
                float(z.clamp_max(0).square().sum()),
            ]
        h = net.node_representations(g)
        logits = net.classify(h, g.sizes).double()
        margins.extend((logits[:, 1] - logits[:, 0]).tolist())
        vectors.extend(v.double().numpy() for v in h.split(g.sizes))
    m = np.stack([v.mean(0) for v in vectors])
    b = dict(
        m=m,
        x=np.stack([v.max(0) for v in vectors]),
        h=m * np.sqrt(np.array(list(map(len, vectors)))[:, None]),
        d=np.stack([v.std(0) for v in vectors]),
    )
    require(all(np.isfinite(v).all() for v in [*b.values(), np.array(margins)]))
    diag = (
        {}
        if M
        else dict(
            negative=stat[1] / max(1, stat[0]),
            negative_energy=stat[3] / stat[2] if stat[2] else 0.0,
            norm=np.sqrt(stat[2]),
        )
    )
    return b, margins, diag


def features(b, scales=None):
    require(all(np.isfinite(v).all() for v in b.values()))
    if scales is None:
        rms = {k: max(1e-6, float(np.sqrt(np.mean(v * v)))) for k, v in b.items()}
        scales = {k: rms["m"] / v for k, v in rms.items()}
    xs = {
        a: np.column_stack([b[k] * scales[k] for k in keys])
        for a, keys in dict(R1="m", R2="x", R3="mx", R5="h", R16="hd").items()
    }
    if b["m"].shape[1] == 128:
        xs["R5_energy"] = xs["R5"] * np.sqrt(0.5)
    require(all(np.isfinite(x).all() for x in xs.values()))
    return xs, scales


def objective(theta, X, y):
    u = X @ theta
    w = theta.copy()
    w[-1] = 0
    value = np.logaddexp(0, np.where(y == 1, -u, u)).sum() + 0.5 * w @ theta
    grad = X.T @ (expit(u) - y) + w
    require(np.isfinite(value) and np.isfinite(grad).all())
    return value, grad


def fit(b, y):
    require(set(y) == {0, 1})
    xs, scales = features(b)
    heads = {}
    diag = {}
    for key, x in xs.items():
        X = np.column_stack([x, np.ones(len(x))])
        r = minimize(
            objective,
            np.zeros(X.shape[1]),
            args=(X, y),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=1000, ftol=1e-12, gtol=1e-6),
        )
        require(
            r.success
            and r.nit < 1000
            and np.isfinite(r.x).all()
            and np.isfinite(r.jac).all()
            and np.isfinite(r.fun),
            str(r.message),
        )
        heads[key] = r.x.tolist()
        diag[key] = dict(
            steps=r.nit,
            loss=float(r.fun),
            norm=float(np.linalg.norm(r.x[:-1])),
            second_moment=float((x * x).sum(1).mean()),
            quantiles=np.quantile(X @ r.x, [0, 0.1, 0.5, 0.9, 1]).tolist(),
        )
    return dict(scales=scales, heads=heads), diag


def predict(b, r0, state):
    xs, _ = features(b, state["scales"])
    return dict(R0=r0, **{k: (xs[k] @ w[:-1] + w[-1]).tolist() for k, w in state["heads"].items()})


def replay(arm, i, rows, state):
    net = Model(arm, i, rows)
    if P_DATA:
        require(torch.equal(net.moments, state["moments"]), "moments")
    net.load_state_dict(state)
    _, margin, _ = forward(net.freeze(), rows)
    if M:
        ref = original.SourceGINE([14], [3], A["variants"][arm]["width"])
        ref.load_state_dict(state)
        ref.freeze()
        native = torch.cat([ref(batch(rows[j : j + 64])).double() for j in range(0, len(rows), 64)])
        err = float(np.max(np.abs((native[:, 1] - native[:, 0]).numpy() - margin)))
        require(err < 1e-6)
        return err
    return sha(encode(margin))
