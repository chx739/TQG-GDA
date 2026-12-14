"""Shared edge encoder and graph head, paired training, and fixed-weight probes."""

import math
from torch import nn
from torch.nn import functional as F
from common import torch, np, require, tensor_sha, stats, clock, error, ARMS, PURE, corr

PROBES = ("DropD", "DropNu", "DropNuBias")


def paired(seed, source, n, epochs):
    init, order = np.random.SeedSequence([81011, seed, source, 7]).spawn(2)
    rng = np.random.default_rng(order)
    batches = np.stack([rng.permutation(n) for _ in range(epochs)])
    steps = epochs * math.ceil(n / 64)
    lr = np.array(
        [1e-5 + (0.001 - 1e-5) * (1 + math.cos(math.pi * j / max(1, steps - 1))) / 2 for j in range(steps)]
    )
    return int(init.generate_state(1, dtype=np.uint64)[0]) % (1 << 63), batches, lr


def pool(x, valid):
    mask = valid.reshape(*valid.shape, *([1] * (x.ndim - 2)))
    n = mask.sum(1)
    avg = x.masked_fill(~mask, 0.0).sum(1) / n.clamp_min(1)
    mx = x.masked_fill(~mask, -torch.inf).amax(1)
    return torch.cat([avg, torch.where(n > 0, mx, 0.0)], -1)


class Inputs:
    def __init__(self, g, source, target=None):
        self.s = source.cache
        self.t = target.cache if target else None
        self.device = self.s.device
        self.raw = g.raw.to(self.device)
        self.sizes = g.sizes
        self.starts = np.r_[0, self.sizes.cumsum()]
        self.a = torch.cat(g.a).float().to(self.device)

    def batch(self, ids, arm):
        n = self.sizes[ids]
        col = np.arange(max(1, int(n.max())))
        mask = col < n[:, None]
        idx = torch.as_tensor(np.where(mask, self.starts[ids, None] + col, 0), device=self.device)

        def take(x):
            return x[idx] if len(x) else x.new_zeros(*idx.shape, *x.shape[1:])

        s = None if arm == "Query" else take(self.s if arm == "Source32" else self.s[:, :16])
        t = None if arm in PURE else take(self.t)
        return self.raw[ids], take(self.a), torch.as_tensor(mask, device=self.device), s, t


class Head(nn.Module):
    def __init__(self, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.first = nn.Linear(384, 64)
        self.second = nn.Linear(64, 32)
        self.head = nn.Linear(576, 1)
        for layer in (self.first, self.second, self.head):
            nn.init.xavier_uniform_(layer.weight, generator=generator)
            nn.init.zeros_(layer.bias)

    def forward(self, batch, arm, probe=None, direct=False):
        raw, a, valid, s, t = batch
        h = F.linear(a, self.first.weight[:, :128], self.first.bias)
        if direct:
            h = self.first(F.pad(a, (0, 256)))
        u = self.second(F.gelu(h))
        own = pool(u, valid)

        def bank(block):
            if block is None or not block.shape[2]:
                return a.new_zeros(len(a), 128)
            dv, rho = block.split((256, 1), -1)
            if probe == "DropD":
                dv = F.pad(dv[..., 128:], (128, 0))
            if direct:
                z = self.first(torch.cat([a[:, :, None].expand_as(dv[..., :128]), dv], -1))
            else:
                z = h[:, :, None] + F.linear(dv, self.first.weight[:, 128:])
            delta = rho * (self.second(F.gelu(z)) - u[:, :, None])
            # Identical inputs imply a zero parameter gradient and exact zero response.
            delta = torch.where((dv == 0).all(-1, keepdim=True), 0.0, delta)
            nu = (1 - rho) * (u[:, :, None] - self.second.bias if probe == "DropNuBias" else u[:, :, None])
            if probe == "DropNu":
                nu = torch.zeros_like(nu)
            return torch.cat([pool(delta, valid), pool(nu, valid)], -1).mean(1)

        rs, rt = bank(s), bank(t)
        ref = rs if arm == "Source32" else (rs + rt) / 2
        return self.head(torch.cat([raw, own, ref], 1)).flatten(), (raw, own, rs, rt)


@torch.no_grad()
def infer(net, data, arm, probe=None, parts=False):
    logits = []
    pieces = []
    for start in range(0, len(data.raw), 64):
        idx = np.arange(start, min(start + 64, len(data.raw)))
        m, (raw, u, s, t) = net(data.batch(idx, arm), arm, probe)
        logits.append(m.double().cpu().numpy())
        if parts:
            a, b, d, n = net.head.weight[0].double().split((384, 64, 64, 64))
            pieces.append(
                torch.stack(
                    [
                        net.head.bias.double().expand(len(m)),
                        raw.double() @ a,
                        u.double() @ b,
                        s[:, :64].double() @ d / 2,
                        t[:, :64].double() @ d / 2,
                        s[:, 64:].double() @ n / 2,
                        t[:, 64:].double() @ n / 2,
                    ],
                    1,
                )
                .cpu()
                .numpy()
            )
    values = np.concatenate(logits)
    require(np.isfinite(values).all())
    return (values, np.concatenate(pieces)) if parts else values


def fit(data, y, arm, i, s, epochs):
    device = data.device
    start = clock(device)
    seed, orders, lr = paired(i, s, len(y), epochs)
    net = Head(seed)
    init = tensor_sha(net.state_dict())
    net.to(device)
    params = list(net.parameters())
    optimizer = torch.optim.AdamW(
        [dict(params=params[::2], weight_decay=1e-4), dict(params=params[1::2], weight_decay=0.0)],
        lr=0.001,
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
    )
    y = torch.as_tensor(y, dtype=torch.float32, device=device)
    j = 0
    trace = []
    for epoch, order in enumerate(orders):
        steps = []
        for begin in range(0, len(order), 64):
            ids = order[begin : begin + 64]
            optimizer.zero_grad(set_to_none=True)
            m, _ = net(data.batch(ids, arm), arm)
            loss = F.binary_cross_entropy_with_logits(m, y[ids])
            loss.backward()
            grads = [p.grad.norm() for p in params]
            for group in optimizer.param_groups:
                group["lr"] = float(lr[j])
            optimizer.step()
            steps.append(torch.stack([loss.detach() * len(ids), *grads]))
            if j == 0 and epochs == 100:
                require(bool(torch.isfinite(steps[0]).all()))
                print("FIRST BATCH", i, s, arm, "finite", torch.cuda.max_memory_allocated(), flush=True)
            j += 1
        row = torch.stack(steps)
        record = torch.stack(
            [row[:, 0].sum() / len(order), *row[:, 1:].mean(0), *(p.detach().norm() for p in params)]
        )
        require(bool(record.isfinite().all()), "training nonfinite")
        trace.append(record.tolist())
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    report = dict(
        arm=arm,
        seed=i,
        source=s,
        init=init,
        order=tensor_sha(dict(indices=orders)),
        epoch_indices=[tensor_sha(dict(indices=x)) for x in orders],
        lr=tensor_sha(dict(lr=lr)),
        steps=j,
        trace=trace,
        trace_fields=["BCE"]
        + [f"{kind}/{key}" for kind in ("step_mean_grad", "end_weight") for key in state],
        final=tensor_sha(state),
        source_logits=stats(infer(net, data, arm)),
        nonfinite=0,
        seconds=clock(device) - start,
        vram=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
    )
    return net, dict(state=state, report=report)


def contributions(net, m, pieces, g, banks):
    out = dict(
        reconstruction=error(pieces.sum(1), m, 1e-5),
        threshold_flips=int(((pieces.sum(1) > 0) != (m > 0)).sum()),
    )
    values = dict(zip("intercept raw self delta_S delta_T nu_S nu_T".split(), pieces.T))
    w = net.head.weight[0, 512:544].detach().cpu().double()
    b = net.second.bias.detach().cpu().double()
    for key in ("S", "T"):
        values["bias_" + key] = np.nan_to_num(1 - banks["T" + key].rho) * float(w @ b) / 2
    x, y = pieces[:, 3] + pieces[:, 5], pieces[:, 4] + pieces[:, 6]
    den = abs(x) + abs(y)
    out["cancellation"] = stats(1 - abs(x + y) / np.where(den, den, np.nan))
    for k, v in values.items():
        out[k] = dict(
            signed=stats(v),
            absolute=stats(abs(v)),
            edges=corr(v, g.sizes),
            rho_S=corr(v, banks["TS"].rho),
            rho_T=corr(v, banks["TT"].rho),
        )
    return {k: v.tolist() for k, v in values.items()}, out
