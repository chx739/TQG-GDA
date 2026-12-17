"""Role-local numerical entry points. Each fit owns its RNGs, model and optimizer."""

import hashlib
import math
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from nn11 import (
    assemble_strong,
    batch,
    new_host,
    predict,
    restore,
    snapshot,
    state_sha256,
    stream,
    synthetic_strong,
)
from nn11diag import collect_metrics, compare_deltas, gain_summary, gradients, propagation, summarize_layers
from spectrum11 import Bank, Response, gains, require, spectra, spectrum_summary


def digest(values):
    if values is None:
        return None
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def recipe(cfg, plan, key):
    require(key in cfg["keys"] and "Wrong" not in key and "Init" not in key, "training key")
    base = key.removeprefix("Strong_")
    track = "Main" if key == base else "Strong"
    arm = base.split("_")[0]
    if arm in ("Random", "Mean"):
        return track, arm, plan["training"]["lr"], 1
    row = next(r for r in plan["search"]["grid"] if r[arm.lower()] == base)
    return track, arm, row["lr"], row["kappa"]


def learning_rate(start, i, steps):
    return start * (0.1 + 0.45 * (1 + math.cos(math.pi * i / max(1, steps - 1))))


def optimizer(net, lr, initial=False):
    if initial:
        groups = net.parameters()
    else:
        decay = [p for p in net.parameters() if p.ndim > 1]
        free = [p for p in net.parameters() if p.ndim == 1]
        groups = [dict(params=decay), dict(params=free, weight_decay=0.0)]
    return torch.optim.AdamW(
        groups,
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=1e-4,
        amsgrad=False,
        foreach=False,
        fused=False,
    )


class Schedule:
    def __init__(self, cfg, graphs, source, seed, epochs, src=None, donor=None):
        self.ids = np.array([g["id"] for g in graphs], np.int64)
        self.size = len(graphs)
        require(len(set(self.ids)) == self.size and self.size > 0, "source graph ids")
        self.batches = math.ceil(self.size / 64)
        self.steps = epochs * self.batches
        self.src, self.donor = src, donor
        if src is not None:
            require(
                np.array_equal(src.ids, self.ids) and np.array_equal(src.n, [len(g["x"]) for g in graphs]),
                "unaligned spectra",
            )
        if donor is not None:
            require(not set(self.ids).intersection(donor.ids), "non-disjoint donor")
        self.rng = [stream(cfg, source, seed, i) for i in range(7)]
        self.queue = np.empty(0, np.int64)
        self.sorted_src = self.ids.argsort()
        if donor is not None:
            self.sorted_target = donor.ids.argsort()

    def target_draw(self, count):
        chunks = []
        while count:
            if not self.queue.size:
                self.queue = self.rng[5].permutation(self.sorted_target)
            chunks.append(self.queue[:count])
            self.queue = self.queue[count:]
            count -= len(chunks[-1])
        return np.concatenate(chunks)

    def epoch(self, epoch, arm, order=None):
        if order is None:
            order = self.rng[1 if arm == "Init" else 2].permutation(self.size)
        row = SimpleNamespace(order=order, alpha=None, source=None, target=None, signs=None)
        if arm == "Init":
            return row
        steps = (epoch - 1) * self.batches + np.arange(len(order)) // 64
        ramp = np.minimum(1.0, steps / max(1, math.ceil(0.2 * self.steps) - 1))
        row.alpha = self.rng[3].random(len(order)) * ramp
        if arm in ("Source", "Probe"):
            # Benchmark stress cases also draw from the complete source library.
            while True:
                row.source = self.rng[4].permutation(self.sorted_src)[: len(order)]
                if self.size == 1 or not np.any(row.source == order):
                    break
        if arm in ("Target", "Mean", "Random", "Probe"):
            row.target = self.target_draw(len(order))
        if arm in ("Random", "Probe"):
            groups = self.src.groups[order]
            row.offset = np.r_[0, groups.cumsum()]
            row.signs = self.rng[6].choice(np.array([-1, 1], np.int8), size=int(groups.sum()))
        return row

    def hashes(self, row):
        return dict(
            order_sha256=digest(self.ids[row.order]),
            alpha_sha256=digest(row.alpha),
            source_sha256=digest(None if row.source is None else self.ids[row.source]),
            target_sha256=digest(None if row.target is None else self.donor.ids[row.target]),
            sign_sha256=digest(row.signs),
        )

    def response(self, row, sl, arm, kappa, device, collect=True, trace=False):
        idx = row.order[sl]
        if arm == "Native" and not collect and not trace:
            return None, None
        bank = self.src if arm in ("Source", "Native") else self.donor
        j = idx if arm == "Native" else (row.source if arm == "Source" else row.target)[sl]
        signs = None
        if arm == "Random":
            signs = row.signs[row.offset[sl.start] : row.offset[min(sl.stop, len(row.order))]]
        flat, active, metrics = gains(
            self.src, idx, bank, j, row.alpha[sl], kappa, signs, mean=arm == "Mean", collect=collect
        )
        response = Response(self.src, idx, flat, active, device) if active.any() or trace else None
        return response, metrics


def update(net, opt, g, y, lr, initial, response=None, trace=False, gradient_batch=None):
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    traces = ([], []) if trace else (None, None)
    native = net(g, trace=traces[0])
    first = bce(native[0], y)
    detail = grad = None
    if initial:
        loss = first
        losses = torch.stack((first.detach(), first.detach()))
    else:
        replay = net(g, response, traces[1])
        second = bce(replay[0], y)
        if gradient_batch:
            grad = gradients(net, (first, second), gradient_batch, response is None or response.identity)
        if trace:
            detail = propagation(net, g, traces, native, replay)
        loss = 0.5 * first + 0.5 * second
        losses = torch.stack((first.detach(), second.detach()))
    loss.backward()
    opt.step()
    return losses, detail, grad


def _fit(
    cfg,
    plan,
    graphs,
    y,
    source,
    seed,
    key,
    device,
    smoke,
    init_state=None,
    src_spectra=None,
    donor_spectra=None,
    diagnostics=True,
):
    require(cfg["K"] == plan["K"] == 0 and source in range(4) and seed in cfg["seeds"], "task")
    require(y.shape == (len(graphs),) and y.dtype == np.int64 and np.isin(y, [0, 1]).all(), "source labels")
    initial = key == "Init"
    if initial:
        track, arm, lr, kappa = "Main", "Init", cfg["host"]["pretrain"]["lr"], 1
        net = new_host(cfg, source, seed, graphs=graphs)
        src = donor = None
        epochs = cfg["host"]["pretrain"]["epochs"]
    else:
        track, arm, lr, kappa = recipe(cfg, plan, key)
        net = restore(cfg, init_state, track, source, seed, graphs)
        src = Bank(src_spectra, source=True)
        require((donor_spectra is None) == (arm in ("Source", "Native")), "wrong donor route")
        donor = Bank(donor_spectra) if donor_spectra is not None else None
        epochs = plan["training"]["epochs"]
    if smoke:
        epochs = 2
    samples = (1, 2) if smoke else plan["diagnostics"]["epochs"]
    schedule = Schedule(cfg, graphs, source, seed, epochs, src, donor)
    start = snapshot(cfg, net, source, seed, "Strong_Init" if track == "Strong" else "Init")
    net.to(device).train()
    labels = torch.as_tensor(y, dtype=net.head.weight.dtype, device=device)
    opt = optimizer(net, lr, initial)
    diag = dict(key=key, track=track, steps=0, initial_sha256=state_sha256(start), epochs=[], samples=[])
    all_metrics, coverage = [], set()
    for epoch in range(1, epochs + 1):
        trace = diagnostics and not initial and epoch in samples
        row = schedule.epoch(epoch, arm)
        info = schedule.hashes(row)
        src_hash, tgt_hash = info.pop("source_sha256"), info.pop("target_sha256")
        info.update(epoch=epoch, steps=schedule.batches, donor_sha256=src_hash or tgt_hash)
        assigned = row.source if row.source is not None else row.target
        donors = set() if assigned is None else set(assigned.tolist())
        coverage.update(donors)
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        batch_layers, outputs, metrics = [], [], []
        for b in range(schedule.batches):
            sl = slice(b * 64, (b + 1) * 64)
            idx = row.order[sl]
            g = batch([graphs[i] for i in idx], device)
            eta = lr if initial else learning_rate(lr, diag["steps"], schedule.steps)
            if not b:
                info["lr_first"] = eta
            response = None
            if not initial:
                response, data = schedule.response(row, sl, arm, kappa, device, trace=trace)
                metrics.append(data)
            take_grad = trace and b == min(1, schedule.batches - 1)
            losses, detail, grad = update(
                net,
                opt,
                g,
                labels[torch.as_tensor(idx, device=device)],
                eta,
                initial,
                response,
                trace,
                b + 1 if take_grad else None,
            )
            totals += losses.double() * len(idx)
            diag["steps"] += 1
            if trace:
                batch_layers.append(detail[0])
                outputs.append(detail[1])
                if take_grad:
                    gradient = grad
        first, second = (totals / len(graphs)).tolist()
        require(math.isfinite(first) and math.isfinite(second), "nonfinite BCE")
        info.update(
            lr_last=eta, bce_native=first, bce_replay=None if initial else second, donors=len(donors)
        )
        diag["epochs"].append(info)
        all_metrics.extend(metrics)
        if trace:
            diag["samples"].append(
                dict(
                    epoch=epoch,
                    gain=gain_summary(metrics, donors),
                    layers=summarize_layers(batch_layers),
                    gradient=gradient,
                    **collect_metrics(outputs)
                )
            )
    if not initial:
        diag["overall"] = gain_summary(all_metrics, coverage)
        if kappa == 1:
            require(not diag["overall"]["clip_graphs"], "default clipping")
    state = snapshot(cfg, net, source, seed, key)
    diag["final_sha256"] = state_sha256(state)
    keys = list(dict(net.named_parameters()))
    a, b = (torch.cat([s["model"][k].flatten().double() for k in keys]) for s in (start, state))
    diag["drift"] = float((b - a).norm() / a.norm()) if a.norm() > 0 else None
    diag["drift_reason"] = None if diag["drift"] is not None else "zero initial norm"
    require(diag["steps"] == schedule.steps, "updates")
    return state, diag


def pretrain(cfg, plan, graphs, y, source, seed, device, smoke=False):
    return _fit(cfg, plan, graphs, y, source, seed, "Init", device, smoke)


def train_arm(
    cfg,
    plan,
    graphs,
    y,
    source,
    seed,
    key,
    init_state,
    src_spectra,
    donor_spectra,
    device,
    smoke=False,
    *,
    diagnostics=True
):
    require(key != "Init", "continuation expected")
    return _fit(
        cfg,
        plan,
        graphs,
        y,
        source,
        seed,
        key,
        device,
        smoke,
        init_state,
        src_spectra,
        donor_spectra,
        diagnostics,
    )


@torch.no_grad()
def probe(cfg, plan, graphs, source, seed, init_state, src_spectra, donor_spectra, smoke=False):
    track = init_state.get("track", "Strong")
    net = restore(cfg, init_state, track, source, seed, graphs).eval()
    src, donor = Bank(src_spectra, True), Bank(donor_spectra)
    epochs = 2 if smoke else plan["training"]["epochs"]
    spec = plan["diagnostics"]["init_probe"]
    sample_epochs = [1, 2] if smoke else spec["epochs"]
    kappas = spec["kappa"][track][cfg["batch"]]
    schedule = Schedule(cfg, graphs, source, seed, epochs, src, donor)
    samples = []
    for epoch in range(1, max(sample_epochs) + 1):
        row = schedule.epoch(epoch, "Probe")
        if epoch not in sample_epochs:
            continue
        hashes = schedule.hashes(row)
        observations = {k: [] for k in kappas}
        for start in range(0, len(graphs), 64):
            sl = slice(start, start + 64)
            g = batch([graphs[i] for i in row.order[sl]])
            traces = []
            net(g, trace=traces)
            for k in kappas:
                arms = ["Target", "Source"] + (["Mean", "Random"] if k == 1 else [])
                responses = {
                    arm: schedule.response(row, sl, arm, k, "cpu", collect=False)[0] for arm in arms
                }
                layers = []
                for _, m, *_ in traces:
                    # Direct FP64 comparison on the same native M at every kappa.
                    value = m.double()
                    delta = {
                        a: (r.apply(value)[0] - value if r else torch.zeros_like(value))
                        for a, r in responses.items()
                    }
                    controls = dict(mean=delta["Mean"], random=delta["Random"]) if k == 1 else None
                    layers.append(compare_deltas(g, value, delta["Target"], delta["Source"], controls))
                observations[k].append(layers)
        for k in kappas:
            samples.append(dict(epoch=epoch, kappa=k, layers=summarize_layers(observations[k]), **hashes))
    return dict(track=track, samples=samples)


def benchmark(cfg, plan, graphs, source, seed, key, src_spectra, donor_spectra, device):
    """One isolated synthetic load. The caller owns CUDA barriers and timing."""
    initial = key == "Init"
    if initial:
        track, arm, lr, kappa = "Main", "Init", 0.001, 1
        src = donor = None
    else:
        track, arm, lr, kappa = recipe(cfg, plan, key)
        src = Bank(src_spectra, True)
        require((donor_spectra is None) == (arm in ("Source", "Native")), "benchmark donor")
        donor = Bank(donor_spectra) if donor_spectra is not None else None
    if track == "Strong":
        net = restore(cfg, synthetic_strong(cfg, graphs, source, seed), "Strong", source, seed, graphs)
    else:
        net = new_host(cfg, source, seed, graphs=graphs)
    net.to(device).train()
    opt = optimizer(net, lr, initial)
    y = torch.arange(len(graphs), device=device).remainder(2).to(net.head.weight.dtype)
    schedule = Schedule(cfg, graphs, source, seed, 200 if initial else 100, src, donor)
    largest = np.argsort([-len(g["x"]) for g in graphs], kind="stable")[:64]
    tail = np.arange(len(graphs))[-(len(graphs) % 64 or 64) :]

    def run(steps=50, case="regular"):
        require(steps > 0 and case in ("largest", "tail", "regular"), "benchmark case")
        order = dict(largest=largest, tail=tail, regular=None)[case]
        total = torch.zeros(2, dtype=torch.float64, device=device)
        i = 0
        while i < steps:
            # Time full response work even on a single stress step after warm-up.
            row = schedule.epoch(1 if initial else 51, arm, order)
            for start in range(0, len(row.order), 64):
                sl = slice(start, start + 64)
                idx = row.order[sl]
                g = batch([graphs[j] for j in idx], device)
                response = None if initial else schedule.response(row, sl, arm, kappa, device)[0]
                rate = lr if initial else learning_rate(lr, i % schedule.steps, schedule.steps)
                loss, _, _ = update(
                    net, opt, g, y[torch.as_tensor(idx, device=device)], rate, initial, response
                )
                total += loss
                i += 1
                if i == steps:
                    break
        require(torch.isfinite(total).all(), "benchmark instability")
        return i

    return run
