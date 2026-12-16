"""GraphCPF-v10. Source-only bundles, blind inference and synthetic step timing."""
import copy
import json
import time

import numpy as np
import torch

from nn10 import Domain, Encoder, Recovery, Streams, Task, digest, snapshot
from nn10align import align, features, fit_probe
from nn10train import Updates, classification, conflicts, fit, predict, recovery, train_ssl


# One worker per process. Keep wall time outside deterministic payloads.
timings = {}


def configure():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)


def setting(spec):
    options = dict(target_weight=.5 if spec["base"] == "Full" else 1., rank=16,
                   target_epochs=100, classifier_lr=.001, mask_fraction=.3)
    key = spec["parameter"]
    if key not in options or options[key] == spec["value"]:
        raise ValueError("invalid search override")
    options[key] = spec["value"]
    return options


def load(module, state, device):
    module.load_state_dict(state)
    return module.to(device).requires_grad_(False)


class Run:
    def __init__(self, plan, ds, graphs, y, s, seed, device, synthetic, stats=None):
        configure()
        timings.clear()
        self.streams = Streams(ds, seed, s)
        self.data = Domain(ds, graphs, device, stats)
        self.device, self.y = device, y
        self.synthetic = synthetic
        self.epochs = 2 if synthetic else plan["epochs"]["classification"]
        self.grad_epochs = [1, 2] if synthetic else plan["classification"]["gradient_epochs"]
        self.diag = {k: {} for k in ("recovery", "alignment", "fits", "ssl", "probes",
                                    "gradient", "conflict")}
        self.pair = None
        self.eval_masks = {}

    def checkpoint(self, epoch):
        return {0: 0, 25: 1, 50: 1, 100: 2, 200: 4}[epoch] if self.synthetic else epoch

    def restore(self, state):
        return load(Recovery(self.data, self.streams), state, self.device)

    def measure(self, model, name, target=None, slot=4):
        data = self.data if target is None else target
        key = "source" if target is None else "target"
        if key not in self.eval_masks:
            self.eval_masks[key] = [(b, b.evaluation(self.streams, slot, r))
                                    for b in data.batches() for r in range(3)]
        self.diag["recovery"].setdefault(name, {})[key] = recovery(
            model, self.eval_masks[key], len(data.ids))

    def ssl(self, name, *args, **kwargs):
        start = time.perf_counter()
        states, stats = train_ssl(*args, **kwargs)
        timings[name] = time.perf_counter() - start
        self.diag["ssl"][name] = stats
        return states

    def probe(self, model, name):
        self.measure(model, name)
        theta, stats = fit_probe(features(model.encoder, self.data), self.y)
        self.diag["probes"][name] = dict(**stats, encoder=digest(model.encoder))
        return theta

    def rotate(self, key, left, right, target=None):
        start = time.perf_counter()
        q, rows = align(left, right, self.data, target)
        timings["alignment_"+key] = time.perf_counter() - start
        self.diag["alignment"][key] = rows
        return q

    def classify(self, name, encoder, q=None, first=None, **options):
        start = time.perf_counter()
        ticks = self.grad_epochs if name in ("Full", "DualSource", "NoAlign") else ()
        task, base, info, rows = fit(self.data, self.y, self.streams, self.epochs,
                                     encoder, q, first, diagnostics=ticks, **options)
        pair = (info["steps"], info["order"], info["head"])
        if self.pair is not None and pair != self.pair:
            raise ArithmeticError(f"classifier pairing failed {name}")
        self.pair = pair
        self.diag["fits"][name] = info
        timings[name] = time.perf_counter() - start
        if rows:
            self.diag["gradient"][name] = rows
            self.diag["conflict"][name] = conflicts(rows)
        return task, base


def source(plan, ds, graphs, y, s, seed, device, synthetic=False):
    run = Run(plan, ds, graphs, y, s, seed, device, synthetic)
    data, streams = run.data, run.streams
    ssl = run.diag["ssl"]
    model = Recovery(data, streams).to(device)
    init = copy.deepcopy(model.encoder)
    mapping = {0: "LinearInit", 25: "LinearS25", 50: "LinearS50", 100: "LinearS100",
               200: "LinearS"}
    ticks = {k: min(run.checkpoint(k), 2) if synthetic else k for k in mapping}
    states = run.ssl("S", model, data, streams, set(ticks.values()))
    paths = {name: states[ticks[k]] for k, name in mapping.items()}
    left = run.restore(paths["LinearS"]).encoder
    end = run.checkpoint(100)
    more = run.ssl("SS", model, data, streams, [end], continuation=True)
    paths["LinearSS"] = more[end]
    right = run.restore(paths["LinearSS"]).encoder
    probes = {name: run.probe(run.restore(st), name) for name, st in paths.items()}
    q = run.rotate("DualSource", left, right)
    sup, trained = run.classify("Supervised", init, rank=0)
    single, _ = run.classify("SourceOnly", left)
    dual, _ = run.classify("DualSource", right, q.to(device, torch.float32), left)
    for key, fraction in (("m15", .15), ("m50", .50)):
        alt = Recovery(data, streams).to(device)
        saved = run.ssl("S_"+key, alt, data, streams, [ticks[200]], fraction)
        stats = ssl["S_"+key]
        if any(stats[k] != ssl["S"][k] for k in ("order", "initial", "steps")):
            raise ArithmeticError("source pretraining pairing failed")
        paths[key] = saved[ticks[200]]
    state = dict(stats=data.stats, paths=paths, probes=probes, q=q, pair=run.pair,
                 sup=snapshot(sup), trained=snapshot(trained), single=snapshot(single),
                 dual=snapshot(dual), identity=streams.prefix, synthetic=synthetic)
    json.dumps(run.diag, allow_nan=False)
    return state, run.diag


def linear_predictions(encoder, data, theta):
    return (features(encoder, data) @ theta[:-1].numpy() + float(theta[-1])).tolist()


def target(plan, ds, state, graphs, targets, y, s, t, seed, device, synthetic=False):
    run = Run(plan, ds, graphs, y, s, seed, device, synthetic, state["stats"])
    data, streams = run.data, run.streams
    if (streams.prefix != state["identity"] or synthetic != state["synthetic"]
            or data.stats != state["stats"]):
        raise ValueError("source identity mismatch")
    run.pair = state["pair"]
    dest = Domain(ds, targets, device, data.stats)
    paths, ssl, out = state["paths"], run.diag["ssl"], {}
    left = run.restore(paths["LinearS"]).encoder
    extra = run.restore(paths["LinearSS"]).encoder
    for name, theta in state["probes"].items():
        model = run.restore(paths[name])
        run.measure(model, name, dest, t)
        out[name] = linear_predictions(model.encoder, dest, theta)
    sup = load(Task(streams, 0), state["sup"], device)
    trained = load(Encoder(data, streams), state["trained"], device)
    single = load(Task(streams, 16), state["single"], device)
    dual = load(Task(streams, 16), state["dual"], device)
    out["Supervised"] = predict(dest, sup, trained)
    out["SourceOnly"] = predict(dest, single, left)
    out["DualSource"] = predict(dest, dual, extra, state["q"].to(device, torch.float32))

    ticks = {k: run.checkpoint(k) for k in (25, 50, 100, 200)}
    states = run.ssl("T", run.restore(paths["LinearS"]), dest, streams,
                     set(ticks.values()), slot=t, continuation=True)
    for epoch, name in [(25, "LinearT25"), (50, "LinearT50"), (100, "LinearT")]:
        model = run.restore(states[ticks[epoch]])
        theta = run.probe(model, name)
        run.measure(model, name, dest, t)
        out[name] = linear_predictions(model.encoder, dest, theta)

    def classify(name, base, rotation=None, first=None, **options):
        task, fitted = run.classify(name, base, rotation, first, **options)
        out[name] = predict(dest, task, fitted, rotation)

    right = run.restore(states[ticks[100]]).encoder
    q = run.rotate("Full", left, right, dest).to(device, torch.float32)
    out["PostTransfer"] = predict(dest, single, right, q)
    classify("Finetune", right, rank=0)
    classify("TargetOnly", right, q)
    classify("NoAlign", right, first=left)
    classify("Full", right, q, left)
    classify("TargetNative", right)

    # Reuse only within an identical frozen path, with a fresh task per fit.
    cache = {(.30, 100): (left, right, q)}
    variants = plan["search"]["variants"]
    for name, spec in variants.items():
        options = setting(spec)
        fraction = options.pop("mask_fraction")
        epoch = options.pop("target_epochs")
        key = (fraction, epoch)
        if key not in cache:
            suffix = name.split("_")[1]
            if fraction != .30:
                a = run.restore(paths[suffix]).encoder
                track = run.ssl("T_"+suffix, run.restore(paths[suffix]), dest, streams,
                                [ticks[epoch]], fraction, t, True)
                stats = ssl["T_"+suffix]
                prefix = ssl["T"]["checkpoints"][str(ticks[epoch])]
                if any(stats[k] != prefix[k] for k in ("steps", "order")):
                    raise ArithmeticError("continuation pairing failed")
            else:
                a, track = left, states
            b = run.restore(track[ticks[epoch]]).encoder
            rot = run.rotate(suffix, a, b, dest).to(device, torch.float32)
            cache[key] = a, b, rot
        a, b, rot = cache[key]
        classify(name, b, rot, a if spec["base"] == "Full" else None, **options)
        run.diag["fits"][name]["variant"] = dict(spec)
    order = plan["core"] + plan["diagnostic_outputs"] + list(variants)
    if set(out) != set(order) or len(out) != 38 or not np.isfinite(list(out.values())).all():
        raise ArithmeticError("incomplete or invalid predictions")
    json.dumps(run.diag, allow_nan=False)
    return {k: out[k] for k in order}, run.diag


def bench(plan, ds, graphs, device, mode, warmup=5, steps=50):
    configure()
    if mode not in ("source", "continue", "single", "dual"):
        raise ValueError(mode)
    gpu = str(device).startswith("cuda")
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    data = Domain(ds, graphs, device)
    streams = Streams(ds, 0, 0)
    ssl = mode in ("source", "continue")
    slot, stream = (0, 3) if mode == "continue" else (4, 1)
    shuffle = streams.rng(stream, slot) if ssl else streams.rng(6)
    mask = streams.rng(stream+1, slot)
    if ssl:
        net = Recovery(data, streams).to(device)
    else:
        net = Task(streams, 16).to(device)
        right = Encoder(data, streams).to(device).requires_grad_(False)
        first = copy.deepcopy(right) if mode == "dual" else None
        q = torch.eye(128, device=device).repeat(4, 1, 1)
        labels = torch.arange(len(graphs), device=device) % 2
    updates = Updates(net.parameters(), .001, device)
    for count in [warmup, steps]:
        if gpu:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        while count:
            for b in data.batches(shuffle.permutation(len(graphs))):
                loss = (net(b, b.masking(.30, mask)) if ssl else
                        classification(net, b, labels.index_select(0, b.order), right, q, first, .5))
                updates.update(loss)
                count -= 1
                if not count:
                    break
            updates.check()
        if gpu:
            torch.cuda.synchronize(device)
    return dict(seconds=time.perf_counter()-start, steps=steps,
                peak_bytes=torch.cuda.max_memory_allocated(device) if gpu else 0)
