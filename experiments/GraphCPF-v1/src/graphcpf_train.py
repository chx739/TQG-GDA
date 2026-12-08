"""Source-only training and paired GraphCPF adaptation."""
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F

from graphcpf_core import extract_coordinates, recovery, sample_masks
from graphcpf_data import batch_graphs
from graphcpf_model import Composition, SourceGINE


def configure_torch(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is unavailable")


def make_source(plan):
    return SourceGINE([len(vocab) for vocab in plan["node_categories"]],
                      [len(vocab) for vocab in plan["edge_categories"]], plan["source_train"]["hidden_dim"])


def train_source(graphs, labels, plan, seed, device):
    settings = plan["source_train"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_source(plan).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    y = torch.as_tensor(labels, device=device)
    trace = []
    for _ in range(settings["epochs"]):
        permutation = rng.permutation(len(graphs))
        total_ce = 0.0
        for start in range(0, len(graphs), settings["batch_size"]):
            ids = permutation[start:start + settings["batch_size"]]
            graph = batch_graphs([graphs[i] for i in ids], device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(graph), y[torch.as_tensor(ids, device=device)])
            loss.backward()
            optimizer.step()
            total_ce += float(loss.detach()) * len(ids)
        trace.append(total_ce / len(graphs))
    model.freeze()
    coordinates = extract_coordinates(model, graphs, plan["graphcpf"], seed, device)
    return {"model": {name: value.cpu() for name, value in model.state_dict().items()},
            "coordinates": coordinates.state_dict(), "source_ce": trace}


def shuffled_batches(size, batch_size, rng):
    while True:
        order = rng.permutation(size)
        for start in range(0, size, batch_size):
            yield tuple(order[start:start + batch_size].tolist())


def sample_source_batch(size, count, rng):
    # Shuffle independently of either loader. Cycle only when a batch exceeds the entire source set.
    ids = []
    while len(ids) < count:
        ids.extend(rng.permutation(size)[:count - len(ids)].tolist())
    return tuple(ids)


@dataclass(frozen=True)
class PairedStep:
    source: tuple
    target: tuple
    source_alt: tuple
    source_masks: tuple
    target_masks: tuple
    source_alt_masks: tuple


class PairedSchedule:
    def __init__(self, source_graphs, target_graphs, settings, seed_sequence):
        self.source = source_graphs
        self.target = target_graphs
        self.batch_size = settings["batch_size"]
        self.ratio = settings["mask_ratio"]
        self.steps_per_epoch = max(math.ceil(len(self.source) / self.batch_size),
                                   math.ceil(len(self.target) / self.batch_size))
        self.rng = [np.random.default_rng(seed) for seed in seed_sequence.spawn(6)]

    def epoch(self):
        source_rng, target_rng, alt_rng, mask_rng, target_mask_rng, alt_mask_rng = self.rng
        source_batches = shuffled_batches(len(self.source), self.batch_size, source_rng)
        target_batches = shuffled_batches(len(self.target), self.batch_size, target_rng)
        for _ in range(self.steps_per_epoch):
            source = next(source_batches)
            target = next(target_batches)
            alternative = sample_source_batch(len(self.source), len(target), alt_rng)
            yield PairedStep(
                source, target, alternative,
                sample_masks([self.source[i] for i in source], self.ratio, mask_rng),
                sample_masks([self.target[i] for i in target], self.ratio, target_mask_rng),
                sample_masks([self.source[i] for i in alternative], self.ratio, alt_mask_rng),
            )


def make_adapter(plan, coordinates):
    return Composition(len(coordinates.centers), plan["graphcpf"]["R"],
                       plan["source_train"]["hidden_dim"], [len(vocab) for vocab in plan["edge_categories"]])


def pair_modules(coordinates, plan, seed_sequence, device):
    torch.manual_seed(int(seed_sequence.generate_state(1, dtype=np.uint64)[0]))
    initial = make_adapter(plan, coordinates).to(device)
    return {"B": initial, "C": deepcopy(initial)}


def adapted_logits(model, module, coordinates, graph, hidden):
    residual = coordinates.sigma * module(coordinates.code(hidden), graph)
    return model.classify(hidden + residual, graph.sizes)


def batch_slices(count, size):
    return [slice(start, min(start + size, count)) for start in range(0, count, size)]


def accumulate_pair(model, modules, coordinates, source, target, y, step, settings, micro_batch_size, device):
    source_batches = []
    for part in batch_slices(len(step.source), micro_batch_size):
        ids = step.source[part]
        graph = batch_graphs([source[i] for i in ids], device)
        with torch.no_grad():
            hidden = model.node_representations(graph)
        source_batches.append((graph, hidden, y[torch.as_tensor(ids, device=device)], step.source_masks[part]))

    records = {}
    first_count = sum(map(bool, step.source_masks))
    for variant, graphs, ids, masks in (
        ("B", source, step.source_alt, step.source_alt_masks),
        ("C", target, step.target, step.target_masks),
    ):
        module = modules[variant]
        second_count = sum(map(bool, masks))
        branches = bool(first_count) + bool(second_count)
        branch_weight = settings["lambda_rec"] / branches if branches else 0.
        source_ce = 0.
        first_mse = 0. if first_count else None
        second_mse = 0. if second_count else None
        for graph, hidden, labels, source_masks in source_batches:
            logits = adapted_logits(model, module, coordinates, graph, hidden)
            ce = F.cross_entropy(logits, labels) * (len(labels) / len(step.source))
            source_ce += float(ce.detach())
            first = recovery(model, module, coordinates, graph, source_masks, hidden)
            loss = ce
            if first is not None:
                first = first * (sum(map(bool, source_masks)) / first_count)
                first_mse += float(first.detach())
                loss = ce + branch_weight * first
            loss.backward()
        for part in batch_slices(len(ids), micro_batch_size):
            graph = batch_graphs([graphs[i] for i in ids[part]], device)
            second = recovery(model, module, coordinates, graph, masks[part])
            if second is not None:
                second = second * (sum(map(bool, masks[part])) / second_count)
                second_mse += float(second.detach())
                (branch_weight * second).backward()
        rec_mse = sum(term for term in (first_mse, second_mse) if term is not None) / branches if branches else 0.
        records[variant] = source_ce, first_mse, second_mse, rec_mse
    return records


@torch.no_grad()
def evaluate(model, modules, coordinates, graphs, batch_size, device):
    logits = {variant: [] for variant in ("A", *modules)}
    residuals = {variant: [] for variant in modules}
    ratios = {variant: [] for variant in modules}
    occupancy = torch.zeros(len(coordinates.centers), device=device)
    for start in range(0, len(graphs), batch_size):
        graph = batch_graphs(graphs[start:start + batch_size], device)
        hidden = model.node_representations(graph)
        codes = coordinates.code(hidden)
        logits["A"].extend(model.classify(hidden, graph.sizes).cpu().tolist())
        used = torch.zeros_like(occupancy).index_add(0, codes[0].flatten(), codes[1].flatten())
        occupancy += used
        norms = hidden.norm(dim=1)
        positive = norms > 0
        for variant, module in modules.items():
            residual = coordinates.sigma * module(codes, graph)
            logits[variant].extend(model.classify(hidden + residual, graph.sizes).cpu().tolist())
            magnitude = residual.norm(dim=1)
            residuals[variant].extend(magnitude.cpu().tolist())
            defined = positive | (magnitude == 0)
            ratio = magnitude[defined] / torch.where(positive[defined], norms[defined], 1)
            ratios[variant].extend(ratio.cpu().tolist())

    def summary(values):
        return {"mean": float(np.mean(values)), "median": float(np.median(values)), "max": max(values)} if values else None

    diagnostics = {
        "primitive_coverage": int((occupancy > 0).sum()),
        "primitive_mass": (occupancy / occupancy.sum()).cpu().tolist(),
        "models": {variant: {"residual_norm": summary(residuals[variant]),
                             "relative_residual_norm": summary(ratios[variant]),
                             "undefined_relative_norm_nodes": len(residuals[variant]) - len(ratios[variant])}
                   for variant in modules},
    }
    return logits, diagnostics


def adapt_pair(model, coordinates, source, labels, target, plan, seed, source_id, target_id, device):
    settings = plan["graphcpf"]
    init_seed, schedule_seed = np.random.SeedSequence([seed, source_id, target_id, 3141]).spawn(2)
    modules = pair_modules(coordinates, plan, init_seed, device)
    schedule = PairedSchedule(source, target, settings, schedule_seed)
    steps = schedule.steps_per_epoch
    total_steps = settings["epochs"] * steps
    optimizers = {variant: torch.optim.AdamW(module.parameters(), lr=settings["lr"],
                                             weight_decay=settings["weight_decay"])
                  for variant, module in modules.items()}
    schedulers = {variant: torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps, settings["lr_min"])
                  for variant, optimizer in optimizers.items()}
    errors = {}
    for name, graphs in (("source", source), ("target", target)):
        initial, _ = evaluate(model, modules, coordinates, graphs, settings["batch_size"], device)
        errors[name] = {variant: float(np.max(np.abs(np.asarray(initial["A"]) - initial[variant])))
                        for variant in modules}
    if any(not error < 1e-6 for domain in errors.values() for error in domain.values()):
        raise ArithmeticError("GraphCPF zero-initialized logits differ from the source model")

    y = torch.as_tensor(labels, device=device)
    traces = {variant: [] for variant in modules}
    micro_batch_size = settings["batch_size"]
    for epoch in range(settings["epochs"]):
        records = {variant: [] for variant in modules}
        for step in schedule.epoch():
            while True:
                for optimizer in optimizers.values():
                    optimizer.zero_grad(set_to_none=True)
                try:
                    losses = accumulate_pair(model, modules, coordinates, source, target, y, step,
                                             settings, micro_batch_size, device)
                except torch.cuda.OutOfMemoryError:
                    if device != "cuda" or micro_batch_size == 1:
                        raise
                else:
                    break
                # Retry the same paired step and masks before either optimizer has advanced.
                micro_batch_size = max(1, micro_batch_size // 2)
                for optimizer in optimizers.values():
                    optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            for variant, optimizer in optimizers.items():
                optimizer.step()
                records[variant].append((*losses[variant], optimizer.param_groups[0]["lr"]))
                schedulers[variant].step()
        for variant, records_for_variant in records.items():
            names = ("source_ce", "first_recovery_mse", "second_recovery_mse", "recovery_mse", "learning_rate")
            summary = {"epoch": epoch + 1, "steps": steps, "micro_batch_size": micro_batch_size}
            for name, values in zip(names, zip(*records_for_variant)):
                valid = [value for value in values if value is not None]
                summary[name] = float(np.mean(valid)) if valid else None
                if name in ("first_recovery_mse", "second_recovery_mse"):
                    summary[f"{name}_valid_steps"] = len(valid)
            traces[variant].append(summary)

    _, source_diag = evaluate(model, modules, coordinates, source, settings["batch_size"], device)
    logits, target_diag = evaluate(model, modules, coordinates, target, settings["batch_size"], device)
    diagnostics = {"zero_init_max_abs_error": errors, "tau": coordinates.tau,
                   "primitive_count": len(coordinates.centers), "steps_per_epoch": steps,
                   "optimizer_steps": total_steps, "trajectory": traces,
                   "final": {"source": source_diag, "target": target_diag}}
    fitted = {"coordinates": coordinates.to("cpu").state_dict(),
              "adapters": {variant: {name: value.cpu() for name, value in module.state_dict().items()}
                           for variant, module in modules.items()}}
    return logits, diagnostics, fitted
