"""Train ablations on the exact v1 paired step stream and measure isolated gradients."""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from diag_common import decision_basis, node_cosine, variant_parameters
from graphcpf_core import masked_representations
from graphcpf_data import batch_graphs
from graphcpf_model import Composition
from graphcpf_train import PairedSchedule, batch_slices, evaluate, make_adapter


class EdgeOnly(Composition):
    def __init__(self, centers, channels, hidden, vocabularies):
        super().__init__(centers, channels, hidden, vocabularies)
        self.W1 = nn.Linear(channels, hidden, bias=False)

    def forward(self, codes, graph):
        edges, _ = self.fields(codes, graph.edge_index, graph.edge_attr)
        return self.W2(F.gelu(self.W1(edges.to(self.W1.weight.dtype))))


class NodeMLP(nn.Module):
    def __init__(self, coordinates, hidden):
        super().__init__()
        self.register_buffer("mu", coordinates.mu)
        self.register_buffer("sigma", coordinates.sigma)
        self.W1 = nn.Linear(hidden, hidden, bias=False)
        self.W2 = nn.Linear(hidden, hidden, bias=False)
        nn.init.zeros_(self.W2.weight)

    def forward(self, hidden):
        return self.W2(F.gelu(self.W1((hidden - self.mu) / self.sigma)))


def make_modules(plan, coordinates, spec, paired, init_seed, device):
    torch.manual_seed(int(init_seed.generate_state(1, dtype=np.uint64)[0]))
    architecture = spec.get("architecture", "composition")
    hidden = plan["source_train"]["hidden_dim"]
    if architecture == "edge":
        initial = EdgeOnly(len(coordinates.centers), spec["R"], hidden,
                           [len(vocab) for vocab in plan["edge_categories"]])
    elif architecture == "node":
        initial = NodeMLP(coordinates, hidden)
    elif architecture == "composition":
        initial = make_adapter(plan, coordinates)
    else:
        raise ValueError(f"unknown architecture {architecture}")
    initial = initial.to(device)
    return {"B": initial, "C": deepcopy(initial)} if paired else {"B": initial}


def output_delta(module, coordinates, states, graph):
    if isinstance(module, NodeMLP):
        return module(states)
    return module(coordinates.code(states), graph)


def recovery_loss(delta, target, counts, spec, q):
    error = delta - target
    node_loss = spec.get("full_weight", 1.) * error.square().mean(dim=1)
    if spec.get("projected_weight", 0.):
        projected = (error @ q).square().mean(dim=1)
        node_loss = node_loss + spec["projected_weight"] * projected
    return torch.stack([group.mean() for group in node_loss.split(counts)]).mean()


@dataclass(frozen=True)
class RecoveryBatch:
    graph: object
    hidden: torch.Tensor
    masks: tuple
    share: float


@dataclass(frozen=True)
class SourceBatch:
    recovery: RecoveryBatch
    labels: torch.Tensor
    share: float


def make_batches(model, graphs, ids, masks, micro, device):
    count = sum(map(bool, masks))
    for part in batch_slices(len(ids), micro):
        graph = batch_graphs([graphs[i] for i in ids[part]], device)
        with torch.no_grad():
            hidden = model.node_representations(graph)
        local_masks = masks[part]
        yield RecoveryBatch(graph, hidden, local_masks, sum(map(bool, local_masks)) / count if count else 0.)


def classification_term(model, module, coordinates, source):
    batch = source.recovery
    delta = output_delta(module, coordinates, batch.hidden, batch.graph)
    logits = model.classify(batch.hidden + coordinates.sigma * delta, batch.graph.sizes)
    loss = F.cross_entropy(logits, source.labels) * source.share
    return loss, delta


def recovery_term(model, module, coordinates, batch, spec, q):
    with torch.no_grad():
        masked, positions = masked_representations(model, coordinates, batch.graph, batch.masks)
        target = (batch.hidden[positions] - masked[positions]) / coordinates.sigma
    delta = output_delta(module, coordinates, masked, batch.graph)[positions]
    loss = recovery_loss(delta, target, [len(mask) for mask in batch.masks if mask], spec, q) * batch.share
    return loss, delta


def weights(spec, first, second):
    active = (bool(first) and not spec.get("second_branch_only", False), bool(second))
    count = sum(active)
    return tuple(spec["lambda_rec"] / count if enabled else 0. for enabled in active)


def collect_gradients(model, module, coordinates, first, second, spec, q, second_weight):
    """Differentiate fresh forward graphs without touching parameter .grad or optimizer state."""
    groups = variant_parameters(module)
    parameters = [value for group in groups.values() for value in group]
    names = ("cls", "rec1", "rec2")
    sums = {name: [torch.zeros_like(p) for p in parameters] for name in names}
    out_energy = {name: torch.zeros(2, dtype=torch.float64, device=q.device) for name in names}
    terms = {
        "cls": (classification_term(model, module, coordinates, batch) for batch in first),
        "rec1": (recovery_term(model, module, coordinates, batch.recovery, spec, q)
                 for batch in first if batch.recovery.share),
        "rec2": (recovery_term(model, module, coordinates, batch, spec, q) for batch in second if batch.share),
    }
    for name, chunks in terms.items():
        for loss, output in chunks:
            *partials, out_grad = torch.autograd.grad(loss, (*parameters, output), allow_unused=True,
                                                      retain_graph=False)
            for total, partial in zip(sums[name], partials):
                if partial is not None:
                    total.add_(partial)
            if out_grad is not None:
                gradient = out_grad.double()
                out_energy[name] += torch.stack(((gradient @ q.double()).square().sum(), gradient.square().sum()))

    def stats(vectors):
        cls, rec1, rec2 = vectors
        cls_norm = cls.norm().item()
        cosines = {}
        for key, left, right in (("cls_rec1", cls, rec1), ("cls_rec2", cls, rec2), ("rec1_rec2", rec1, rec2)):
            cosine = node_cosine(left, right).item()
            cosines[key] = cosine if np.isfinite(cosine) else None
        return {"norms": dict(zip(names, (cls_norm, rec1.norm().item(), rec2.norm().item()))),
                "weighted_rec2_to_cls_norm_ratio": second_weight * rec2.norm().item() / cls_norm if cls_norm else None,
                "cosine": cosines}

    def flattened(parts):
        return [torch.cat([p.reshape(-1).double() for p in sums[name][parts]]) for name in names]

    by_module = {}
    start = 0
    for key, values in groups.items():
        stop = start + len(values)
        by_module[key] = stats(flattened(slice(start, stop)))
        start = stop
    fraction = {}
    for name, energy in out_energy.items():
        projected, total = energy.sqrt().tolist()
        fraction[name] = projected / total if total else None
    return {"overall": stats(flattened(slice(None))), "modules": by_module,
            "output_delta_decision_gradient_norm_fraction": fraction, "lambda_eff_rec2": second_weight}


def update_gradients(model, module, coordinates, first, second, spec, q, first_weight, second_weight):
    ce_total = 0.
    rec1_total, rec2_total = None, None
    for source in first:
        ce, _ = classification_term(model, module, coordinates, source)
        ce_total += ce.detach().item()
        loss = ce
        if first_weight and source.recovery.share:
            rec1, _ = recovery_term(model, module, coordinates, source.recovery, spec, q)
            rec1_total = (rec1_total or 0.) + rec1.detach().item()
            loss = ce + first_weight * rec1
        loss.backward()
    if second_weight:
        for batch in second:
            if batch.share:
                rec2, _ = recovery_term(model, module, coordinates, batch, spec, q)
                rec2_total = (rec2_total or 0.) + rec2.detach().item()
                (second_weight * rec2).backward()
    return {"CE": ce_total, "rec1": rec1_total, "rec2": rec2_total}


def paired_step(model, modules, coordinates, source, target, labels, step, spec, q, micro, device, *, measure=False):
    first = [SourceBatch(batch, labels[torch.as_tensor(step.source[part], device=device)],
                         len(step.source[part]) / len(step.source))
             for batch, part in zip(make_batches(model, source, step.source, step.source_masks, micro, device),
                                    batch_slices(len(step.source), micro))]
    first_available = any(batch.recovery.share for batch in first)
    records = {}
    for name, module in modules.items():
        graphs, ids, masks = ((source, step.source_alt, step.source_alt_masks) if name == "B"
                             else (target, step.target, step.target_masks))
        first_weight, second_weight = weights(spec, first_available, any(masks))
        second = make_batches(model, graphs, ids, masks, micro, device) if second_weight or measure else ()
        if measure:
            records[name] = collect_gradients(model, module, coordinates, first, second, spec, q, second_weight)
        else:
            records[name] = update_gradients(model, module, coordinates, first, second, spec, q, first_weight,
                                             second_weight)
    return records


@torch.no_grad()
def predict(model, modules, coordinates, graphs, size, device):
    if not any(isinstance(module, NodeMLP) for module in modules.values()):
        logits, _ = evaluate(model, modules, coordinates, graphs, size, device)
        return logits
    logits = {name: [] for name in ("A", *modules)}
    for part in batch_slices(len(graphs), size):
        graph = batch_graphs(graphs[part], device)
        h = model.node_representations(graph)
        logits["A"].extend(model.classify(h, graph.sizes).cpu().tolist())
        for name, module in modules.items():
            delta = output_delta(module, coordinates, h, graph)
            logits[name].extend(model.classify(h + coordinates.sigma * delta, graph.sizes).cpu().tolist())
    return logits


@dataclass
class TrainingResult:
    modules: dict
    optimizers: dict
    logits: dict
    probes: list
    initial_errors: dict
    trace: list


def train_variant(model, coordinates, source, labels, target, plan, spec, paired, probe_epochs,
                  seed, source_id, target_id, device):
    settings = plan["graphcpf"]
    batch_size = settings["batch_size"]
    init_seed, schedule_seed = np.random.SeedSequence([seed, source_id, target_id, 3141]).spawn(2)
    modules = make_modules(plan, coordinates, spec, paired, init_seed, device)
    schedule = PairedSchedule(source, target, settings, schedule_seed)
    total_steps = settings["epochs"] * schedule.steps_per_epoch
    optimizers = {key: torch.optim.AdamW(module.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
                  for key, module in modules.items()}
    schedulers = {key: torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps, settings["lr_min"])
                  for key, optimizer in optimizers.items()}
    initial_errors = {}
    for name, graphs in (("source", source), ("target", target)):
        logits = predict(model, modules, coordinates, graphs, batch_size, device)
        initial_errors[name] = {key: float(abs(np.asarray(logits[key]) - logits["A"]).max()) for key in modules}
        if any(not value < 1e-6 for value in initial_errors[name].values()):
            raise ArithmeticError(f"variant zero initialization differs from frozen A on {name}")

    q = decision_basis(model)[2]
    labels = torch.as_tensor(labels, dtype=torch.long, device=device)
    micro = batch_size
    trace, probes = [], []
    for epoch in range(1, settings["epochs"] + 1):
        epoch_losses = {key: [] for key in modules}
        for index, step in enumerate(schedule.epoch()):
            probe = index == 0 and epoch in probe_epochs
            while True:
                for optimizer in optimizers.values():
                    optimizer.zero_grad(set_to_none=True)
                try:
                    records = paired_step(model, modules, coordinates, source, target, labels, step,
                                          spec, q, micro, device)
                except torch.cuda.OutOfMemoryError:
                    if device != "cuda" or micro == 1:
                        raise
                else:
                    break
                micro = max(1, micro // 2)
                for optimizer in optimizers.values():
                    optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            if probe:
                # A probe OOM may change only the probe microbatch size. The actual
                # gradients and optimizer schedule used for this step are already fixed.
                probe_micro = micro
                while True:
                    try:
                        measured = paired_step(model, modules, coordinates, source, target, labels, step,
                                               spec, q, probe_micro, device, measure=True)
                    except torch.cuda.OutOfMemoryError:
                        if device != "cuda" or probe_micro == 1:
                            raise
                    else:
                        break
                    probe_micro = max(1, probe_micro // 2)
                    torch.cuda.empty_cache()
                probes.append({"epoch": epoch, "step_in_epoch": 1, "arms": measured})
            for key, optimizer in optimizers.items():
                records[key]["lr"] = optimizer.param_groups[0]["lr"]
                epoch_losses[key].append(records[key])
                optimizer.step()
                schedulers[key].step()
        trace.append({"epoch": epoch, "steps": schedule.steps_per_epoch, "micro_batch_size": micro,
                      "arms": {key: {name: float(np.mean(values)) if values else None
                                     for name in ("CE", "rec1", "rec2", "lr")
                                     for values in [[row[name] for row in rows if row[name] is not None]]}
                               for key, rows in epoch_losses.items()}})
    logits = predict(model, modules, coordinates, target, batch_size, device)
    return TrainingResult(modules, optimizers, {key: logits[key] for key in modules}, probes, initial_errors, trace)
