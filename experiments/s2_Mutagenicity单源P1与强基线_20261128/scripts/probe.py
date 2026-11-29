"""P1 source-only diagnostic of residual class effects inside the observed stratum."""
from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import helmert
from scipy.optimize import minimize

from cela.pipeline import orders
from cela.structure import NUM_TOKENS


SHARED = "shared_linear"
INTERACTION = "shared_linear_plus_class_centered_interaction"


@dataclass
class Choices:
    """One graph. Each segment lists all legal candidates of a non-singleton choice."""
    gid: str
    label: int
    sizes: np.ndarray       # includes singleton steps, across all of this graph's orders
    features: np.ndarray    # one row per distinct frozen feature vector per block
    rows: np.ndarray        # segment candidate -> feature row
    base: np.ndarray        # frozen shared + token score, relative to this segment's choice
    starts: np.ndarray      # start of each multi-candidate segment
    segments: np.ndarray    # segment index per candidate
    chosen: np.ndarray      # index of selected candidate in each segment

    def losses(self, weights, *, gradient=False):
        """Exact per-choice NLL and, optionally, the gradient of its sum."""
        if not len(self.starts):
            return np.empty(0), np.zeros_like(weights) if gradient else None
        correction = np.einsum("ij,j->i", self.features, weights, dtype=np.float64)
        logits = self.base + (correction[self.rows] - correction[self.rows[self.chosen]][self.segments])
        maxima = np.maximum.reduceat(logits, self.starts)
        mass = np.exp(logits - maxima[self.segments])
        totals = np.add.reduceat(mass, self.starts)
        losses = maxima + np.log(totals)  # chosen relative logit is zero
        if not gradient:
            return losses, None
        residual = mass / totals[self.segments]
        residual[self.chosen] -= 1.
        row_grad = np.bincount(self.rows, weights=residual, minlength=len(self.features))
        grad = np.einsum("i,ij->j", row_grad, self.features, dtype=np.float64)
        return losses, grad


@torch.no_grad()
def _collect(model, graph, label, seed, phase, count):
    features, rows, base, sizes, chosen_positions = [], [], [], [], []
    offset = 0

    def observe(layout, pair, scores, removed, marks):
        nonlocal offset
        # A stratum fixes the coarse pair, path category AND bond type. Prior
        # steps delete an unordered pair for every mark, including other marks.
        live = np.ones(len(layout.group), dtype=bool)
        frozen = scores.detach().cpu().numpy()
        candidates = []
        for row, mark in zip(removed, marks, strict=True):
            legal = np.flatnonzero(live & (layout.group == layout.group[row]))
            sizes.append(len(legal))
            if len(legal) > 1:
                candidates.append(legal)
                chosen_positions.append(np.searchsorted(legal, row))
                base.append(frozen[legal, mark] - frozen[row, mark])
            live[row] = False
        if not candidates:
            return
        used, inverse = np.unique(np.concatenate(candidates), return_inverse=True)
        # In CELA's [pair, context, mark, token] feature, context and mark are
        # constant over this denominator. Their optimal ridge weights are zero.
        pair_values = pair.detach().cpu().numpy()[used]
        tokens = np.eye(NUM_TOKENS, dtype=pair_values.dtype)[layout.token[used]]
        values = np.concatenate((pair_values, tokens), axis=1)
        # Equivalent pairs often share representations. Store their feature row
        # once, preserving every candidate's multiplicity and original base score.
        keys = values.view(np.dtype((np.void, values.strides[0]))).ravel()
        _, first, feature_index = np.unique(keys, return_index=True, return_inverse=True)
        features.append(values[first])
        rows.append(offset + feature_index[inverse])
        offset += len(first)

    for order in orders(graph, seed, phase, count):
        model.trace(graph, order, observe_block=observe)
    sizes = np.asarray(sizes, dtype=np.int64)
    lengths = sizes[sizes > 1]
    starts = np.cumsum(lengths) - lengths
    return Choices(graph.id, label, sizes,
                   np.concatenate(features) if features else np.empty((0, 3 * model.hidden + NUM_TOKENS)),
                   np.concatenate(rows) if rows else np.empty(0, dtype=np.int64),
                   np.concatenate(base) if base else np.empty(0), starts,
                   np.repeat(np.arange(len(lengths)), lengths),
                   starts + np.asarray(chosen_positions, dtype=np.int64))


def _fit(graphs, classes, dimension, interaction, l2):
    active = [graph for graph in graphs if len(graph.starts)]
    choices = sum(len(graph.starts) for graph in active)
    if not choices:
        return None, dict(status="no_effective_training_choices")
    # Orthonormal contrasts enforce sum_c delta_c = 0, with exactly the same
    # ridge as the norm of the shared vector plus all centered class vectors.
    contrasts = helmert(classes).T if interaction else np.empty((classes, 0))
    design = np.column_stack((np.ones(classes), contrasts))

    def objective(flat):
        parameters = flat.reshape(design.shape[1], dimension)
        effective = design @ parameters
        nll, grad = 0., np.zeros_like(effective)
        for graph in active:
            loss, derivative = graph.losses(effective[graph.label], gradient=True)
            nll += loss.sum()
            grad[graph.label] += derivative
        loss = nll / choices + .5 * l2 * np.dot(flat, flat)
        return loss, (design.T @ grad / choices).ravel() + l2 * flat

    initial = np.zeros(design.shape[1] * dimension)
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
                   options=dict(ftol=1e-12, gtol=1e-7, maxiter=300))
    info = dict(status="ok" if fit.success else "solver_failure", iterations=int(fit.nit),
                message=str(fit.message))
    if not fit.success:
        return None, info
    if not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
        raise FloatingPointError("nonfinite fitted probe")
    parameters = fit.x.reshape(design.shape[1], dimension)
    info.update(objective=float(fit.fun), mean_choice_nll=float(fit.fun - .5 * l2 * (fit.x @ fit.x)),
                shared_weights=parameters[0].tolist())
    if interaction:
        info["centered_class_weights"] = (contrasts @ parameters[1:]).tolist()
    return design @ parameters, info


def _coverage(graphs, total, multi):
    return dict(graphs=graphs, choices=total, multicandidate_choices=multi,
                multicandidate_fraction=multi / total if total else None,
                single_candidate_choices=total-multi, single_candidate_nll=0. if total > multi else None)


def _bootstrap(counts, diffs, samples, seed):
    """Ratio of paired graph-cluster sums, using all choices of every drawn graph."""
    info = dict(unit="graph", seed=seed, samples=samples, valid_samples=0,
                confidence_level=.95, interval=None)
    if diffs is None or not counts.sum():
        return info
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, samples, 128):
        indices = rng.integers(len(counts), size=(min(128, samples - start), len(counts)))
        denominator = counts[indices].sum(axis=1)
        eligible = denominator > 0
        draws.extend(diffs[indices[eligible]].sum(axis=1) / denominator[eligible])
    info["valid_samples"] = len(draws)
    if draws:
        info["interval"] = np.quantile(draws, [.025, .975]).tolist()
    return info


def run_probe(model, task, opts, probe_plan):
    """Fit the two registered probes on P1 train and compare them on P1 validation."""
    if (probe_plan["fit_role"] != "source_train" or probe_plan["evaluation_role"] != "source_validation"
            or not probe_plan["freeze_cela"] or probe_plan["models"] != [SHARED, INTERACTION]
            or probe_plan["bootstrap"]["unit"] != "graph" or not probe_plan["bootstrap"]["paired"]
            or probe_plan["bootstrap"]["seed"] != "source_seed"):
        raise ValueError("invalid source probe protocol")
    samples = probe_plan["bootstrap"]["samples"]
    l2 = float(probe_plan["l2"])
    if type(samples) is not int or samples < 1 or not np.isfinite(l2) or l2 <= 0:
        raise ValueError("probe requires positive graph bootstrap count and ridge")
    ids = [graph.id for role in ("train", "val") for graph in task.graphs[role]]
    if len(ids) != len(set(ids)):
        raise ValueError("probe needs disjoint unique source graph IDs")
    modes = [(module, module.training) for module in model.modules()]
    model.eval()

    def collect_role(role, phase, count):
        for graph, label in zip(task.graphs[role], task.labels[role], strict=True):
            label = int(label)
            if not 0 <= label < model.num_classes:
                raise ValueError("probe label outside the source vocabulary")
            yield _collect(model, graph, label, opts.seed, phase, count)

    try:
        train = list(collect_role("train", "probe_train", 1))
        training = _coverage(len(train), sum(len(g.sizes) for g in train), sum(len(g.starts) for g in train))
        dimension = 3 * model.hidden + NUM_TOKENS
        weights, fits = {}, {}
        for name in (SHARED, INTERACTION):
            weights[name], fits[name] = _fit(train, model.num_classes, dimension, name == INTERACTION, l2)
        del train
        # Validation is streamed one graph at a time for all eight orders.
        records = []
        for graph in collect_role("val", "validation", opts.inference_orders):
            count = len(graph.starts)
            row = dict(id=graph.gid, **_coverage(1, len(graph.sizes), count))
            for name, coefficients in weights.items():
                total = None
                if coefficients is not None:
                    losses, _ = graph.losses(coefficients[graph.label])
                    total = float(losses.sum())
                row[name] = dict(nll_sum=total, mean_choice_nll=total / count if total is not None and count else None)
            left, right = row[INTERACTION]["mean_choice_nll"], row[SHARED]["mean_choice_nll"]
            row["interaction_minus_shared"] = left-right if left is not None and right is not None else None
            records.append(row)
    finally:
        for module, was_training in modes:
            module.training = was_training

    counts = np.array([r["multicandidate_choices"] for r in records], dtype=np.int64)
    eligible = int(counts.sum())
    validation = _coverage(len(records), sum(r["choices"] for r in records), eligible)
    totals = {name: np.array([r[name]["nll_sum"] for r in records]) if weights[name] is not None else None
              for name in (SHARED, INTERACTION)}
    for name, values in totals.items():
        validation[name] = dict(mean_choice_nll=float(values.sum() / eligible)
                                if values is not None and eligible else None)
    differences = None
    if all(values is not None for values in totals.values()):
        differences = totals[INTERACTION] - totals[SHARED]
    validation.update(per_graph=records,
                      interaction_minus_shared=float(differences.sum() / eligible)
                      if differences is not None and eligible else None,
                      bootstrap=_bootstrap(counts, differences, samples, opts.seed))
    return dict(kind="p1-within-group-probe", l2=l2, feature_scale="frozen_cela_native",
                train_orders=1, validation_orders=opts.inference_orders,
                train_phase="probe_train", validation_phase="validation",
                train=training, fit=fits, validation=validation)
