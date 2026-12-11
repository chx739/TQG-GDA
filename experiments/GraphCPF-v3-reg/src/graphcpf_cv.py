"""Two-pass source-only selection with auditable fold metrics."""
import json
from time import monotonic

import numpy as np

from graphcpf_context import cache_no_edge, chunks, contexts, freeze_graphs
from graphcpf_entry import anchored, json_bytes, regular_file
from graphcpf_fit import fit_mean_head, source_statistics
from graphcpf_panel import stage_recipe
from graphcpf_train import (Pool, fit_reference, fit_regularized, mean_margins, regularized_model,
                            schedule)
import torch
from graphcpf_storage import atomic_write


def recipes(plan, winner=None):
    if winner is None:
        return [stage_recipe(gamma, .001) for gamma in plan["gamma_u"]]
    return [stage_recipe(winner["gamma_u"], lr) for lr in plan["learning_rates"]]


def select(records, plan):
    best = max(row["ACC"] for row in records)
    tolerance = plan["cv"]["acc_tolerance_pp"]

    def order(row):
        recipe = row["recipe"]
        return row["NLL"], -float(recipe["gamma_u"]), recipe["lr_A"]

    return min((row for row in records if row["ACC"] >= best - tolerance), key=order)["recipe"]


def stratified_folds(labels, count, seed):
    # Allocate by class in sorted label order, then shuffle fold assignments
    # with the fixed RandomState. Tie behavior matches stratified K-fold.
    _, first, encoded = np.unique(labels, return_index=True, return_inverse=True)
    classes = first.argsort().argsort()[encoded]
    if len(first) != 2 or np.bincount(classes).min() < count:
        raise ValueError("each class must contain at least one record per fold")
    ordered = np.sort(classes)
    allocation = np.stack([np.bincount(ordered[i::count], minlength=2) for i in range(count)])
    rng = np.random.RandomState(seed)
    assignments = np.empty(len(labels), dtype=np.int64)
    for category in range(2):
        folds = np.repeat(np.arange(count), allocation[:, category])
        rng.shuffle(folds)
        assignments[classes == category] = folds
    return [(np.flatnonzero(assignments != fold), np.flatnonzero(assignments == fold))
            for fold in range(count)]


def build_pool(backbone, frozen, coords, head, device):
    cached = cache_no_edge(frozen, contexts(backbone, frozen, coords.replacement, device, 64), coords)
    return Pool(cached, mean_margins(frozen, head), device)


def fit_fold(plan, backbone, train_graphs, train_labels, recipes, seed, source, fold, device, *,
             report_first_fit=None):
    """Only training graphs and training labels are available throughout all fits."""
    frozen = freeze_graphs(backbone, train_graphs, 64, device)
    coords = source_statistics(frozen, {"sigma_min": 1e-6})
    head = fit_mean_head(np.stack([g.mean.numpy() for g in frozen]), train_labels,
                         {"a_mu_C": 1, "a_mu_max_iter": 1000})
    pool = build_pool(backbone, frozen, coords, head, device)
    labels = torch.as_tensor(train_labels, dtype=torch.float64, device=device)
    settings = plan["settings"]
    reference, weight = fit_reference(plan, pool, labels, seed, source, device)
    pool.cache_reference(reference, settings["batch_size"], weight)
    models = []
    for recipe in recipes:
        model = regularized_model(reference, weight, recipe["gamma_u"], target=False)
        fit_settings = {**settings, "lr": recipe["lr_A"]}
        steps = schedule(len(pool), fit_settings, [seed, source, fold, 81011])
        models.append(fit_regularized(model, pool, None, labels, steps, fit_settings, recipe["gamma_u"]))
        if len(models) == 1 and report_first_fit is not None:
            report_first_fit()
    return coords, head, reference, weight, models


@torch.no_grad()
def evaluate_fold(plan, backbone, valid_graphs, fitted, device):
    coords, head, reference, weight, models = fitted
    frozen = freeze_graphs(backbone, valid_graphs, 64, device)
    valid = build_pool(backbone, frozen, coords, head, device)
    size = plan["settings"]["batch_size"]
    valid.cache_reference(reference, size, weight)
    output = [[] for _ in models]
    for ids in chunks(np.arange(len(valid)), size):
        batch = valid.batch(ids)
        for values, model in zip(output, models, strict=True):
            values.append(model.margin(batch, *model.branch(batch)).cpu().numpy())
    return [np.concatenate(values) for values in output]


def validate_metrics(rows, plan, source=None):
    expected = {(s, seed, fold) for s in plan["domains"] if source is None or s == source
                for seed in plan["seeds"] for fold in range(plan["cv"]["folds"])}
    observed = set()
    for row in rows:
        key = tuple(row[k] for k in ("source", "seed", "fold"))
        if (set(row) != {"source", "seed", "fold", "ACC", "NLL", "n_train", "n_valid"}
                or key in observed or not 0 <= row["ACC"] <= 100 or not np.isfinite(row["NLL"])
                or row["NLL"] < 0 or min(row["n_train"], row["n_valid"]) <= 0):
            raise ValueError("invalid CV fold metric record")
        observed.add(key)
    if observed != expected:
        raise ValueError("CV fold inventory mismatch")


def worker_cv(output, plan, source, pass_name, grid, backbone_for_seed, graphs, labels, device):
    started = monotonic()
    cv = plan["cv"]
    previous = {}
    if pass_name == "A2":
        path = output.parent.parent / "A1" / f"M{source}" / "fold_metrics.json"
        previous = {json_bytes(row["recipe"]): row["folds"] for row in json.loads(regular_file(path).read_bytes())}
    results = [{"recipe": recipe, "folds": list(previous.get(json_bytes(recipe), []))} for recipe in grid]
    fresh = [row for row in results if json_bytes(row["recipe"]) not in previous]
    fit_total = 0

    def first_fit():
        print(f"CV FIRST FIT {pass_name} M{source} seconds={monotonic() - started:.2f}", flush=True)

    for seed in plan["seeds"]:
        backbone = backbone_for_seed(seed)
        for fold, (train, valid) in enumerate(stratified_folds(labels, cv["folds"], cv["fold_seed"])):
            fold_started = monotonic()
            fit_labels = labels[train]
            fitted = fit_fold(plan, backbone, [graphs[i] for i in train], fit_labels,
                              [row["recipe"] for row in fresh], seed, source, fold, device,
                              report_first_fit=first_fit if fit_total == 0 else None)
            margins = evaluate_fold(plan, backbone, [graphs[i] for i in valid], fitted, device)
            truth = labels[valid]
            for row, values in zip(fresh, margins, strict=True):
                row["folds"].append({"source": source, "seed": seed, "fold": fold,
                                     "ACC": float(100 * np.mean((values >= 0) == truth)),
                                     "NLL": float(np.logaddexp(0, np.where(truth == 1, -values, values)).mean()),
                                     "n_train": len(train), "n_valid": len(valid)})
                fit_total += 1
            if seed == plan["seeds"][0] and fold == 0:
                elapsed = monotonic() - fold_started
                estimate = elapsed * len(plan["seeds"]) * cv["folds"]
                print(f"CV ESTIMATE {pass_name} M{source} first_fold_seconds={elapsed:.2f} "
                      f"projected_pass_seconds={estimate:.2f}", flush=True)
        print(f"CV SOURCE {pass_name} M{source} seed={seed} cumulative_fits={fit_total}", flush=True)
    for row in results:
        validate_metrics(row["folds"], plan, source)
    atomic_write(output / "fold_metrics.json", json_bytes(results))


def summarize(recipe, folds, plan):
    validate_metrics(folds, plan)
    by_seed = {(source, seed): sorted((row for row in folds if row["source"] == source and row["seed"] == seed),
                                     key=lambda row: row["fold"])
               for source in plan["domains"] for seed in plan["seeds"]}
    return {"recipe": recipe, "folds": folds,
            **{key: float(np.mean([
                np.mean([np.mean([row[key] for row in by_seed[source, seed]]) for seed in plan["seeds"]])
                for source in plan["domains"]
            ])) for key in ("ACC", "NLL")}}


def collect(workspace, pass_name, grid, plan):
    data = [json.loads(regular_file(workspace / pass_name / f"M{s}" / "fold_metrics.json").read_bytes())
            for s in plan["domains"]]
    if any([r["recipe"] for r in rows] != grid for rows in data):
        raise ValueError("CV worker grid differs from global grid")
    return [summarize(recipe, [fold for rows in data for fold in rows[i]["folds"]], plan)
            for i, recipe in enumerate(grid)]


def load_cv(root, plan, hashes, digest):
    lock = json.loads(anchored(root / "reports/stage1a/cv_lock.json", digest))
    if (lock["schema"] != 1 or lock["backbone_scope"] != "frozen_full_source_domain"
            or lock["code"] != hashes or lock["pins"] != plan["pins"]):
        raise ValueError("CV lock is incompatible with the current code or assets")
    grid = recipes(plan)
    for stage in ("A1", "A2"):
        rows = lock[stage]
        if [row["recipe"] for row in rows] != grid:
            raise ValueError(f"CV lock {stage} grid mismatch")
        if any(row != summarize(row["recipe"], row["folds"], plan) for row in rows):
            raise ValueError(f"CV lock {stage} summary mismatch")
        winner = select(rows, plan)
        if lock[f"{stage}_winner"] != winner:
            raise ValueError(f"CV lock {stage} selection mismatch")
        grid = recipes(plan, winner)
    a1 = {json_bytes(row["recipe"]): row for row in lock["A1"]}
    if any(a1.get(json_bytes(row["recipe"]), row) != row for row in lock["A2"]):
        raise ValueError("repeated CV candidate does not reproduce the first pass")
    return lock
