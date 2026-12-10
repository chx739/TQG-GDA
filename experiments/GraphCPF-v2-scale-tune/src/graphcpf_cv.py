"""Two-pass source-only selection with auditable fold metrics."""
from itertools import product
import json
from time import monotonic

import numpy as np

from graphcpf_adapt import fit_adapter, inference, initial_pair, mean_margins, paired_steps
from graphcpf_context import cache_no_edge, contexts
from graphcpf_entry import anchored, json_bytes, regular_file
from graphcpf_fit import fit_mean_head, freeze_source, settings_for, source_statistics
from graphcpf_storage import atomic_write


def recipes(plan, winner=None):
    grid = plan["scale_tune"]
    default = grid["default"]
    if winner is None:
        return [{**default, "gamma_R": gamma, "epochs": epochs}
                for gamma, epochs in product(grid["A1"]["gamma_R"], grid["A1"]["epochs"])]
    return [{**winner, "lambda": weight, "wd_psi": decay}
            for weight, decay in product(grid["A2"]["lambda"], grid["A2"]["wd_psi"])]


def select(records, plan):
    best = max(row["ACC"] for row in records)
    tolerance = plan["scale_tune"]["acc_tolerance_pp"]

    def order(row):
        r = row["recipe"]
        return row["NLL"], -r["gamma_R"], r["epochs"], -r["wd_psi"], r["lambda"]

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


def fold_inputs(backbone, frozen, train, valid, train_labels, settings, device):
    train_frozen = [frozen[i] for i in train]
    valid_frozen = [frozen[i] for i in valid]
    coords = source_statistics(train_frozen, settings)
    head = fit_mean_head(np.stack([g.mean.numpy() for g in train_frozen]), train_labels, settings)
    caches = []
    for graphs in (train_frozen, valid_frozen):
        cache = cache_no_edge(graphs, contexts(backbone, graphs, coords.replacement, device, 64), coords)
        caches.extend((cache, mean_margins(graphs, head)))
    return caches


def fold_margin(plan, recipe, seed, source, fold, fit_inputs, train_labels, device):
    train, mean_train, valid, mean_valid = fit_inputs
    settings = settings_for(plan, 64, recipe)
    name = "B_no_edge"
    model = initial_pair(settings, [len(v) for v in plan["edge_categories"]], seed, device)[name]
    # Use a second source-only stream of the same size. The validation
    # partition is never an input to the schedule or loss.
    schedule = paired_steps(len(train), len(train), settings, [seed, source, fold, 81011])
    fit_adapter(name, model, train, None, mean_train, train_labels, schedule, settings, device)
    return inference({name: model}, valid, mean_valid, settings["batch_size"], device)[name]["margins"]


def validate_metrics(rows, plan, source=None):
    expected = {(s, seed, fold) for s in plan["domains"] if source is None or s == source
                for seed in plan["seeds"] for fold in range(plan["scale_tune"]["folds"])}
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
    cv = plan["scale_tune"]
    previous = {}
    if pass_name == "A2":
        path = output.parent.parent / "A1" / f"M{source}" / "fold_metrics.json"
        previous = {json_bytes(row["recipe"]): row["folds"] for row in json.loads(regular_file(path).read_bytes())}
    results = [{"recipe": recipe, "folds": list(previous.get(json_bytes(recipe), []))} for recipe in grid]
    fresh = [row for row in results if json_bytes(row["recipe"]) not in previous]
    fit_total = 0
    for seed in plan["seeds"]:
        backbone = backbone_for_seed(seed)
        frozen = freeze_source(backbone, graphs, device)
        for fold, (train, valid) in enumerate(stratified_folds(labels, cv["folds"], cv["fold_seed"])):
            fold_started = monotonic()
            fit_labels = labels[train]
            parts = fold_inputs(backbone, frozen, train, valid, fit_labels, plan["graphcpf"], device)
            for row in fresh:
                margins = fold_margin(plan, row["recipe"], seed, source, fold, parts, fit_labels, device)
                truth = labels[valid]
                row["folds"].append({"source": source, "seed": seed, "fold": fold,
                                     "ACC": float(100 * np.mean((margins > 0) == truth)),
                                     "NLL": float(np.logaddexp(0, np.where(truth == 1, -margins, margins)).mean()),
                                     "n_train": len(train), "n_valid": len(valid)})
                fit_total += 1
                if fit_total == 1:
                    print(f"CV FIRST FIT {pass_name} M{source} seconds={monotonic() - started:.2f}", flush=True)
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
    if lock["schema"] != 1 or lock["code"] != hashes or lock["pins"] != plan["pins"]:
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
