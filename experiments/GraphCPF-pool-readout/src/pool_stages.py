"""Source-local jobs for the pre-registered Stage 1A and 1B DAG."""
import json
import numpy as np
import torch

from graphcpf_assets import torch_bytes, torch_read
from graphcpf_context import freeze_graphs
from graphcpf_entry import anchored, hash_bytes, json_bytes
from graphcpf_storage import atomic_write, unit_name
from pool_adapt import (cavity, coordinates, fit_source_reference, fit_temp_fold, full_adaptation,
                        moments_match, moments_source)
from pool_heads import (FULL_HEADS, GRID, HEADS, TEMPERATURE_COMBOS, TEMPERATURE_KEY, UPSTREAM,
                        GINE, Readout, fit_logistic, margins, native_margins, nll, select_local,
                        split_by_edges, temperature, train_backbone)

BASELINE = ("U0", "R1")
MAIN = ("U1", "R2")


def combo_key(combo):
    return "+".join(combo)


def edge_sizes(graphs):
    return np.array([g.edge_index.shape[1] // 2 for g in graphs])


def adapt_combos(local):
    return tuple(dict.fromkeys((*( (u, "R1") for u in UPSTREAM), MAIN, ("U0", "R2"), tuple(local))))


def state_cpu(model):
    return {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}


def infer_checkpoint(plan, u, seed, source, row, device, *, old=False):
    if row["seed"] != seed or row["source"] != source or (not old and row["arm"] != u):
        raise ValueError("checkpoint ownership mismatch")
    if len(row["source_ce"]) != plan["source_train"]["epochs"]:
        raise ValueError("checkpoint epoch inventory mismatch")
    model = GINE(plan, u).to(device)
    model.load_state_dict(row["model"], strict=True)
    return model.freeze()


def write_binary(path, row):
    data = torch_bytes(row)
    atomic_write(path, data, mode=0o600)
    return hash_bytes(data)


def cache_name(seed):
    return f"full-U1-seed{seed}.pt"


def u0_path(root, source, seed):
    return root.parent / "GraphCPF-v1/results/blind" / f"checkpoint-seed{seed}-M{source}.pt"


def load_u0(root, plan, job, source, seed, device, graphs, labels):
    if job["synthetic"]:
        model, _ = train_backbone(plan, "U0", graphs, labels, seed, device)
        return model
    old = torch_read(anchored(u0_path(root, source, seed), job["u0"][str(seed)]))
    return infer_checkpoint(plan, "U0", seed, source, old, device, old=True)


def cv_grid(plan, source, ids, graphs, labels, device):
    folds = split_by_edges(ids, edge_sizes(graphs))
    rows = {combo_key(pair): [] for pair in GRID}
    for seed in plan["seeds"]:
        for train, valid in (folds, folds[::-1]):
            tr, va = ([graphs[i] for i in indices] for indices in (train, valid))
            for u in UPSTREAM:
                model, _ = train_backbone(plan, u, tr, labels[train], seed, device)
                source_frozen, test_frozen = (freeze_graphs(model, g, 64, device) for g in (tr, va))
                readout = Readout.from_source(source_frozen)
                source_x, test_x = (readout.features(g) for g in (source_frozen, test_frozen))
                for r in HEADS:
                    head = fit_logistic(source_x[r], labels[train], solver=plan["new_fit"])
                    m = margins(test_x[r], head)
                    rows[combo_key((u, r))].append([float(100 * np.mean((m > 0) == labels[valid])),
                                                   nll(m, labels[valid])])
    means = {tuple(key.split("+")): np.mean(values, axis=0).tolist() for key, values in rows.items()}
    return {"source": source, "fits": 2 * len(UPSTREAM) * len(plan["seeds"]),
            "fold_scores": rows, "grid": {combo_key(k): v for k, v in means.items()},
            "local": list(select_local(means))}


def stratified_folds(labels, config):
    size = config["folds"]
    rng = np.random.default_rng(config["seed"])
    groups = [np.array_split(rng.permutation(np.flatnonzero(labels == c)), size) for c in (0, 1)]
    if any(len(indices) == 0 for group in groups for indices in group):
        raise ValueError("each class must be represented in five OOF folds")
    return [np.sort(np.concatenate([group[fold] for group in groups])) for fold in range(size)]


def cv_temperature(root, plan, job, source, graphs, labels, device, owned):
    validation = stratified_folds(labels, plan["temperature"])
    positions = np.arange(len(graphs))
    temps, checkpoints = {}, {}
    for u, r in TEMPERATURE_COMBOS:
        margins_by_seed, per_seed = [], {}
        for seed in plan["seeds"]:
            if u == "U1":
                model, trace = train_backbone(plan, u, graphs, labels, seed, device)
                name = cache_name(seed)
                checkpoints[name] = write_binary(owned / name, {"seed": seed, "source": source, "arm": u,
                                                               "model": state_cpu(model), "source_ce": trace})
            else:
                model = load_u0(root, plan, job, source, seed, device, graphs, labels)
            frozen = freeze_graphs(model, graphs, 64, device)
            prediction = np.empty(len(graphs))
            for valid in validation:
                train = np.setdiff1d(positions, valid, assume_unique=True)
                prediction[valid] = fit_temp_fold(plan, (u, r, source, seed), model, [frozen[i] for i in train],
                                                 [frozen[i] for i in valid], labels[train], device)
            margins_by_seed.append(prediction)
            per_seed[str(seed)] = temperature(prediction, labels, plan["temperature"])
        temps[combo_key((u, r))] = {"per_seed": per_seed,
                                    "pooled": temperature(np.concatenate(margins_by_seed),
                                                          np.tile(labels, len(margins_by_seed)), plan["temperature"])}
    return {"source": source, "temperatures": temps, "u1_checkpoints": checkpoints,
            "fold_fits": 5 * len(plan["seeds"]) * len(TEMPERATURE_COMBOS)}


def as_list(values):
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite blind prediction")
    return values.tolist()


def checkpoint_names(plan, synthetic):
    return {f"full-{u}-seed{seed}.pt" for u in (UPSTREAM if synthetic else UPSTREAM[1:])
            for seed in plan["seeds"]}


def fit_checkpoints(root, plan, job, source, graphs, labels, device, owned):
    artifacts = dict(job["decision"]["u1_checkpoints"])
    for seed in plan["seeds"]:
        anchored(owned / cache_name(seed), artifacts[cache_name(seed)])
        if not job["synthetic"]:
            # Confirm the pinned U0 model is available before any target graph is built.
            load_u0(root, plan, job, source, seed, device, None, None)
        for u in (("U0", "U2", "U3") if job["synthetic"] else ("U2", "U3")):
            model, trace = train_backbone(plan, u, graphs, labels, seed, device)
            name = f"full-{u}-seed{seed}.pt"
            artifacts[name] = write_binary(owned / name, {"seed": seed, "source": source, "arm": u,
                                                         "model": state_cpu(model), "source_ce": trace})
    if set(artifacts) != checkpoint_names(plan, job["synthetic"]):
        raise ValueError(f"checkpoint inventory mismatch: M{source}")
    return {"source": source, "artifacts": artifacts}


def stage1b(root, plan, job, source, rosters, graphs, labels, device, owned, output):
    decisions = job["decision"]
    if decisions["source"] != source:
        raise ValueError("foreign source lock")
    combos = adapt_combos(decisions["local"])
    units, artifacts, probes = {}, dict(job["checkpoints"]), {}
    for seed in plan["seeds"]:
        result = {target: {"source": source, "target": target, "seed": seed, "ids": ids.tolist(),
                           "edge_counts": edge_sizes(graphs[target]).tolist(), "grid": {},
                           "adaptation": {}, "historical": {}}
                  for target, ids in rosters.items() if target != source}
        for u in UPSTREAM:
            if u == "U0" and not job["synthetic"]:
                model = load_u0(root, plan, job, source, seed, device, graphs[source], labels)
            else:
                name = f"full-{u}-seed{seed}.pt"
                row = torch_read(anchored(owned / name, job["checkpoints"][name]))
                model = infer_checkpoint(plan, u, seed, source, row, device)
            features = {d: freeze_graphs(model, rows, 64, device) for d, rows in graphs.items()}
            readout = Readout.from_source(features[source])
            x = {d: readout.features(frozen) for d, frozen in features.items()}
            heads = {r: fit_logistic(x[source][r], labels, solver=plan["new_fit"]) for r in FULL_HEADS if r != "R0"}
            for tgt in result:
                result[tgt]["grid"].update({combo_key((u, r)): as_list(margins(x[tgt][r], h))
                                            for r, h in heads.items()})
                result[tgt]["grid"][combo_key((u, "R0"))] = as_list(native_margins(model, graphs[tgt], device))
                if u == "U0":
                    if job["synthetic"]:
                        history_mean = result[tgt]["grid"]["U0+R1"]
                    else:
                        history_mean = np.diff(np.asarray(json.loads(anchored(
                            root.parent / job["historical_means"][str(seed)][str(tgt)][0],
                            job["historical_means"][str(seed)][str(tgt)][1]))["logits"]["A_mu"]), axis=1)[:, 0]
                    result[tgt]["historical"]["A_mu"] = as_list(np.asarray(history_mean))
            coords = coordinates(features[source])
            cache = {d: cavity(model, frozen, coords, device) for d, frozen in features.items()}
            for upstream, r in combos:
                if upstream != u:
                    continue
                base = {d: margins(x[d][r], heads[r]) for d in features}
                ref = fit_source_reference(plan, (u, r, source, seed), cache[source], base[source], labels, device)
                name = f"ref-{u}-{r}-seed{seed}.pt"
                artifacts[name] = write_binary(owned / name, {"key": ref.key, "psi": state_cpu(ref.psi),
                                "w": ref.weight.cpu(), "head": torch.from_numpy(heads[r]),
                                "mu": torch.from_numpy(readout.mu), "scales": readout.scales,
                                "coordinates": {"mu": torch.from_numpy(coords.mu2), "sigma": coords.sigma2,
                                                "replacement": coords.replacement}})
                v4_source, cached = moments_source(ref.pool, ref.psi), {}
                for tgt in result:
                    prediction, state, diag = full_adaptation(plan, ref, cache[tgt], base[tgt], labels, tgt,
                                                              v4_source, cached)
                    key = combo_key((u, r))
                    temps = decisions["temperatures"].get(key)
                    if temps is not None:
                        prediction[TEMPERATURE_KEY] = prediction["V3_g0p01_C"] / temps["per_seed"][str(seed)]
                    fname = f"adapt-{u}-{r}-seed{seed}-M{tgt}.pt"
                    artifacts[fname] = write_binary(owned / fname, {"key": ref.key, "target": tgt,
                                                   "reference_sha256": artifacts[name], "state": state})
                    result[tgt]["adaptation"][key] = {a: as_list(m) for a, m in prediction.items()}
                    # Moment data are re-derived independently from the sealed checkpoint,
                    # source and target graph shards, and source-reference state.
                    probe = f"{u}-{r}-seed{seed}-M{tgt}"
                    if diag is None and not job["synthetic"]:
                        raise ArithmeticError(f"degenerate formal moment verification: {probe}")
                    probes[probe] = diag
        for target, payload in result.items():
            unit = unit_name(seed, source, target)
            raw = json_bytes(payload)
            atomic_write(output / unit, raw)
            units[unit] = hash_bytes(raw)
    return {"source": source, "units": units, "artifacts": artifacts, "moment_diagnostics": probes}
