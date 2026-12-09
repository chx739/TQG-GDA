"""Fit and seal D3c margins in source-scoped Landlock workers."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from diag_common import read_source_shard
from diag_verify_seal import checked_bytes, isolate, verify_v1
from graphcpf_data import load_rosters
from graphcpf_entry import json_bytes
from graphcpf_protection import configure_runtime
from graphcpf_storage import atomic_write, checkpoint_name, directions


POOLS = ("mean", "max", "mean+max", "add", "add / sqrt(|V|)")


def pooled_bytes(directory, record, seed, source):
    expected = f"pooled-seed{seed}-M{source}-{record['sha256']}.npz"
    if record["name"] != expected:
        raise ValueError(f"invalid pooled filename for {checkpoint_name(seed, source)}")
    return checked_bytes(directory / expected, record["sha256"])


def verify_pooled(context, manifest, directory):
    checkpoints = [(seed, source) for source in context.plan["domains"] for seed in context.plan["seeds"]]
    if set(manifest) != {checkpoint_name(*key) for key in checkpoints}:
        raise ValueError("invalid pooled checkpoint inventory")
    for key in checkpoints:
        pooled_bytes(directory, manifest[checkpoint_name(*key)], *key)


def load_features(contents, rosters, domains, hidden):
    features = {}
    expected = {f"M{domain}_{pool}" for domain in rosters for pool in ("mean", "max", "add")}
    with np.load(BytesIO(contents), allow_pickle=False) as archive:
        if set(archive.files) != expected or len(archive.files) != len(expected):
            raise ValueError("invalid pooled feature inventory")
        for domain, ids in rosters.items():
            record = domains[f"M{domain}"]
            sizes = np.asarray(record["nodes"])
            if record["ids"] != ids.tolist() or sizes.shape != (len(ids),) or (sizes <= 0).any():
                raise ValueError(f"invalid pooled roster for M{domain}")
            values = {key: archive[f"M{domain}_{key}"] for key in ("mean", "max", "add")}
            if any(value.shape != (len(ids), hidden) or value.dtype.kind != "f"
                   or not np.isfinite(value).all() for value in values.values()):
                raise ValueError(f"invalid pooled features for M{domain}")
            features[domain] = {**values, "mean+max": np.concatenate((values["mean"], values["max"]), axis=1),
                                "add / sqrt(|V|)": values["add"] / np.sqrt(sizes[:, None])}
    return features


def fit_probe(array, labels, settings):
    """Binary L2 logistic regression with a free intercept and fixed L-BFGS budget."""
    if len(np.unique(labels)) != 2:
        raise ValueError("a source probe requires both source classes")
    x = array.astype(np.float64)
    c = settings["d3c_logreg_C"]

    def objective(weights):
        margin = x @ weights[:-1] + weights[-1]
        error = expit(margin) - labels
        penalty = (weights[:-1] @ weights[:-1]) / (2 * c)
        loss = np.logaddexp(0, np.where(labels == 1, -margin, margin)).sum() + penalty
        return loss, np.r_[x.T @ error + weights[:-1] / c, error.sum()]

    result = minimize(objective, np.zeros(x.shape[1] + 1), method="L-BFGS-B", jac=True,
                      options={"maxiter": settings["d3c_logreg_max_iter"], "ftol": 1e-12})
    if not np.isfinite(result.x).all() or (not result.success and result.nit < settings["d3c_logreg_max_iter"]):
        raise ArithmeticError(f"source logistic probe failed: {result.message}")
    return result.x


def run_probe_worker(context, source, stage, payload):
    stage = stage.resolve(strict=True)
    if (source not in context.plan["domains"] or stage.parent != context.root / "results"
            or not stage.name.startswith(".phase1-")):
        raise ValueError("invalid D3c source worker assignment")
    own_stage = stage / f"M{source}"
    if own_stage.resolve(strict=True) != own_stage or not own_stage.is_dir():
        raise ValueError("invalid D3c source staging directory")
    with TemporaryDirectory(prefix=".runtime-", dir=own_stage) as runtime:
        isolate(context, Path(runtime), source=source, extra_reads=(own_stage,))
        configure_runtime(runtime)
        verify_v1(context)
        rosters = load_rosters(context.v1.parents[1], context.plan)
        labels = read_source_shard(context, source, rosters[source])
        packet = json.loads(payload)
        outputs = []
        for seed in context.plan["seeds"]:
            checkpoint = checkpoint_name(seed, source)
            record = packet["pooled"][checkpoint]
            contents = pooled_bytes(own_stage, record, seed, source)
            features = load_features(contents, rosters, packet["domains"],
                                     context.plan["source_train"]["hidden_dim"])
            models = {name: fit_probe(features[source][name], labels, context.config["phase1"]) for name in POOLS}
            for target, ids in rosters.items():
                if target == source:
                    continue
                margins = {name: (features[target][name] @ model[:-1] + model[-1]).tolist()
                           for name, model in models.items()}
                outputs.append({"seed": seed, "source": source, "target": target, "ids": ids.tolist(),
                                "pooled_sha256": record["sha256"], "margins": margins})
        atomic_write(own_stage / "d3c.json", json_bytes(outputs))
    print(f"D3c BLIND M{source} units={len(outputs)}", flush=True)


def validate_probe_rows(context, pooled, rows, rosters):
    expected = {(seed, source, target) for source, target in directions(context.plan)
                for seed in context.plan["seeds"]}
    results = {}
    for row in rows:
        key = row["seed"], row["source"], row["target"]
        if key not in expected or key in results:
            raise ValueError("invalid or duplicate D3c probe identity")
        seed, source, target = key
        if (row["ids"] != rosters[target].tolist()
                or row["pooled_sha256"] != pooled[checkpoint_name(seed, source)]["sha256"]
                or set(row["margins"]) != set(POOLS)):
            raise ValueError(f"D3c probe roster, input digest, or pooling mismatch for {key}")
        margins = {name: np.asarray(row["margins"][name], dtype=np.float64) for name in POOLS}
        if any(arr.shape != rosters[target].shape or not np.isfinite(arr).all() for arr in margins.values()):
            raise ValueError(f"invalid D3c margins for {key}")
        results[key] = {name: np.column_stack((np.zeros_like(arr), arr)) for name, arr in margins.items()}
    if set(results) != expected:
        raise ValueError("incomplete D3c probe grid")
    return results
