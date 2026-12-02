"""Fit the S6B component-centered structural tilt on A and predict on disjoint H."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent
REPOSITORY = SCRIPTS.parents[2]
sys.path.insert(0, str(REPOSITORY))
from cela import adaptation
from b_model import iter_traces
from cela.artifacts import digest, output_file, read_json, write_json
from cela.model import edge_log_probs

SEED = 3405
ADAPT_ORDERS, PREDICT_ORDERS = 4, 8
SHARD = 64
MODES = ("zero", "structural_only")
DOMAINS = ("H0", "H3")
_worker_state = None


def publish(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Existing S6B result differs at {path}")
    else:
        write_json(path, value)


def run_identity(run_a, checkpoint):
    inputs = {k: digest(run_a / "data" / k) for k in ("graphs.npz", "roles.json")}
    code = [Path(__file__), SCRIPTS / "b_model.py",
            *(REPOSITORY / "cela" / name for name in ("adaptation.py", "model.py", "pipeline.py"))]
    return dict(checkpoint_sha256=digest(checkpoint), inputs=inputs,
                scripts={p.name: digest(p) for p in code}, seed=SEED,
                fit_orders=ADAPT_ORDERS, inference_orders=PREDICT_ORDERS)


def part_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def one_graph(gid):
    ds, model, phase, fit = _worker_state
    return forward_graph(model, ds.graph(gid), gid, phase, fit)


@torch.inference_mode()
def forward_graph(model, graph, gid, phase, fit):
    if phase == "adapt":
        mass, chosen = [], []
        for trace in iter_traces(model, graph, gid, phase, ADAPT_ORDERS):
            steps = torch.arange(len(trace.true_j), device=trace.true_j.device)
            mass.append(trace.log_w[steps, trace.true_k].double().cpu().numpy())
            chosen.append(trace.true_j.cpu().numpy())
            del trace
        return np.stack(mass), np.stack(chosen)

    # Only retain the two class log-posteriors after each exact full-risk-set trace.
    # Taking the difference after the logsumexp gives log-odds of mean probabilities.
    logps = {key: [] for key in (MODES if fit else ("zero",))}
    for trace in iter_traces(model, graph, gid, phase, PREDICT_ORDERS):
        prior = trace.prior_logits.double().log_softmax(0)
        logps["zero"].append((prior + edge_log_probs(trace).sum(0)).log_softmax(0))
        if fit:
            logps["structural_only"].append((prior + edge_log_probs(trace, *fit).sum(0)).log_softmax(0))
        del trace
    result = {}
    for mode, sequence in logps.items():
        lp = torch.stack(sequence).logsumexp(0) - math.log(len(sequence))
        lp = lp.log_softmax(0)
        result[mode] = float(lp[1] - lp[0])
        if not math.isfinite(result[mode]):
            raise FloatingPointError(f"Nonfinite S6B {mode} log-odds on graph {gid}")
    return result


def shard_results(ds, model, phase, fit, ids, folder, identity, workers):
    """Persist bounded batches of sufficient statistics or paired graph scores."""
    global _worker_state
    folder.mkdir(parents=True, exist_ok=True)
    publish(folder / "identity.json", dict(identity, phase=phase, roster_sha256=part_digest(ids),
                                           fit_sha256=part_digest(fit), shard_size=SHARD))
    _worker_state = (ds, model, phase, fit)
    pool_context = (ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork"))
                    if workers > 1 else nullcontext(None))
    try:
        with pool_context as pool:
            for start in range(0, len(ids), SHARD):
                chunk = ids[start:start + SHARD]
                path = folder / f"{start:06d}.npz"
                if not path.exists():
                    rows = list(pool.map(one_graph, chunk) if pool else map(one_graph, chunk))
                    if phase == "adapt":
                        lengths = np.asarray([m.shape[1] for m, _ in rows], dtype=np.int64)
                        arrays = dict(lengths=lengths,
                                      mass=np.concatenate([m.reshape(-1, adaptation.N_TOKENS) for m, _ in rows]),
                                      chosen=np.concatenate([j.ravel() for _, j in rows]).astype(np.int8))
                    else:
                        arrays = {mode: np.asarray([entry[mode] for entry in rows]) for mode in rows[0]}
                    with output_file(path) as tmp, tmp.open("wb") as handle:
                        np.savez(handle, ids=np.asarray(chunk), **arrays)
                    print(f"{folder.name} {start+len(chunk)}/{len(ids)}", flush=True)
                with np.load(path, allow_pickle=False) as payload:
                    if payload["ids"].tolist() != chunk:
                        raise ValueError(f"Cached graph IDs differ at {path}")
                    yield {k: payload[k] for k in payload.files}
    finally:
        _worker_state = None


def fit_domain(ds, model, ids, folder, identity, workers):
    comparisons = 0

    def observations():
        nonlocal comparisons
        for shard in shard_results(ds, model, "adapt", None, ids, folder, identity, workers):
            mass, chosen = shard["mass"], shard["chosen"].astype(np.int64)
            lengths = shard["lengths"]
            if (lengths.shape != (len(shard["ids"]),) or (lengths < 0).any()
                    or mass.shape != (ADAPT_ORDERS * lengths.sum(), adaptation.N_TOKENS)
                    or chosen.shape != (len(mass),)):
                raise ValueError("Incomplete cached adaptation graph or order")
            comparisons += int((np.isfinite(mass).sum(1) >= 2).sum())
            offset = 0
            for length in lengths:
                group = []
                for _ in range(ADAPT_ORDERS):
                    end = offset + length
                    group.append(SimpleNamespace(log_w=torch.from_numpy(mass[offset:end, None, :]),
                                                 true_k=torch.zeros(int(length), dtype=torch.long),
                                                 true_j=torch.from_numpy(chosen[offset:end])))
                    offset = end
                yield group

    eta, components, diag = adaptation.fit_structure(observations(), ridge=.01, max_iter=100, tol=1e-6,
                                                     bootstrap_samples=0, seed=SEED)
    if diag["graphs"] != len(ids) or diag["orders"] != len(ids) * ADAPT_ORDERS:
        raise ValueError("Adaptation roster or number of orders differs")
    before, after = diag["conditional_nll_zero"], diag["conditional_nll_fitted"]
    for group in diag["components"]:
        if abs(float(eta[group].mean())) > 1e-12:
            raise ValueError("Structural eta violates component centering")
    success = diag["converged"]
    metrics = dict(L=len(diag["components"]), effective_dimension=diag["effective_dimension"],
                   eta_l2=float(eta.norm()) if success else None,
                   conditional_nll_zero=before, conditional_nll_fitted=after if success else None,
                   nll_reduction_nat_per_graph=before-after if success else None,
                   comparison_steps_per_graph=comparisons/diag["orders"])
    return dict(identity=identity, graphs=len(ids), ids=ids, orders=diag["orders"], steps=diag["steps"],
                success=success, fit_status=diag["status"], comparisons=comparisons, metrics=metrics,
                eta=eta.tolist() if success else None, components=components.tolist(), nu=[0., 0.],
                diagnostics=diag)


def predict_role(ds, model, ids, phase, fit, folder, identity, workers):
    scores = {key: [] for key in (MODES if fit else ("zero",))}
    for shard in shard_results(ds, model, phase, fit, ids, folder, identity, workers):
        for mode in scores:
            values = shard[mode]
            if values.shape != (len(shard["ids"]),) or not np.isfinite(values).all():
                raise ValueError("Invalid cached S6B scores")
            scores[mode].extend(values.tolist())
    return dict(ids=ids, scores=scores)


def run_part(ds, model, which, base, identity, workers, selected):
    stage = base / "parts"
    stage.mkdir(parents=True, exist_ok=True)
    with (stage / f"{which}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit = None
        fit_digest = None
        role = "val"
        phase = "validation"
        if which in DOMAINS:
            a_ids = ds.roles[which + "_A"]
            role = which + "_H"
            phase = "predict"
            fitfile = base / "adaptation" / f"{which}.json"
            if not fitfile.exists():
                record = fit_domain(ds, model, a_ids, base / "cache" / (which+"_A"), identity, workers)
                publish(fitfile, dict(record, target=which))
            record = read_json(fitfile)
            if record["identity"] != identity or record["ids"] != a_ids or record["target"] != which:
                raise ValueError("Existing A fit differs from registered input")
            if not record["success"]:
                raise RuntimeError(f"Structural fit on {which} failed: {record['fit_status']}")
            fit = [record["eta"], record["components"]]
            fit_digest = digest(fitfile)

        path = stage / f"{which}.json"
        ids = ds.roles[role]
        expected = dict(identity=identity, role=role, selected_epoch=selected["selected_epoch"],
                        validation_roc_auc=selected["validation_roc_auc"], fit_sha256=fit_digest)
        if path.exists():
            record = read_json(path)
            if any(record[k] != v for k, v in expected.items()) or record["ids"] != ids:
                raise ValueError("Existing prediction part differs from frozen run")
            return
        result = predict_role(ds, model, ids, phase, fit, base/"cache"/role, identity, workers)
        publish(path, dict(expected, **result))


def assemble(base, identity, roster):
    parts = {name: read_json(base / "parts" / f"{name}.json") for name in ("val", *DOMAINS)}
    val = parts["val"]
    for mode in MODES:
        scores = {}
        for name, part in parts.items():
            role = "val" if name == "val" else name + "_H"
            source_mode = "zero" if role == "val" else mode
            if (part["identity"]["protocol"] != identity or part["role"] != role
                    or part["ids"] != roster[role] or part["selected_epoch"] != val["selected_epoch"]
                    or part["validation_roc_auc"] != val["validation_roc_auc"]):
                raise ValueError("Incompatible S6B source, inputs or prediction rosters")
            if name in DOMAINS and part["fit_sha256"] != digest(base / "adaptation" / f"{name}.json"):
                raise ValueError("Structural fit changed after H prediction")
            values = part["scores"][source_mode]
            if len(values) != len(part["ids"]) or not np.isfinite(values).all():
                raise ValueError("Incomplete frozen log-odds")
            scores[role] = dict(ids=part["ids"], score=values)
        publish(base / mode / "predictions.json", dict(model=mode, score_type="log_odds",
                checkpoint_sha256=identity["checkpoint_sha256"], selected_epoch=val["selected_epoch"],
                validation_roc_auc=val["validation_roc_auc"], scores=scores,
                parts_sha256={k: digest(base/"parts"/f"{k}.json") for k in parts}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-run", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--domain", choices=("val", *DOMAINS))
    choice.add_argument("--assemble", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if min(args.threads, args.workers) < 1 or (args.workers > 1 and (args.threads != 1 or args.device != "cpu")):
        parser.error("Multiple workers require CPU and one thread per worker")
    if args.out.resolve().is_relative_to(args.a_run.resolve()):
        raise ValueError("Use a separate S6B output directory")
    protocol = run_identity(args.a_run, args.checkpoint)
    roster = read_json(args.a_run / "data" / "roles.json")
    ids = sum(roster.values(), [])
    if (set(roster) != {"train", "val", "H0_A", "H0_H", "H3_A", "H3_H"}
            or len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids)):
        raise ValueError("Expected complete disjoint native S6A rosters")
    if args.assemble:
        assemble(args.out, protocol, roster)
        return
    import b_model
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    ds = b_model.Dataset(args.a_run)
    if ds.roles != roster:
        raise ValueError("Target dataset and frozen rosters disagree")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    selected = dict(selected_epoch=checkpoint.get("selected_epoch", checkpoint.get("epoch")),
                    validation_roc_auc=checkpoint["validation_roc_auc"])
    if type(selected["selected_epoch"]) is not int or not math.isfinite(selected["validation_roc_auc"]):
        raise ValueError("Invalid selected source checkpoint")
    model = b_model.make_model(ds, args.device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval().requires_grad_(False)
    identity = dict(protocol=protocol, device=args.device, threads=args.threads, torch=str(torch.__version__))
    for domain in ([args.domain] if args.domain else ["val", *DOMAINS]):
        run_part(ds, model, domain, args.out, identity, args.workers, selected)
    if args.domain is None:
        assemble(args.out, protocol, roster)


if __name__ == "__main__":
    main()
