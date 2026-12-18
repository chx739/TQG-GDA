"""V12 source replay. Call only in a per-source, per-track sandbox installed by flow."""

from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
import torch

from host13 import Backbone, continuous, features, probability, shuffle, snapshot
from inputs13 import check_domain, domain_ids, require, validate_view, verified


def history_files(cfg, track, repo, s, i):
    check_domain(s)
    require(type(i) is int and i in range(3), "outer seed")
    method = {"U": "GraphCPF-v12-unified", "S": "GraphCPF-v12"}[track]
    hist = cfg["tracks"][track]["historical"]
    base = Path("experiments") / method
    root = Path(hist["run_root"])
    manifest = base / "reports" / cfg["dataset"] / "blind_manifest.json"
    require(
        hist["method"] == method
        and hist["manifest"] == str(manifest)
        and root.parent == base / "results" / cfg["dataset"],
        "historical path",
    )
    keys = ["strong"] + [f"ensemble{j}" for j in range(35)]
    require(
        hist["member_keys"] == keys
        and hist["member_pattern"] == "model-{s}-{i}-{key}/data"
        and hist["count"] == 432,
        "historical order",
    )
    return [
        Path(repo) / manifest,
        *[Path(repo) / root / f"model-{s}-{i}-{k}" / "data" for k in keys],
    ]


def _decode(raw, dataset, name):
    # V12 stored CPU tensors and three FP64 NumPy arrays in a torch archive.
    # No dynamic module imports or arbitrary pickle reconstruction.
    allowed = [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(allowed):
        item = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    require(
        type(item) is tuple and len(item) == 3 and item[:2] == (dataset, name), "model provenance"
    )
    state = item[2]
    require(
        type(state) is dict
        and set(state)
        == {
            "initial",
            "final",
            "scales",
            "continuous",
            "head",
            "pca",
            "seed",
            "s",
            "diag",
            "single_class",
        },
        "historical schema",
    )
    return state


def _array(x, shape):
    require(
        type(x) is np.ndarray
        and x.dtype == np.float64
        and x.shape == shape
        and np.isfinite(x).all(),
        "FP64 array",
    )


def _verify_state(cfg, track, graphs, s, seed, state):
    require(
        type(state["seed"]) is int
        and state["seed"] == seed
        and type(state["s"]) is int
        and state["s"] == s
        and state["single_class"] is False,
        "historical source or seed",
    )
    diag = state["diag"]
    require(
        set(diag)
        == {
            "initial_sha256",
            "final_sha256",
            "order_sha256",
            "updates",
            "ce",
            "head",
            "source_metrics",
            "source_prediction_sha256",
        }
        and np.isfinite(diag["ce"]),
        "historical diagnostics",
    )
    n = len(graphs)
    order = sha256()
    rng = shuffle(cfg, seed, s, None)
    for _ in range(200):
        order.update(rng.permutation(n).tobytes())
    require(
        diag["order_sha256"] == order.hexdigest() and diag["updates"] == 200 * ((n + 63) // 64),
        "historical schedule",
    )
    net = Backbone(cfg, track, seed).requires_grad_(False).eval()
    expected, initial_hash = snapshot(net)
    require(diag["initial_sha256"] == initial_hash, "historical initialization")
    for key in ("initial", "final"):
        weights = state[key]
        require(list(weights) == list(expected), "historical layers")
        for k, value in weights.items():
            require(
                type(value) is torch.Tensor
                and value.shape == expected[k].shape
                and value.dtype == torch.float32
                and torch.isfinite(value).all(),
                "historical weights",
            )
        net.load_state_dict(weights, strict=True)
        require(snapshot(net)[1] == diag[key + "_sha256"], "historical weight digest")

    moments = continuous(graphs)
    require(state["continuous"] == moments, "historical continuous stats")
    X, scales = features(net, graphs, moments)
    require(state["scales"] == scales, "historical readout")
    d = X.shape[1]
    require(set(state["pca"]) == {"center", "axes"}, "historical PCA")
    _array(state["pca"]["center"], (d,))
    _array(state["pca"]["axes"], (d, 7))
    head = state["head"]
    require(set(head) == {"theta", "diag"} and head["diag"] == diag["head"], "historical LR")
    info = head["diag"]
    require(
        set(info) == {"status", "message", "steps", "objective", "grad_inf"}
        and info["status"] == 0
        and 0 <= info["steps"] < 1000
        and np.isfinite([info["objective"], info["grad_inf"]]).all(),
        "historical LR fit",
    )
    _array(head["theta"], (d + 1,))
    p = probability(head, X)
    require(
        sha256(p.tobytes()).hexdigest() == diag["source_prediction_sha256"], "historical prediction"
    )
    # Do not forward historical PCA, training losses or source metrics to prediction.
    return dict(
        dataset=cfg["dataset"],
        track=track,
        seed=seed,
        s=s,
        continuous=moments,
        scales=scales,
        final=state["final"],
        head={"theta": head["theta"]},
        diag={k: v for k, v in diag.items() if k.endswith("_sha256") or k == "updates"},
    )


def replay(cfg, track, repo, s, i, graphs):
    paths = history_files(cfg, track, repo, s, i)
    ids = domain_ids(cfg, repo, s)
    require(np.array_equal([g["id"] for g in graphs], ids), "historical roster")
    validate_view(cfg, track, graphs)
    key = paths[0].relative_to(repo).as_posix()
    manifest = json.loads(verified(paths[0], cfg["pins"][key]))
    require(
        manifest["dataset"] == cfg["dataset"] and manifest["smoke"] is False, "historical manifest"
    )
    models = []
    for j, path in enumerate(paths[1:]):
        name = path.parent.name
        digest = manifest["files"][name]
        raw = verified(path, digest)
        state = _decode(raw, cfg["dataset"], name)
        seed = i if j == 0 else 1000 + 100 * i + j
        model = _verify_state(cfg, track, graphs, s, seed, state)
        models.append(dict(model, member_sha256=digest))
    return models
