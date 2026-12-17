"""Pinned TU history. Only replay sees predictions, only scoring sees metrics."""

import io
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inputs11 import check_domain, dataset, domain_ids, index_files, require, verified


def _check(cfg, source, seed, target=None):
    require(dataset(cfg) != "molhiv", "no Strong track")
    check_domain(source)
    require(type(seed) is int and seed in range(3), "invalid seed")
    if target is not None:
        check_domain(target)
        require(source != target, "same domain")
    spec = cfg["strong_host"]
    require(cfg["history"]["init_key"] == spec["arm"] + "." + spec["head"], "Strong key")


def _path(repo, key):
    rel = Path(key)
    require(not rel.is_absolute() and ".." not in rel.parts, "invalid history path")
    return Path(repo) / rel


def state_files(cfg, repo, source, seed):
    _check(cfg, source, seed)
    h = cfg["history"]
    return [_path(repo, h["manifest"]), _path(repo, h["root"]) / f"src{source}/{seed}.state"]


def replay_files(cfg, repo, source, seed):
    paths = state_files(cfg, repo, source, seed) + index_files(cfg, repo)
    return paths + [
        _path(repo, cfg["history"]["root"]) / f"pair{source}{t}/{seed}.pred"
        for t in range(4)
        if t != source
    ]


def metric_files(cfg, repo):
    require(dataset(cfg) != "molhiv", "no historical scores")
    return [_path(repo, cfg["history"]["manifest"]).with_name("results_units.json")]


def _manifest(cfg, repo):
    h = cfg["history"]
    m = json.loads(verified(_path(repo, h["manifest"]), cfg["pins"][h["manifest"]]))
    require(m["run"]["dataset"] == dataset(cfg) and m["run"]["synthetic"] is False, "archive identity")
    expected = {f"src{s}/{i}.state" for s in range(4) for i in range(3)}
    expected.update(f"pair{s}{t}/{i}.pred" for s in range(4) for t in range(4) if s != t for i in range(3))
    require(
        set(h["private_sha256"]) == expected
        and all(h["private_sha256"][k] == m["files"][k] for k in expected),
        "history anchor",
    )
    require(m["assets"]["raw_sha256"] == cfg["raw_sha256"], "history inputs")
    for path in index_files(cfg, repo):
        key = path.relative_to(repo).as_posix()
        require(m["assets"]["pins"][key] == cfg["pins"][key], "history indices")
    return m


def _validate_model(cfg, model):
    spec = cfg["strong_host"]
    w = spec["width"]
    shapes = {
        "nodes.embeddings.0.weight": (len(cfg["node_categories"]), w),
        "nodes.continuous_scale": (0,),
        "edges.continuous_scale": (0,),
        "C0.weight": (2, 2 * w),
        "C0.bias": (2,),
    }
    if cfg["dataset"] == "Mutagenicity":
        shapes["edges.embeddings.0.weight"] = (3, w)
    if cfg["dataset"] == "PROTEINS":
        shapes.update({"moments": (2,), "projection.weight": (w, 1)})
    for j in range(spec["layers"]):
        for k in (0, 2, 3):
            shapes[f"layers.{j}.{k}.weight"] = (w,) if k == 3 else (w, w)
            shapes[f"layers.{j}.{k}.bias"] = (w,)
    require(set(model) == set(shapes), "backbone parameter names")
    for name, shape in shapes.items():
        x = model[name]
        dtype = torch.float64 if name == "moments" else torch.float32
        require(x.dtype == dtype and x.shape == shape and torch.isfinite(x).all(), "backbone tensor")


def strong_state(cfg, repo, source, seed):
    _, path = state_files(cfg, repo, source, seed)
    manifest = _manifest(cfg, repo)
    raw = verified(path, manifest["files"][f"src{source}/{seed}.state"])
    spec = cfg["strong_host"]
    arm = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)[spec["arm"]]
    model = arm["model"]
    _validate_model(cfg, model)
    linear = arm["linear"]
    scales = {k: float(linear["scales"][k]) for k in "mxhd"}
    require(scales["m"] == 1 and all(np.isfinite(v) and v > 0 for v in scales.values()), "readout scales")
    head = np.asarray(linear["heads"][spec["head"]], dtype=np.float64)
    size = spec["width"] * (2 if spec["head"] == "R16" else 1)
    require(head.shape == (size + 1,) and np.isfinite(head).all(), "readout head")
    return dict(model={k: v.detach().clone() for k, v in model.items()}, scales=scales, head=head.tolist())


def _unit(cfg, source, target, seed):
    prefix = dataset(cfg)[0]
    return f"{seed}-{prefix}{source}-{prefix}{target}"


@torch.no_grad()
def _r0(rows, model, layers):
    """Independent old MeanMax CPU check. Never part of a training state."""
    margins = []
    for start in range(0, len(rows), 64):
        batch = rows[start : start + 64]
        sizes = [len(g["x"]) for g in batch]

        def stack(key):
            return torch.from_numpy(np.concatenate([g[key] for g in batch]))

        def linear(x, name):
            return F.linear(x, model[name + ".weight"], model.get(name + ".bias"))

        h = F.embedding(stack("x")[:, 0], model["nodes.embeddings.0.weight"])
        if "moments" in model:
            mean, std = model["moments"]
            h += linear(((stack("continuous") - mean) / std).float(), "projection")
        src, dst = torch.from_numpy(
            np.concatenate(
                [g["edge_index"] + off for g, off in zip(batch, np.cumsum([0] + sizes[:-1]))], axis=1
            )
        )
        e = None
        if "edges.embeddings.0.weight" in model:
            e = F.embedding(stack("edge_attr")[:, 0], model["edges.embeddings.0.weight"])
        for j in range(layers):
            msg = h[src] if e is None else h[src] + e
            z = h + torch.zeros_like(h).index_add(0, dst, msg.relu())
            prefix = f"layers.{j}."
            z = linear(linear(z, prefix + "0").relu(), prefix + "2")
            h = F.layer_norm(z, (z.size(1),), model[prefix + "3.weight"], model[prefix + "3.bias"]).relu()
        mean = torch.segment_reduce(h, "mean", lengths=torch.tensor(sizes), unsafe=True)
        maximum = torch.stack([chunk.amax(0) for chunk in h.split(sizes)])
        logits = linear(torch.cat((mean, maximum), dim=1), "C0").double()
        margins.extend((logits[:, 1] - logits[:, 0]).tolist())
    return np.asarray(margins)


def replay(cfg, repo, source, seed, domains):
    from model11 import predict

    state = strong_state(cfg, repo, source, seed)
    manifest = _manifest(cfg, repo)
    ids = [domain_ids(cfg, repo, d).tolist() for d in range(4)]
    require(manifest["ids"] == ids, "historical order")
    for d in range(4):
        require([g["id"] for g in domains[d]] == ids[d], "graph order")
    if dataset(cfg) == "PROTEINS":
        x = torch.from_numpy(np.concatenate([g["continuous"] for g in domains[source]]))[:, 0]
        moments = torch.stack([x.mean(), x.std(correction=0).clamp_min(1e-6)])
        require(torch.equal(state["model"]["moments"], moments), "source moments")
    h = cfg["history"]
    evidence = []
    for target in range(4):
        if target == source:
            continue
        key = f"pair{source}{target}/{seed}.pred"
        row = json.loads(verified(_path(repo, h["root"]) / key, manifest["files"][key]))
        graphs = domains[target]
        require(
            row["unit"] == _unit(cfg, source, target, seed)
            and row["ids"] == ids[target]
            and row["source_ids"] == ids[source]
            and row["edges"] == [g["edge_index"].shape[1] // 2 for g in graphs],
            "prediction identity",
        )

        def error(name, margins):
            ref = np.asarray(row["margin"][name], dtype=np.float64)
            require(
                ref.shape == margins.shape == (len(graphs),) and margins.dtype == np.float64,
                "margin layout",
            )
            err = float(np.abs(margins - ref).max())
            require(err < 1e-6, f"{name} replay failed {key}, error={err}")
            return err

        r0 = _r0(graphs, state["model"], cfg["strong_host"]["layers"])
        evidence.append(
            dict(
                source=source,
                target=target,
                seed=seed,
                max_abs=error(h["init_key"], predict(cfg, graphs, state)),
                r0_max_abs=error(cfg["strong_host"]["arm"] + ".R0", r0),
            )
        )
    return evidence


def historical(cfg, repo, source, target, seed):
    """Call only after freeze and validation of the score/verify receipt chain."""
    _check(cfg, source, seed, target)
    (path,) = metric_files(cfg, repo)
    units = json.loads(verified(path, cfg["pins"][path.relative_to(repo).as_posix()]))
    row = units[_unit(cfg, source, target, seed)][cfg["history"]["init_key"]]
    require(
        set(row) == {"acc", "auc", "nll"}
        and all(np.isfinite(v) for v in row.values())
        and 0 <= row["acc"] <= 100
        and 0 <= row["auc"] <= 100
        and row["nll"] >= 0,
        "history metrics",
    )
    return row
