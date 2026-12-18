"""Synthetic teachers and V12 archive validation. Actual replay belongs to flow preflight."""

from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import history13 as history
import host13 as host
import inputs13 as inp


@pytest.fixture(params=["NCI1", "PROTEINS", "Mutagenicity"])
def cfg(request):
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / "datasets" / request.param / "plan.json"
        ).read_bytes()
    )


@pytest.mark.parametrize("track", ["U", "S"])
def test_teacher_schedule_and_native_prefix(cfg, track):
    gs = inp.fixture(cfg, track, 2, n=69)
    y = np.arange(len(gs)) % 2
    seeds = host.teacher_seeds(cfg, 2, 1, 7, 3, 13003)
    expected = np.random.SeedSequence([13003, cfg["dataset_code"], 2, 1, 7, 3]).generate_state(2)
    assert np.array_equal(seeds, expected)
    assert (
        len(
            {
                seeds,
                host.teacher_seeds(cfg, 2, 1, 7, 3, 13002),
                host.teacher_seeds(cfg, 2, 1, 8, 3, 13004),
            }
        )
        == 3
    )
    with pytest.raises(ValueError):
        host.teacher_seeds(cfg, 2, 1, 8, 3, 13002)
    rng = torch.get_rng_state()
    trainer = host.benchmark(cfg, track, gs, y, 2, *seeds)
    assert [trainer.step() for _ in range(4)] == [64, 5, 64, 5]
    times = {}
    model = trainer.finish(times)
    assert set(times) == {"init", "gnn", "readout", "head"} and min(times.values()) >= 0
    pcg = np.random.Generator(np.random.PCG64(seeds[1]))
    assert (
        model["diag"]["order_sha256"]
        == sha256(b"".join(pcg.permutation(69).tobytes() for _ in range(2))).hexdigest()
    )
    assert model["diag"]["updates"] == 4
    assert torch.equal(rng, torch.get_rng_state())
    cache = host.prefix(cfg, track, model, gs)
    assert all(not v.requires_grad for v in cache["layer"].parameters())
    assert cache["h"].dtype == cache["msg"].dtype == cache["z0"].dtype == torch.float32
    assert cache["w"].dtype == torch.float64
    blocks = [sum(cache["sizes"][:64]), sum(cache["sizes"][64:])]
    z = cache["z0"].requires_grad_()
    out = torch.cat([cache["layer"](a) for a in z.split(blocks)])
    out.sum().backward()
    assert z.grad.abs().max() > 0
    p = host.readout(cache, out)
    assert np.array_equal(p, cache["p"]) and np.array_equal(p, host.predict(cfg, track, model, gs))
    assert sha256(p.tobytes()).hexdigest() == model["diag"]["source_prediction_sha256"]
    if cfg["dataset"] == "PROTEINS":
        z = np.concatenate([g["continuous"] for g in gs])
        assert model["continuous"] == (z.mean(), z.std())
        other = inp.fixture(cfg, track, 1)
        for g in other:
            g["continuous"][:] = 1000
        host.predict(cfg, track, model, other)
        assert model["continuous"] == (z.mean(), z.std())
    with pytest.raises(ValueError, match="single-class"):
        host.fit(cfg, track, gs, np.zeros(len(gs)), 2, *seeds, epochs=1)


def archive(cfg, track, gs):
    # A full 200-epoch synthetic teacher encoded with the V12 archive fields.
    s, i = 1, 2
    y = np.arange(len(gs)) % 2
    model = host.fit(cfg, track, gs, y, s, i, None)
    del model["dataset"], model["track"]
    d = len(model["head"]["theta"]) - 1
    model.update(
        initial=host.snapshot(host.Backbone(cfg, track, i))[0],
        single_class=False,
        pca={"center": np.zeros(d), "axes": np.zeros((d, 7))},
    )
    model["diag"]["source_metrics"] = {}
    stream = io.BytesIO()
    torch.save((cfg["dataset"], "model-1-2-strong", model), stream)
    return stream.getvalue()


@pytest.mark.parametrize("track", ["U", "S"])
def test_archive_decode_schedule_and_replay(cfg, track):
    gs = inp.fixture(cfg, track, 1, n=8)
    raw = archive(cfg, track, gs)
    with pytest.raises(ValueError, match="provenance"):
        history._decode(raw, cfg["dataset"], "model-0-2-strong")
    model = history._decode(raw, cfg["dataset"], "model-1-2-strong")
    audit = history._verify_state(cfg, track, gs, 1, 2, model)
    assert audit["diag"]["updates"] == 200
    rng = np.random.default_rng([2, 1] if cfg["dataset"] == "PROTEINS" else 2)
    order = sha256(b"".join(rng.permutation(8).tobytes() for _ in range(200)))
    assert audit["diag"]["order_sha256"] == order.hexdigest()
    assert "source_metrics" not in audit["diag"] and "pca" not in audit
    p = host.predict(cfg, track, audit, gs)
    assert sha256(p.tobytes()).hexdigest() == audit["diag"]["source_prediction_sha256"]
    for k in (
        "initial_sha256",
        "order_sha256",
        "final_sha256",
        "source_prediction_sha256",
        "updates",
    ):
        broken = deepcopy(model)
        broken["diag"][k] = 0
        with pytest.raises(ValueError):
            history._verify_state(cfg, track, gs, 1, 2, broken)
    model["head"]["theta"][0] = np.nan
    with pytest.raises(ValueError, match="FP64"):
        history._verify_state(cfg, track, gs, 1, 2, model)


@pytest.mark.parametrize("track", ["U", "S"])
def test_allowlist_order_and_rejection(cfg, track, tmp_path):
    paths = history.history_files(cfg, track, tmp_path, 1, 2)
    assert [p.parent.name for p in paths[1:]] == [
        "model-1-2-strong",
        *[f"model-1-2-ensemble{j}" for j in range(35)],
    ]
    assert len(paths) == 37 and paths[0].name == "blind_manifest.json"
    cfg["domain_counts"] = [8] * 4
    (tmp_path / "data").mkdir()
    for s, p in enumerate(inp.index_files(cfg, tmp_path)):
        np.save(p, np.arange(8) + s * 8)
        cfg["pins"][p.relative_to(tmp_path).as_posix()] = sha256(p.read_bytes()).hexdigest()
    gs = inp.fixture(cfg, track, 1, n=8)
    with pytest.raises(ValueError, match="roster"):
        history.replay(cfg, track, tmp_path, 1, 2, gs[::-1])
    paths[0].parent.mkdir(parents=True)
    paths[0].write_text(
        json.dumps(dict(smoke=False, dataset=cfg["dataset"], files={"model-1-2-strong": "0" * 64}))
    )
    cfg["pins"][paths[0].relative_to(tmp_path).as_posix()] = sha256(
        paths[0].read_bytes()
    ).hexdigest()
    paths[1].parent.mkdir(parents=True)
    paths[1].write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA256"):
        history.replay(cfg, track, tmp_path, 1, 2, gs)
    cfg["tracks"][track]["historical"]["member_keys"].reverse()
    with pytest.raises(ValueError, match="order"):
        history.history_files(cfg, track, tmp_path, 1, 2)


def test_r16_population_scaling_and_tied_max():
    v = [np.array([[1.0, 1.0], [3.0, 1.0]]), np.array([[2.0, 4.0]])]
    x, scales = host.summaries(v, "R16")
    assert np.allclose(x[:, :2] / scales["h"], [[2 * np.sqrt(2), np.sqrt(2)], [2, 4]])
    assert np.allclose(x[:, 2:] / scales["d"], [[1, 0], [0, 0]])
    h = torch.tensor([[1.0, 2.0], [1.0, 1.0]], requires_grad=True)
    host.mean_max(h, [2])[:, 2:].sum().backward()
    assert h.grad.tolist() == [[0.5, 1.0], [0.5, 0.0]]


def test_source_rms_and_lr_gradient():
    x = np.array([[1.0, 2.0], [2.0, 0.0], [3.0, 2.0]])
    y = np.array([0.0, 1.0, 1.0])
    design = np.column_stack([x, np.ones(3)])
    theta = np.array([1.0, 2.0, 3.0])
    _, grad = host.objective(theta, design, y)
    h = 1e-6
    numerical = np.array(
        [
            (host.objective(theta + v, design, y)[0] - host.objective(theta - v, design, y)[0])
            / (2 * h)
            for v in np.eye(3) * h
        ]
    )
    assert np.allclose(grad, numerical, rtol=0, atol=1e-8)
    X, scales = host.summaries([x], "R2")
    assert np.allclose(X, x.max(0) * scales["x"])
    assert np.isclose(np.mean(X**2), np.mean(x.mean(0) ** 2))
