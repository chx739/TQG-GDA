"""Synthetic TU records, graph order and answer calibration. No actual class files."""

from hashlib import sha256
from pathlib import Path
import json
import os

import numpy as np
import pytest

import answers13 as rules
import inputs13 as inp


@pytest.fixture(params=["Mutagenicity", "NCI1", "PROTEINS"])
def cfg(request):
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / "datasets" / request.param / "plan.json"
        ).read_bytes()
    )


def records(cfg, track):
    name = cfg["dataset"]
    cfg["domain_counts"] = [1] * 4
    fields = dict(
        A=b"2,1\n1,2\n1,2\n2,1\n",
        graph_indicator=b"1\n1\n1\n2\n3\n4\n",
        node_labels=f"{min(cfg['node_categories'])}\n".encode() * 6,
    )
    if name == "PROTEINS":
        fields["node_attributes"] = b"-1.5\n0\n3\n1\n3\n7\n"
    if name == "Mutagenicity" and track == "S":
        fields["edge_labels"] = b"2\n0\n2\n0\n"
    return {f"{name}_{k}.txt": v for k, v in fields.items()}


@pytest.mark.parametrize("track", ["U", "S"])
def test_tu_fields_and_multigraph(cfg, track, tmp_path):
    data = records(cfg, track)
    files = inp.raw_files(cfg, track, tmp_path)
    assert {p.name for p in files} == set(data)
    for p in files:
        p.write_bytes(data[p.name])
        cfg["tracks"][track]["raw_sha256"][p.name] = sha256(data[p.name]).hexdigest()
    gs = inp.load_graphs(cfg, track, tmp_path)
    assert [g["id"] for g in gs] == list(range(4))
    g = gs[0]
    assert g["x"].tolist() == [[0], [0], [0]]
    assert g["edge_index"].tolist() == [[0, 0, 1, 1], [1, 1, 0, 0]]
    assert gs[1]["edge_index"].shape == (2, 0)
    assert np.allclose(rules.distances(3, g["edge_index"][:, :2]), [1 / 3, 0, 0, 2 / 3])
    if cfg["dataset"] == "Mutagenicity" and track == "S":
        assert g["edge_attr"].ravel().tolist() == [0, 2, 0, 2]
        with pytest.raises(ValueError, match="track"):
            inp.validate_view(cfg, "U", gs)
        with pytest.raises(ValueError, match="track"):
            list(inp._tu(cfg, "U", data))
    else:
        assert g["edge_attr"] is None
    if cfg["dataset"] == "PROTEINS":
        assert g["continuous"].ravel().tolist() == [-1.5, 0, 3]
    files[0].write_bytes(b"")
    with pytest.raises(ValueError, match="SHA256"):
        inp.load_graphs(cfg, track, tmp_path)


def test_reject_invalid_tu(cfg):
    data = records(cfg, "S")
    bad = dict(A=[b"1,1", b"1,2", b"1,4\n4,1", b"7,1"], node_labels=[b"99\n" * 6, b"0.0\n" * 6])
    if cfg["dataset"] == "PROTEINS":
        bad["node_attributes"] = [b"nan\n" * 6, b"4"]
    if cfg["dataset"] == "Mutagenicity":
        bad["edge_labels"] = [b"1\n0\n2\n0", b"3\n" * 4]
    for k, values in bad.items():
        for v in values:
            with pytest.raises(ValueError):
                list(inp._tu(cfg, "S", {**data, f"{cfg['dataset']}_{k}.txt": v}))


def test_synthetic_source_records_and_identity(cfg, tmp_path, monkeypatch):
    cfg["domain_counts"] = [2] * 4
    (tmp_path / "data").mkdir()

    def save(d, ids):
        p = inp.index_files(cfg, tmp_path)[d]
        np.save(p, np.asarray(ids))
        cfg["pins"][p.relative_to(tmp_path).as_posix()] = sha256(p.read_bytes()).hexdigest()

    for d in range(4):
        save(d, [7 - d, d])
    path = inp.label_path(cfg, tmp_path)
    path.write_bytes("".join(f"{v}\n" for v in cfg["graph_classes"] * 4).encode())
    calls = []
    pread = os.pread

    def traced(fd, n, offset):
        calls.append((n, offset))
        return pread(fd, n, offset)

    monkeypatch.setattr(os, "pread", traced)
    with pytest.raises(ValueError, match="roster"):
        inp.source_labels(cfg, tmp_path, tmp_path, 2, [2, 5])
    y = inp.source_labels(cfg, tmp_path, tmp_path, 2, [5, 2])
    assert calls == [(2, 10), (2, 4)] and y.tolist() == [1, 0]
    path.write_bytes(b"9\n" * 8)
    with pytest.raises(ValueError, match="encoding"):
        inp.source_labels(cfg, tmp_path, tmp_path, 2, [5, 2])
    save(3, [3, 3])
    with pytest.raises(ValueError, match="coverage"):
        inp.domain_ids(cfg, tmp_path, 2)


@pytest.mark.parametrize("track", ["U", "S"])
def test_answer_direct_hand_solve(cfg, track):
    source, target = [inp.fixture(cfg, track, d) for d in (0, 1)]
    y = np.arange(len(source)) % 2
    b = rules.fit_answers(cfg, track, source, y)
    assert len(b["diag"]["columns"]) == 36 and b["fallback"] is None
    assert ("edge_attr" in b["seen"]) == (cfg["dataset"] == "Mutagenicity" and track == "S")
    A = rules.labels(b, source)
    assert len({rules.canonical(a) for a in [*A.T, y]}) == A.shape[1] + 1
    B = A - A.mean(0)
    B /= np.linalg.norm(B, axis=0)
    z = y - y.mean()
    w = np.linalg.solve(B.T @ B + np.eye(B.shape[1]), B.T @ (z / np.linalg.norm(z)))
    expected = (rules.labels(b, target) - A.mean(0)) @ w
    assert np.allclose(rules.answer_delta(cfg, track, b, target), expected, rtol=0, atol=1e-13)
    assert not rules.answer_delta(cfg, track, b, target[:1]).any()
    fallback = rules.fit_answers(cfg, track, source, np.zeros(len(y)))
    assert not rules.answer_delta(cfg, track, fallback, target).any()


def test_threshold_and_group_removal():
    assert rules.threshold(np.array([0, 1, 1, 2]), 2) == 0.5
    a = np.array([0, 1, 0, 1])
    assert rules.unique_mask(np.column_stack([a, 1 - a, a, [0, 0, 1, 1]])).tolist() == [
        False
    ] * 3 + [True]


def test_fixture_view_alignment(cfg):
    for u, s in zip(inp.fixture(cfg, "U", 1), inp.fixture(cfg, "S", 1), strict=True):
        assert u["edge_attr"] is None
        for key in ("id", "edge_index", "x", "continuous"):
            assert np.array_equal(u[key], s[key])
    u["x"][0, 0] = -1
    with pytest.raises(ValueError, match="categorical"):
        inp.validate_view(cfg, "U", [u])
