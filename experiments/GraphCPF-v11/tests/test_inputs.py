"""CPU-only synthetic files. No real categories, checkpoints or historical scores."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import history11 as H
import inputs11 as I
import labels11 as L

TU = ["Mutagenicity", "NCI1", "PROTEINS"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cfg_for(name):
    return json.loads((ROOT / "datasets" / name / "plan.json").read_bytes())


def prepare_indices(name, tmp_path):
    cfg = cfg_for(name)
    cfg["domain_counts"] = [2] * 4
    (tmp_path / "data").mkdir()
    for d, path in enumerate(I.index_files(cfg, tmp_path)):
        np.save(path, np.array([d + 4, d], dtype=np.int32))
        cfg["pins"]["data/" + path.name] = sha(path.read_bytes())
    return cfg


@pytest.mark.parametrize("name", TU + ["molhiv"])
def test_graph_fixture_and_index_integrity(tmp_path, name):
    cfg = prepare_indices(name, tmp_path)
    for d in range(4):
        graphs = I.fixture(cfg, d)
        assert [g["id"] for g in graphs] == I.domain_ids(cfg, tmp_path, d, smoke=True).tolist()
        assert I.domain_ids(cfg, tmp_path, d).tolist() == [d + 4, d]
        for g in graphs:
            assert set(g) == {"id", "x", "edge_index", "edge_attr", "continuous"}
            assert g["x"].dtype == g["edge_index"].dtype == np.int64
            assert g["x"].shape[1] == (9 if name == "molhiv" else 1)
    path = I.index_files(cfg, tmp_path)[3]
    np.save(path, np.array([4, 3]))
    with pytest.raises(ValueError, match="SHA256"):
        I.domain_ids(cfg, tmp_path, 0)
    cfg["pins"]["data/" + path.name] = sha(path.read_bytes())
    with pytest.raises(ValueError, match="coverage"):
        I.domain_ids(cfg, tmp_path, 0)


@pytest.mark.parametrize("name", TU)
def test_tu_pread_only_authorized_offsets(tmp_path, monkeypatch, name):
    cfg = prepare_indices(name, tmp_path)
    path = I.label_path(cfg, tmp_path)
    lo, hi = cfg["graph_classes"]
    # Unapproved rows are deliberately invalid.
    path.write_bytes(f"x\n{lo}\nx\nx\nx\n{hi}\nx\nx\n".encode())
    pread = os.pread
    calls = []

    def read(fd, n, off):
        calls.append((n, off))
        return pread(fd, n, off)

    monkeypatch.setattr(os, "pread", read)
    assert I.source_labels(cfg, tmp_path, tmp_path, 1).tolist() == [1, 0]
    assert calls == [(2, 10), (2, 2)]
    with pytest.raises(ValueError, match="encoding"):
        I.source_labels(cfg, tmp_path, tmp_path, 0)


def test_trusted_gzip_scope_and_recipient(tmp_path):
    cfg = prepare_indices("molhiv", tmp_path)
    raw = I.label_path(cfg, tmp_path)
    raw.write_bytes(gzip.compress(b"0\n" * 4 + b"1\n" * 4))
    with pytest.raises(ValueError, match="trusted"):
        I.source_labels(cfg, tmp_path, tmp_path, 0)
    with pytest.raises(ValueError, match="domain"):
        L.trusted_records(cfg, tmp_path, tmp_path, -1)
    packet = L.trusted_records(cfg, tmp_path, tmp_path, 2)
    assert json.loads(packet) == dict(dataset="molhiv", domain=2, ids=[6, 2], y=[1, 0])
    raw.unlink()
    assert L.accept_records(cfg, tmp_path, 2, packet, sha(packet)).tolist() == [1, 0]
    with pytest.raises(ValueError, match="digest"):
        L.accept_records(cfg, tmp_path, 2, packet, "0" * 64)
    with pytest.raises(ValueError, match="identity"):
        L.accept_records(cfg, tmp_path, 1, packet, sha(packet))
    for ids, y in [([2, 6], [0, 1]), ([7, 3], [1, 0]), ([6, 2], [True, 0]), ([6, 2], [1, 2])]:
        bad = L._packet(2, np.array(ids), y)
        with pytest.raises(ValueError):
            L.accept_records(cfg, tmp_path, 2, bad, sha(bad))
    for data in [b"1\n" * 7, b"1\n" * 9, b"1\n" * 7 + b"x\n"]:
        raw.write_bytes(gzip.compress(data))
        with pytest.raises(ValueError):
            L.trusted_records(cfg, tmp_path, tmp_path, 2)


def test_service_separate_landlock_processes(tmp_path):
    cfg = prepare_indices("molhiv", tmp_path)
    raw = I.label_path(cfg, tmp_path)
    raw.write_bytes(gzip.compress(b"0\n" * 4 + b"1\n" * 4))
    script = """
from pathlib import Path
import sys,json
import inputs11 as I, labels11 as L, protection11 as P
cfg=json.loads(sys.argv[1])
root=Path.cwd()
raw=I.label_path(cfg,root)
packet=root/'packet'
service=len(sys.argv)==2
P.allow_reads([sys.prefix,*I.index_files(cfg,root),raw if service else packet],[])
P.check_denied([packet if service else raw])
if service:
    sys.stdout.buffer.write(L.trusted_records(cfg,root,root,0))
else:
    assert L.accept_records(cfg,root,0,packet.read_bytes(),sys.argv[2]).tolist()==[1,0]
"""
    args = [sys.executable, "-B", "-c", script, json.dumps(cfg)]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    packet = tmp_path / "packet"
    packet.touch(mode=0o600)
    data = subprocess.check_output(args, cwd=tmp_path, env=env)
    packet.write_bytes(data)
    subprocess.run(args + [sha(data)], cwd=tmp_path, env=env, check=True)


def put_raw(cfg, tmp_path, fields):
    for p in I.raw_files(cfg, tmp_path):
        data = (
            fields[p.name.split(".")[0]] if cfg["dataset"] == "molhiv" else fields[p.stem.split("_", 1)[1]]
        )
        if cfg["dataset"] == "molhiv":
            data = gzip.compress(data)
        p.write_bytes(data)
        cfg["raw_sha256"][p.name] = sha(data)


@pytest.mark.parametrize("name", TU)
def test_tu_stage_edges_and_precision(tmp_path, name):
    cfg = cfg_for(name)
    cfg["domain_counts"] = [1] * 4
    fields = dict(
        graph_indicator=b"1\n1\n2\n3\n4\n",
        node_labels=b"1\n" * 5,
        node_attributes=b"0.123456789012345\n" * 5,
        edge_labels=b"1\n1\n0\n0\n",
        A=b"2,1\n1,2\n1,2\n2,1\n",
    )
    put_raw(cfg, tmp_path, fields)
    graphs = I.load_graphs(cfg, tmp_path)
    assert graphs[0]["edge_index"].tolist() == [[0, 0, 1, 1], [1, 1, 0, 0]]
    assert graphs[1]["edge_index"].shape == (2, 0)
    assert graphs[0]["x"][0, 0] == (0 if name == "NCI1" else 1)
    if name == "PROTEINS":
        assert graphs[0]["continuous"].dtype == np.float64
        assert graphs[0]["continuous"][0, 0] == 0.123456789012345
    if name == "Mutagenicity":
        assert graphs[0]["edge_attr"].ravel().tolist() == [0, 1, 0, 1]
        put_raw(cfg, tmp_path, dict(fields, edge_labels=b"0\n1\n0\n0\n"))
        with pytest.raises(ValueError, match="unpaired"):
            I.load_graphs(cfg, tmp_path)
    for bad in [b"1,1\n", b"1,2\n", b"2,3\n", b"6,1\n"]:
        put_raw(cfg, tmp_path, dict(fields, A=bad, edge_labels=b"0\n"))
        with pytest.raises(ValueError):
            I.load_graphs(cfg, tmp_path)
    put_raw(cfg, tmp_path, dict(fields, A=b"", edge_labels=b""))
    assert all(g["edge_index"].shape == (2, 0) for g in I.load_graphs(cfg, tmp_path))
    I.raw_files(cfg, tmp_path)[0].write_bytes(b"tamper")
    with pytest.raises(ValueError, match="SHA256"):
        I.load_graphs(cfg, tmp_path)


def test_mol_local_bonds_and_categories(tmp_path):
    cfg = cfg_for("molhiv")
    cfg["domain_counts"] = [1] * 4
    fields = {
        "num-node-list": b"3\n" * 4,
        "num-edge-list": b"2\n" * 4,
        "node-feat": b"0,1,2,3,4,5,0,0,1\n" * 12,
        "edge": b"2,0\n1,2\n" * 4,
        "edge-feat": b"1,2,0\n2,3,1\n" * 4,
    }
    put_raw(cfg, tmp_path, fields)
    g = I.load_graphs(cfg, tmp_path)[3]
    assert g["edge_index"].tolist() == [[2, 1, 0, 2], [0, 2, 2, 1]]
    assert g["edge_attr"].tolist() == [[1, 2, 0], [2, 3, 1]] * 2
    for bad in [b"2,0\n0,2\n", b"2,0\n1,3\n", b"0,0\n1,2\n"]:
        put_raw(cfg, tmp_path, dict(fields, edge=bad * 4))
        with pytest.raises(ValueError):
            I.load_graphs(cfg, tmp_path)
    put_raw(cfg, tmp_path, {**fields, "edge-feat": b"5,0,1\n" * 8})
    with pytest.raises(ValueError, match="categorical"):
        I.load_graphs(cfg, tmp_path)


def _archive(tmp_path, cfg):
    """Known analytic margins. Constant final LayerNorm bias makes every node one."""
    from nn11 import synthetic_strong

    domains = [I.fixture(cfg, d, n=2) for d in range(4)]
    ids = [I.domain_ids(cfg, tmp_path, d).tolist() for d in range(4)]
    for d in range(4):
        for g, gid in zip(domains[d], ids[d]):
            g["id"] = gid
    h = cfg["history"]
    h.update(root="payload", manifest="public/blind_manifest.json")
    files = {}
    h["private_sha256"] = files
    spec = cfg["strong_host"]
    arm = spec["arm"]
    for s in range(4):
        for seed in range(3):
            raw = synthetic_strong(cfg, domains[s], s, seed)
            model = raw["model"]
            layer = f"layers.{spec['layers']-1}.3"
            model[layer + ".weight"].zero_()
            model[layer + ".bias"].fill_(1)
            model["C0.bias"][1] = 0.5
            head = np.zeros(len(raw["head"]))
            head[0] = 2.0
            head[-1] = s + seed / 10
            blob = {
                arm: dict(
                    model=model,
                    linear=dict(
                        scales=raw["scales"], heads={spec["head"]: head.tolist(), "unused": [-1.0]}
                    ),
                    unused="drop",
                ),
                "unused": 42,
            }
            key = f"src{s}/{seed}.state"
            path = tmp_path / h["root"] / key
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(blob, path)
            files[key] = sha(path.read_bytes())
            for t in range(4):
                if t == s:
                    continue
                key = f"pair{s}{t}/{seed}.pred"
                path = tmp_path / h["root"] / key
                path.parent.mkdir(parents=True, exist_ok=True)
                size = np.array([len(g["x"]) for g in domains[t]])
                factor = {
                    "R1": np.ones(len(size)),
                    "R2": np.full(len(size), 0.65),
                    "R16": 0.45 * np.sqrt(size),
                }[spec["head"]]
                margin = {arm + ".R0": [0.5] * len(size), h["init_key"]: (2 * factor + head[-1]).tolist()}
                row = dict(
                    unit=H._unit(cfg, s, t, seed),
                    ids=ids[t],
                    source_ids=ids[s],
                    edges=[g["edge_index"].shape[1] // 2 for g in domains[t]],
                    margin=margin,
                )
                path.write_text(json.dumps(row))
                files[key] = sha(path.read_bytes())
    manifest = dict(
        run=dict(dataset=cfg["dataset"], synthetic=False),
        ids=ids,
        assets=dict(raw_sha256=cfg["raw_sha256"], pins=cfg["pins"]),
        files=files,
    )
    path = tmp_path / h["manifest"]
    path.parent.mkdir()
    path.write_text(json.dumps(manifest))
    cfg["pins"][h["manifest"]] = sha(path.read_bytes())
    return domains


@pytest.mark.parametrize("name", TU)
def test_synthetic_history_all_units_and_tamper(tmp_path, name):
    cfg = prepare_indices(name, tmp_path)
    domains = _archive(tmp_path, cfg)
    state = I.strong_state(cfg, tmp_path, 0, 0)
    assert set(state) == {"model", "scales", "head"}
    assert state["head"][0] == 2.0
    rows = [r for s in range(4) for i in range(3) for r in H.replay(cfg, tmp_path, s, i, domains)]
    assert len(rows) == 36 and max(r["max_abs"] for r in rows) < 1e-12
    assert max(r["r0_max_abs"] for r in rows) == 0
    if name == "PROTEINS":
        domains[0][0]["continuous"] += 100
        with pytest.raises(ValueError, match="moments"):
            H.replay(cfg, tmp_path, 0, 0, domains)
        domains[0][0]["continuous"] = I.fixture(cfg, 0, 2)[0]["continuous"]
    domains[1].reverse()
    with pytest.raises(ValueError, match="graph order"):
        H.replay(cfg, tmp_path, 0, 0, domains)
    domains[1].reverse()
    pred = H.replay_files(cfg, tmp_path, 0, 0)[-1]
    # A numerically wrong prediction must fail even with internally consistent file hashes.
    h = cfg["history"]
    manifest_path = tmp_path / h["manifest"]
    manifest = json.loads(manifest_path.read_bytes())
    key = pred.relative_to(tmp_path / h["root"]).as_posix()
    pristine = pred.read_bytes()
    for output in (h["init_key"], cfg["strong_host"]["arm"] + ".R0"):
        row = json.loads(pristine)
        row["margin"][output][0] += 2e-6
        pred.write_text(json.dumps(row))
        manifest["files"][key] = h["private_sha256"][key] = sha(pred.read_bytes())
        manifest_path.write_text(json.dumps(manifest))
        cfg["pins"][h["manifest"]] = sha(manifest_path.read_bytes())
        with pytest.raises(ValueError, match="replay failed"):
            H.replay(cfg, tmp_path, 0, 0, domains)
    pred.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="SHA256"):
        H.replay(cfg, tmp_path, 0, 0, domains)
    state_file = H.state_files(cfg, tmp_path, 0, 0)[1]
    state_file.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="SHA256"):
        I.strong_state(cfg, tmp_path, 0, 0)
    cfg["history"]["private_sha256"]["src0/0.state"] = sha(b"tamper")
    with pytest.raises(ValueError, match="anchor"):
        I.strong_state(cfg, tmp_path, 0, 0)


def test_scoring_reference_only_pinned_unit(tmp_path):
    cfg = cfg_for("NCI1")
    cfg["history"]["manifest"] = "public/blind_manifest.json"
    (path,) = H.metric_files(cfg, tmp_path)
    path.parent.mkdir()
    metrics = dict(acc=50.0, auc=75.0, nll=0.5)
    path.write_text(json.dumps({"1-N2-N0": {"D2W64.R16": metrics}}))
    cfg["pins"]["public/results_units.json"] = sha(path.read_bytes())
    assert H.historical(cfg, tmp_path, 2, 0, 1) == metrics
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA256"):
        H.historical(cfg, tmp_path, 2, 0, 1)
