import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import sys


@pytest.mark.parametrize("dataset", ["NCI1", "PROTEINS"])
def test_extension(dataset):
    env = dict(os.environ, GRAPHCPF_DATASET=dataset, CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", __file__], env=env, check=True)



def synthetic(root):
    raw = root / "raw"
    raw.mkdir()
    idx = []
    labels = []
    nodes = []
    indicator = []
    edges = []
    attributes = []
    for s in range(4):
        file = root / f"idx{s}.npy"
        np.save(file, np.arange(s * 24, (s + 1) * 24))
        idx.append(file)
        for j in range(24):
            n = 5 + j % 3
            start = len(nodes) + 1
            nodes.extend((np.arange(n) + j) % d.WIDTH + min(d.PLAN["node_categories"]))
            attributes.extend(np.arange(n) + j - 2)
            indicator.extend([24 * s + j + 1] * n)
            labels.append(d.PLAN["graph_classes"][j % 2])
            for i in range(start, start + n - 1):
                edges.extend([(i, i + 1), (i + 1, i)])

    hashes = {}
    for name, arr in [
        ("A", edges),
        *([("node_attributes", attributes)] if d.ID == "PROTEINS" else []),
        ("node_labels", nodes),
        ("graph_indicator", indicator),
    ]:
        f = raw / f"{d.ID}_{name}.txt"
        np.savetxt(f, arr, fmt="%d", delimiter=",")
        hashes[f.name] = d.sha(f.read_bytes())
    label = raw / "synthetic.txt"
    np.savetxt(label, labels, fmt="%d")
    return raw, idx, label, hashes


def audit_events(audit_log):
    audit_log.seek(0)
    lines = audit_log.read().decode().splitlines()
    audit_log.seek(0)
    audit_log.truncate()
    return [
        (role, *[set(map(Path, group)) for group in groups])
        for role, *groups in (
            json.loads(line[6:]) for line in lines if line.startswith("PROBE ")
        )
    ]


def check_matrix(events, work, receipt, raw, label):
    counts = Counter(e[0] for e in events)
    assert counts == dict(
        {
            "prepare-graphs": 1,
            "prepare-source": 4,
            "inner-train": 4,
            "inner-infer": 8,
            "inner-select": 8,
            "source-train": 4,
            "source-check": 8,
            "source-ready": 1,
            "blind-adapt": 8,
            "blind-coordinator": 1,
        }
    )
    caches = set((work / "cache").rglob("*.npz"))
    shards = set((work / "labels").rglob("*.npy"))
    assert len(caches) == 16 and len(shards) == 16
    prior = set(receipt.glob("prepare/*/prepare.json")) | {
        receipt / "source/source.json"
    }
    assert len(prior) == 5
    for role, read, write, denied in events:
        assert read.isdisjoint(denied)
        if role != "prepare-source":
            assert label in denied
        if role == "prepare-graphs":
            assert work / "cache/S" in write and set(d.raw_paths("S")) <= read
            continue
        if role == "prepare-source":
            assert caches <= denied
            assert all(
                d in denied for d in (work / "labels").iterdir() if d not in write
            )
            continue
        if role == "blind-coordinator":
            assert (
                prior <= denied and receipt / "blind" in write and receipt not in write
            )
            assert set(work.glob("blind/*/*.npz")) == read
        if role in ("source-ready", "blind-coordinator"):
            assert caches | shards <= denied
            continue
        if role == "source-check":
            folder = next(p.parent for p in read if p.name == "constants")
        else:
            (folder,) = write
        track, source, *_ = folder.name.split("_")

        def cache(s, suffix=""):
            return work / "cache" / track / f"domain_{s}{suffix}.npz"

        def shard(suffix=""):
            return work / "labels" / source / f"labels_s{source}{suffix}.npy"

        expected = {
            "inner-train": {cache(source, "_H"), shard("_H")},
            "inner-infer": {cache(source, k) for k in ("_Vlow", "_Vhigh")},
            "inner-select": {shard(k) for k in ("_Vlow", "_Vhigh")},
            "source-train": {cache(source), shard()},
            "source-check": set(),
            "blind-adapt": {cache(s) for s in "0123" if s != source},
        }[role]
        assert read & (caches | shards) == expected
        assert (caches | shards) - expected <= denied
        assert track == "S"
        if role == "blind-adapt":
            assert prior <= denied
            assert set(work.glob("locks/*/search_lock*")) <= denied
            assert set(work.glob("source/*/*")) - read <= denied


def run_synthetic(_):
    with (
        pytest.MonkeyPatch.context() as patch,
        tempfile.TemporaryFile(buffering=0) as log,
    ):
        closed_loop(patch, log)


def closed_loop(monkeypatch, audit_log):
    import torch._dynamo  # noqa: F401

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        raw, idx, label, hashes = synthetic(root)
        monkeypatch.setattr(p, "IDX", idx)
        monkeypatch.setattr(p, "LABEL", label)
        monkeypatch.setattr(d, "IDX", idx)
        monkeypatch.setattr(d, "RAW", raw)
        monkeypatch.setattr(d, "REPO", root)
        for key, value in dict(
            raw_sha256=hashes,
            pins={x.name: d.sha(x.read_bytes()) for x in idx},
            domain_counts=[24] * 4,
            edge_medians=[5] * 4,
        ).items():
            monkeypatch.setitem(d.PLAN, key, value)
        import host_ext as host

        group = d.graphs("S")[:24]
        c, shape, m, a, b = map(np.stack, zip(*map(d.describe, group)))
        protein = d.ID == "PROTEINS"
        assert a.shape == b.shape == (24, 10 if protein else 703)
        assert c.shape == (24, 5 if protein else 37) and shape.shape == (24, 8)
        assert np.isfinite(a).all() and np.any(a)
        assert d.phi(c, c, shape, shape, m, m)[0].shape == (24, 6)
        if protein:
            z = np.tanh(np.log1p(np.maximum(0, group[0]["continuous"])) / 3)
            np.testing.assert_allclose(c[0, -2:], [z.mean(), z.std()])
        net = host.network("S", 1)
        assert len(net.layers) == (3 if protein else 2)
        assert net.nodes.embedding_dim == (128 if protein else 64)
        assert net(host.batch(group, host.continuous(group), "cpu")).shape == (24, 2)
        y = np.arange(24) % 2
        model = host.fit("S", group, y, p.seeds("S", 1, 0, 0, False), 1, "cpu")
        assert model[1]["theta"].shape == (129,)
        assert model[1]["moments"] == host.continuous(group)
        assert np.isfinite(host.predict("S", model, group)).all()
        original = p.restrict_self

        def audit(read, write, deny, role):
            original(read, write, deny, role)
            # Record only probes that really completed in this restricted child.
            os.write(
                audit_log.fileno(),
                (
                    "PROBE " + json.dumps([role, read, write, deny], default=str) + "\n"
                ).encode(),
            )

        monkeypatch.setattr(p, "restrict_self", audit)
        paths = [root / k for k in ["work", "receipt", "reports"]]
        blind = p.automatic(
            *paths, n=2, w=2, gpu_workers=1, device="cpu", epochs=1, members=2
        )

        check_matrix(audit_events(audit_log), *paths[:2], raw, label)

        def run(v):
            return p.isolated([(p.rescore, *paths, blind, v, 2)], 1)[0]

        for path in (
            idx[0],
            paths[0] / "labels/0/labels_s0.npy",
            next(paths[0].rglob("search_lock*")),
            next(paths[0].rglob("t1.npz")),
        ):
            data = path.read_bytes()
            path.write_bytes(data + b"x")
            with pytest.raises(ValueError):
                run(False)
            events = audit_events(audit_log)
            assert [e[0] for e in events] == (
                ["receipt-check", "shard-check"]
                if path.suffix == ".npy" and path.name.startswith("labels")
                else ["receipt-check"]
            )
            path.write_bytes(data)
        assert run(False) == f"SCORED {blind} units=24 predictions=2064"
        assert run(True) == f"INDEPENDENT VERIFY {blind} units=24 predictions=2064 rescored=True"
        events = audit_events(audit_log)
        assert [e[0] for e in events] == [
            "receipt-check",
            "shard-check",
            "score",
            "receipt-check",
            "shard-check",
            "verify",
        ]
        for role, read, write, denied in events:
            if role == "receipt-check":
                assert not write and {label, *p.shard_paths(paths[0])} <= denied
            if role == "shard-check":
                assert not write and label in denied
            if role == "score":
                assert write == {paths[2], paths[1] / "score"}
        agg = json.loads((paths[2] / "results_aggregate.json").read_text())
        assert agg["dataset"] == d.ID
        assert f"source_{d.ID[0]}0" in agg["arms"]["S_Full"]["ACC"]
        (paths[2] / "REPORT.md").write_bytes(b"x")
        with pytest.raises(ValueError):
            run(True)



if __name__ == "__main__":
    import pipeline_ext as p
    import data_ext as d

    run_synthetic(None)
