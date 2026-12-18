import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src import data14 as d
from src import pipeline14 as p


def synthetic(root):
    raw = root / "raw"
    raw.mkdir()
    idx = []
    labels = []
    nodes = []
    indicator = []
    edges = []
    bonds = []
    for s in range(4):
        file = root / f"idx{s}.npy"
        np.save(file, np.arange(s * 24, (s + 1) * 24))
        idx.append(file)
        for j in range(24):
            n = 5 + j % 3
            start = len(nodes) + 1
            nodes.extend((np.arange(n) + j) % 14)
            indicator.extend([24 * s + j + 1] * n)
            labels.append(j % 2)
            for i in range(start, start + n - 1):
                edges.extend([(i, i + 1), (i + 1, i)])
                bonds.extend([i % 3] * 2)
    hashes = {}
    for name, arr in [
        ("A", edges),
        ("edge_labels", bonds),
        ("node_labels", nodes),
        ("graph_indicator", indicator),
    ]:
        f = raw / f"Mutagenicity_{name}.txt"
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
            assert work / "cache/S" in write and raw / "Mutagenicity_edge_labels.txt" in read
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


def test_closed_loop():
    # Keep the CPU-only miniature independent of autograd initialized by other tests.
    p.pool_map(run_synthetic, [None], 1, spawn=True)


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
        for mod in (p, d):
            monkeypatch.setattr(mod, "IDX", idx)
            monkeypatch.setattr(mod, "LABEL", label)
        monkeypatch.setattr(d, "RAW", raw)
        monkeypatch.setattr(d, "REPO", root)
        for key, value in dict(
            raw_sha256=hashes,
            pins={x.name: d.sha(x.read_bytes()) for x in idx},
            domain_counts=[24] * 4,
            edge_medians=[5] * 4,
        ).items():
            monkeypatch.setitem(d.PLAN, key, value)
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
        (paths[2] / "REPORT.md").write_bytes(b"x")
        with pytest.raises(ValueError):
            run(True)


def test_launch():
    text = subprocess.check_output(
        [
            "bash",
            "scripts/launch_mutagenicity.sh",
            "--dry-run",
            "--gpu-workers",
            "2",
            "--cpu-workers",
            "3",
            "--run-id",
            "test-only",
        ],
        text=True,
    )
    assert (
        "GPU_WORKERS=2 CPU_WORKERS=3" in text
        and "dry-run bash scripts/formal.sh" in text
    )


def gpu_init(barrier, *args):
    global START
    START = barrier
    p.train_init(*args)


def gpu_member(job):
    START.wait()
    return os.getpid(), p.train_task(job)


def test_gpu(capsys):
    p.gpu()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        x = {
            "graphs": np.array(
                [
                    dict(
                        x=(np.arange(4)[:, None] + j) % 14,
                        edge_index=np.array([[0, 1], [1, 0]]),
                        edge_attr=np.zeros((2, 1), dtype=int),
                        continuous=None,
                    )
                    for j in range(8)
                ],
                dtype=object,
            )
        }
        rng = np.random.default_rng(2)
        for k in ("C", "D", "A1", "A2"):
            x[k] = rng.normal(size=(8, 8))
        np.save(root / "y.npy", np.arange(8) % 2)
        denied = root / "denied"
        denied.write_bytes(b"test")
        for t in p.TRACKS:
            cache = root / f"{t}.npz"
            np.savez(cache, m=np.arange(8), **x)
            inputs = {f: d.sha(f.read_bytes()) for f in (cache, root / "y.npy")}
            runs = []
            count = p.CFG["hardware_budget"]["default_gpu_workers"]
            assert count == 12
            jobs = [(f"i0_{j}", p.seeds(t, 0, 0, j, False), 2) for j in range(count)]
            for w in (1, count):
                folder = p.mkdir(root / f"{t}{w}")
                gate = p.mp.get_context("spawn").Barrier(w)
                results = p.pool_map(
                    gpu_member,
                    jobs,
                    w,
                    True,
                    gpu_init,
                    (gate, t, inputs, folder, [denied], False, "cuda"),
                )
                pids = {pid for pid, _ in results}
                assert len(pids) == w
                with capsys.disabled():
                    print(f"GPU {t} W={w} member PIDs {sorted(pids)}", flush=True)
                runs.append(p.load_state(dict(r for pid, r in results)))
            from src.host14 import predict

            for a, b in zip(*runs, strict=True):
                assert a[0].keys() == b[0].keys()
                assert a[1]["theta"].tobytes() == b[1]["theta"].tobytes()
                assert all(a[0][k].tobytes() == b[0][k].tobytes() for k in a[0])
                assert (
                    predict(t, a, x["graphs"]).tobytes()
                    == predict(t, b, x["graphs"]).tobytes()
                )


def test_tail_perturbation():
    import torch._dynamo  # noqa: F401

    from src.host14 import fit, predict

    with tempfile.TemporaryDirectory() as td:
        raw, idx, label, hashes = synthetic(Path(td))
        y = np.loadtxt(label, dtype=int)[:24]
        rng = np.random.default_rng(43)
        graphs = np.array(
            [
                dict(
                    x=rng.integers(14, size=(4, 1)),
                    edge_index=np.array([[0, 1], [1, 0]]),
                    edge_attr=np.zeros((2, 1), dtype=int),
                    continuous=None,
                )
                for _ in y
            ],
            dtype=object,
        )
        parts = d.split(np.arange(24), np.arange(24) % 7)
        h = parts["H"]
        v = np.r_[parts["Vlow"], parts["Vhigh"]]

        def inner(labels):
            model = fit("S", graphs[h], labels[h], (2, 3), epochs=1, device="cpu")
            return model, predict("S", model, graphs[v])

        a, pa = inner(y)
        y[v] = 1 - y[v]
        b, pb = inner(y)
        assert all(a[0][k].tobytes() == b[0][k].tobytes() for k in a[0])
        assert pa.tobytes() == pb.tobytes()


def test_h14_e1():
    rng = np.random.default_rng(13)
    x = dict(
        C=rng.normal(size=(32, 17)),
        D=rng.normal(size=(32, 8)),
        m=np.arange(32),
        A1=rng.normal(size=(32, 105)),
        A2=rng.normal(size=(32, 105)),
        ids=np.arange(32),
    )
    state = p.freeze(x, np.arange(32) % 2)
    targets = {t: (x, dict(E1=rng.random(32), E37=rng.random(32))) for t in range(3)}
    outputs, _ = p.arms("S", state, targets, dict(winner_E37="H02", winner_E1="H14"))
    for row in outputs.values():
        assert row["S_E1_Tuned"].tobytes() == row["S_E1_Full"].tobytes()
        assert row["S_Tuned"].tobytes() == row["S_Grid_H02"].tobytes()
