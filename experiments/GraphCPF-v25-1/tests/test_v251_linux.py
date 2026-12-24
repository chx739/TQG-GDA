"""Remote Linux only. Run the actual role dispatcher on temporary synthetic TU files."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


N = 12
SEED = 3405


def _ids(domain):
    # IDs interleave all domains in the raw TU file. Each index is deliberately unsorted.
    return [4 * ((5 * i + 3) % N) + domain for i in range(N)]


def _generate(card, root):
    """Fixture writer exits before the dispatcher forks any restricted job."""
    import numpy as np
    from v251_design import put, sha

    pins = {}
    for domain in range(4):
        path = root / f"order_{domain}.npy"
        np.save(path, np.asarray(_ids(domain), dtype=np.int64), allow_pickle=False)
        pins[str(path)] = sha(path)

    graph, edges, nodes, attrs, labels = [], [], [], [], []
    for gid in range(4 * N):
        first = 1 + len(nodes)
        count = 3 + gid % 5
        labels.append(1 if (gid // 4) % 2 else -1)
        for i in range(count):
            graph.append(gid + 1)
            nodes.append((gid + i * i) % 7)
            attrs.append("" if (gid + i) % 3 == 0 else (i - gid % 5) / 3)
            if i:
                edges.append(f"{first+i-1}, {first+i}")
                edges.append(f"{first+i}, {first+i-1}")
    raw = {}
    for field, rows in (("graph_indicator", graph), ("A", edges), ("node_labels", nodes),
                        ("node_attributes", attrs), ("graph_labels", labels)):
        path = root / f"Toy_{field}.txt"
        path.write_bytes("".join(f"{row}\n" for row in rows).encode())
        if field != "graph_labels":
            raw[path.name] = sha(path)
    spec = dict(tu_dataset="Toy", raw_root=str(root), raw_sha256=raw,
                node_type_field="Toy_node_labels.txt", continuous_node_fields=["Toy_node_attributes.txt"],
                graphs=4 * N, graphs_by_domain={str(d): N for d in range(4)})
    put(root / "registration.json", dict(dataset="synthetic", pins=pins, inputs=spec,
                                         outputs_per_unit=169))


def _wrong_pin(card, job):
    from v251_design import need
    # Changes affect only this child, in memory, leaving the positive fixture intact.
    key = job.raw[0].name
    job.input["raw_sha256"][key] = "0" * 64
    try:
        job.prepare_graphs(card, True)
    except ValueError as exc:
        need(str(exc) == f"raw pin {key}", "unexpected rejection")
        return
    raise AssertionError("changed raw pin accepted")


def _check_source(card, job, s):
    from v251_design import need, read
    from v251_roles import guard
    graph, shard = job.graphs / str(s), job.shards / str(s) / "y"
    guard(job.tu, [graph, shard], [], [job.label, job.graphs / "1", job.shards / "1" / "y"])
    ids = _ids(s)
    data = read(shard)
    need(ids != sorted(ids) and [g["gid"] for g in read(graph)] == ids == data["gids"],
         "unsorted source order lost")
    need(data["y"] == [(i // 4) % 2 for i in ids], "shard did not follow graph order")


def _check_block(card, job, s, seed, t):
    from v251_design import need, sha
    from v251_roles import guard
    file = job.folder(s, seed, t) / "block.gz"
    pin = job.record(s, seed, t)["sha256"]
    guard(job.tu, [file], [], [job.label, *(job.shards / str(d) / "y" for d in range(4))])
    from v251_block import load_block, validate
    need(sha(file) == pin, "synthetic block receipt")
    block = load_block(file)
    validate(block, job.cfg, job.grid, job.identity(s, seed, t), _ids(t))
    need(len(block["pred"]) == 165 and "G000" in block["pred"] and
         "G067" not in block["pred"], "full grid roster")


def _flip_hidden(card, raw, t):
    labels = [int(x) for x in raw.read_text().splitlines()]
    for i in _ids(t):
        labels[i] *= -1
    raw.write_text("".join(f"{x}\n" for x in labels))


def _compare_hidden(card, a, b):
    from v251_design import need
    from v251_roles import guard
    files = [j.folder(0, SEED, 1) / "block.gz" for j in (a, b)]
    guard(a.tu, files, [], [a.label, a.shards / "1/y", b.shards / "1/y"])
    from v251_block import load_block
    from v251_design import digest, encode
    def signature(file):
        block = load_block(file)
        return digest(encode({k: block[k] for k in ("identity", "ids", "pred", "curves")}))
    need(signature(files[0]) == signature(files[1]), "hidden target labels changed blind values")


def _reject_bad_block(card, job):
    from v251_evidence import preseal
    try:
        preseal(card, job, True)
    except ValueError as exc:
        if str(exc) == "changed predictions":
            return
        raise
    raise AssertionError("tampered block accepted")


def _accelerated(root, reg, tu):
    """Real CUDA, all keys, three targets and a full negative-control round trip."""
    from v251_design import CFG, GRID, need, read
    from v251_roles import Production, dispatch, query_card
    from v251_evidence import preseal
    card = query_card(0)
    cards = [card, query_card(1)]
    job = Production(root / "gpu", reg, dict(run_id="toy", snapshot="synthetic"),
                     tu, CFG, GRID)
    job.initialize()
    for op, tasks in ((job.compute, job.fit_jobs[:1]), (job.compute, job.jobs[:3]),
                      (job.negative, job.jobs[:3])):
        dispatch(op, tasks, [card], 3)
    dispatch(_seal_fixture, [(job, True, None)])
    seal = read(job.base / "pilot.json")
    need(seal["keys"] == 507 and len(seal["receipts"]) == 12, "missing control")
    print("SYNTHETIC PILOT PASS", card, flush=True)
    if os.getenv("V251_FULL_REPLAY") == "1":
        from v251_design import sha
        from v251_evidence import rescore
        pilot = sha(job.base / "pilot.json")
        dispatch(job.compute, job.fit_jobs[1:], cards, 6)
        dispatch(job.compute, job.jobs[3:], cards, 6)
        dispatch(job.negative, job.jobs[3:], cards, 6)
        dispatch(_seal_fixture, [(job, False, pilot)])
        frozen = dict(original_seals={job.d: sha(job.base / "unit.json")})
        rescore(job, frozen, job.base / "score", False)
        files = rescore(job, frozen, job.base / "verify", True)
        need({"directions.csv", "grid_summary.csv", "adapt_curves.csv"} <= files.keys(), "reports")
        print("SYNTHETIC INDEPENDENT VERIFY", len(files), "tables rescored=True", flush=True)


def _seal_fixture(card, job, pilot, pin):
    from v251_evidence import seal_local
    seal_local(job, pilot, pin)


def _exercise(root):
    os.umask(0o077)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from v251_design import CFG, GRID, digest, encode, need, parent, read
    from v251_roles import Production, dispatch
    _, tu = parent()

    def cold():
        need(not {"numpy", "torch"}.intersection(sys.modules), "numerical library in dispatcher")

    cold()
    dispatch(_generate, [(root,)])
    reg = read(root / "registration.json")
    if os.getenv("V251_GPU_ROLES") == "1":
        _accelerated(root, reg, tu)
        return
    cfg = dict(CFG, seeds=[SEED])
    grid = GRID
    binding = dict(run_id="synthetic", snapshot=digest(encode(reg)))
    job = Production(root / "work", reg, binding, tu, cfg, grid)
    cold()
    dispatch(_wrong_pin, [(job,)])
    job.initialize()
    graphs = read(job.receipts / "graphs.json")
    need(graphs["audit"]["denied"] == [str(job.label)], "graph preparation label denial")
    for d in range(4):
        shard = read(job.receipts / f"shard-{d}.json")
        folder = job.shards / str(d)
        need(shard["order"] == digest(encode(_ids(d))) and
             shard["audit"]["denied"] == [str(job.graphs / str(d))], "shard order or denial")
        need(folder.stat().st_mode & 0o777 == 0o700 and
             (folder / "y").stat().st_mode & 0o777 == 0o600, "shard permissions")

    s, t = 0, 1
    cold()
    dispatch(_check_source, [(job, s)])
    dispatch(job.compute, [(s, SEED)])
    source = job.record(s, SEED)
    cold()
    dispatch(job.compute, [(s, SEED, t)])
    blind = job.record(s, SEED, t)
    need(source["card"] is None and blind["card"] is None and
         source["audit"]["pid"] != blind["audit"]["pid"], "separate CPU jobs")
    for record, target in ((source, None), (blind, t)):
        denied = {str(job.label)}
        denied.update(str(job.shards / str(d) / "y") for d in range(4) if d != s)
        denied.update(str(job.graphs / str(d)) for d in range(4) if d not in (s, target))
        need(set(record["audit"]["denied"]) == denied and record["audit"]["abi"] >= 1,
             "Landlock denial audit")
    cold()
    dispatch(_check_block, [(job, s, SEED, t)])
    from v251_evidence import preseal
    dispatch(job.compute, job.jobs[1:3], width=2)
    dispatch(job.negative, job.jobs[:3], width=3)
    dispatch(preseal, [(job, True)])
    dispatch(_flip_hidden, [(job.label, t)])
    flipped = Production(root / "flipped", reg, binding, tu, cfg, grid)
    flipped.initialize()
    need(job.input_sha != flipped.input_sha and
         job.identity(s, SEED, t) == flipped.identity(s, SEED, t), "target hash crossed roles")
    dispatch(flipped.compute, [(s, SEED), (s, SEED, t)])
    dispatch(_compare_hidden, [(job, flipped)])
    # Recreate inputs and restore two successfully completed jobs to a new
    # attempt directory, never crossing the category boundary.
    from v251_design import sha
    recovered = Production(root / "recovered", reg, binding, tu, cfg, grid)
    recovered.initialize()
    for task in ((s, SEED), (s, SEED, t)):
        dispatch(recovered.restore, [(flipped, task, sha(flipped.receipt(*task)))])
    dispatch(_check_block, [(recovered, s, SEED, t)])
    with (flipped.folder(s, SEED, t) / "block.gz").open("ab") as file:
        file.write(b"corruption")
    dispatch(_reject_bad_block, [(flipped,)])
    cold()


@unittest.skipUnless(sys.platform == "linux", "Landlock requires remote Linux")
class LinuxProduction(unittest.TestCase):
    def test_restricted_roles(self):
        # Discovery may have already imported Torch. A fresh interpreter is mandatory.
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   NUMEXPR_NUM_THREADS="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="", NVIDIA_TF32_OVERRIDE="0")
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                        "--synthetic-dispatch"], check=True, env=env)


if __name__ == "__main__":
    if sys.argv[1:] == ["--synthetic-dispatch"]:
        with tempfile.TemporaryDirectory(prefix="v251-synthetic-", dir="/root/autodl-tmp") as folder:
            os.environ.update(TMPDIR=folder, HOME=folder)
            _exercise(Path(folder).resolve(strict=True))
    else:
        unittest.main()
