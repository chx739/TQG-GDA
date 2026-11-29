"""Synthetic registered-grid source fit, fold-local WL kernels, and frozen predictions."""
from collections import Counter
from hashlib import sha256
import importlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from cela.data import Graph, TaskData


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/s2_Mutagenicity单源P1与强基线_20261128"
wl = importlib.import_module(f"experiments.{EXPERIMENT.name}.scripts.wl")
PLAN = json.loads((EXPERIMENT / "configs/plan.json").read_text())


def graph(gid, atoms, bonds):
    return Graph(str(gid), torch.ones(len(atoms), 1), torch.tensor(atoms, dtype=torch.long),
                 torch.tensor([(u, v) for u, v, _ in bonds], dtype=torch.long).reshape(-1, 2),
                 torch.tensor([t for _, _, t in bonds], dtype=torch.long))


def fixture():
    train, val = [], []
    for i in range(24):
        n = 3 + i % 3
        atoms = [99 if i == 3 and j == 0 else 13 for j in range(n)]
        bonds = [(j, j + 1, i % 2) for j in range(n - 1)]
        (train if i < 20 else val).append(graph(101 - i, atoms, bonds))
    return TaskData(dict(train=train, val=val),
                    dict(train=torch.arange(20) % 2, val=torch.arange(4) % 2),
                    dict(fit_ids=[int(g.id) for g in train], node_values=[13, 99], edge_values=[3, 17],
                         typed_edges=True, has_node_types=True, class_values=[-3, 12]))


def reference_counts(g, vocab, height):
    # Exact recursive signatures, independent of the implementation's color indices.
    colors = [a if a in vocab else None for a in g.node_type.tolist()]
    neighbors = [[] for _ in colors]
    for (u, v), t in zip(g.edges.tolist(), g.edge_type.tolist()):
        neighbors[u].append((t, v))
        neighbors[v].append((t, u))
    counts = Counter()
    for h in range(height + 1):
        counts.update((h, col) for col in colors)
        colors = [(col, tuple(sorted(((t, colors[v]) for t, v in adjacent), key=repr)))
                  for col, adjacent in zip(colors, neighbors)]
    return counts


def reference_gram(x, y, norm):
    gram = np.array([[sum(a * v.get(k, 0) for k, a in u.items()) for v in y] for u in x], dtype=float)
    if norm == "l2":
        sqrt_norm = lambda row: np.sqrt(sum(w ** 2 for w in row.values()))
        gram /= np.outer([sqrt_norm(u) for u in x], [sqrt_norm(v) for v in y])
    return gram


class P1WLTests(unittest.TestCase):
    def test_full_norm_before_projection_and_distinct_novel_colors(self):
        for norm, expected in (("l2", 0.6), ("raw", 3.)):
            ix, val = wl.project_counts([{0: 3, -1: 4}], [1], norm)
            np.testing.assert_array_equal(ix, [0])
            np.testing.assert_allclose(val, [expected], atol=1e-15)
        source = graph(0, [1, 1], [(0, 1, 0)])
        raw = lambda g: wl._raw_graph(g, [3, 17])
        f, _ = wl.WLFeatures.fit([raw(source)], 2)
        query = graph(1, [1, 1, 1, 1], [(0, 1, 1), (1, 2, 1), (2, 3, 1)])
        counts = f.count(raw(query))
        self.assertEqual(sorted(counts[1].values()), [2, 2])
        self.assertTrue(all(k < 0 for k in counts[1]))
        self.assertEqual(sum(v*v for row in counts for v in row.values()), 16 + 8 + 8)
        # A new bond alone must create a new refinement. Both unseen raw atoms
        # map to the shared atom UNK before subsequent WL refinements.
        fresh_bond = graph(2, [1, 1], [(0, 1, 1)])
        self.assertEqual(f.count(raw(fresh_bond))[1], {-1: 2})
        fresh_atoms = graph(3, [4, 5], [(0, 1, 0)])
        self.assertEqual(f.count(raw(fresh_atoms))[0], {-1: 2})
        self.assertEqual(raw(fresh_bond)["bonds"], [[0, 1, 17]])

    def test_all_candidates_and_independent_oof_decision_function(self):
        task = fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "frozen"
            wl.train_wl(task, PLAN["wl_svm"], root, 3405)
            # The isolated interpreter is needed exclusively for the sklearn solver.
            obj = wl.load_wl(root)
            audit = json.loads((root / "wl_audit.json").read_text())
            self.assertEqual(sha256((root / "wl_model.json").read_bytes()).hexdigest(),
                             audit["checkpoint_sha256"])
            self.assertEqual(audit["positive_margin_class"], 12)
            self.assertEqual(len(audit["candidates"]), 24)
            keys = {(r["height"], r["C"], r["normalization"]) for r in audit["candidates"]}
            self.assertEqual(len(keys), 24)
            rec = min(audit["candidates"],
                      key=lambda r: (r["validation_nll"], r["height"], r["C"], r["normalization"] != "l2"))
            self.assertEqual(audit["selected"], {k: rec[k] for k in ("height", "C", "normalization")})
            train = {g.id: g for g in task.graphs["train"]}
            labels = dict(zip(train, task.labels["train"].tolist(), strict=True))
            heldout = [gid for fold in audit["folds"] for gid in fold["heldout_ids"]]
            self.assertCountEqual(heldout, train.keys())
            folds = [(r["train_ids"], [train[i] for i in r["heldout_ids"]]) for r in audit["folds"]]
            folds.append((list(train), task.graphs["val"]))
            blocks = {}
            for j, (ids, evaluation) in enumerate(folds):
                vocab = {a for i in ids for a in train[i].node_type.tolist()}
                if j < 5:
                    self.assertEqual(set(ids) | {g.id for g in evaluation}, set(train))
                    self.assertTrue(set(ids).isdisjoint(g.id for g in evaluation))
                    self.assertEqual(sorted(vocab), audit["folds"][j]["atom_values"])
                    self.assertEqual(sorted(labels[g.id] for g in evaluation), [0, 0, 1, 1])
                tc = [reference_counts(train[i], vocab, rec["height"]) for i in ids]
                ec = [reference_counts(g, vocab, rec["height"]) for g in evaluation]
                blocks[f"fit{j}"] = reference_gram(tc, tc, rec["normalization"])
                blocks[f"eval{j}"] = reference_gram(ec, tc, rec["normalization"])
                blocks[f"y{j}"] = np.array([labels[i] for i in ids])
            self.assertEqual(sum(99 not in r["atom_values"] for r in audit["folds"]), 1)
            input_file, output = Path(tmp) / "grams.npz", Path(tmp) / "margins.npz"
            np.savez(input_file, **blocks)
            subprocess.run([wl.WL_PYTHON, "-I", "-c", """
import numpy as np, sys
from sklearn.svm import SVC
data = np.load(sys.argv[1])
out = {}
for j in range(6):
    model = SVC(C=float(sys.argv[3]), kernel="precomputed").fit(data[f"fit{j}"], data[f"y{j}"])
    out[str(j)] = model.decision_function(data[f"eval{j}"])
np.savez(sys.argv[2], **out)
""", str(input_file), str(output), str(rec["C"])], check=True)
            oracle = np.load(output)
            oof = dict(zip(audit["train_ids"], rec["oof_margins"], strict=True))
            for j, (_, evaluation) in enumerate(folds[:-1]):
                np.testing.assert_allclose([oof[g.id] for g in evaluation], oracle[str(j)], atol=1e-8)
            sigmoid = rec["platt"]
            q = np.array(rec["oof_margins"])
            p = 1 / (1 + np.exp(-sigmoid["slope"] * q - sigmoid["intercept"]))
            # Platt target smoothing for this balanced 10+10 source fixture.
            residual = p - (1 + 10 * task.labels["train"].numpy()) / 12
            np.testing.assert_allclose([residual.mean(), np.mean(residual * q)], 0., atol=1e-6)
            logp = wl.predict_wl(obj, task.graphs["val"])
            margin = sigmoid["slope"] * oracle["5"] + sigmoid["intercept"]
            np.testing.assert_allclose(logp[:, 1] - logp[:, 0], margin, atol=1e-8)
            np.testing.assert_allclose(np.logaddexp(logp[:, 1], logp[:, 0]), 0., atol=1e-14)
            self.assertEqual(logp.dtype, np.float64)
            self.assertAlmostEqual(float(-logp[np.arange(4), task.labels["val"].numpy()].mean()),
                                   audit["validation_nll"], places=10)
            np.testing.assert_array_equal(logp.argmax(1), task.labels["val"])
            novel = graph(800, [17, 42, 13], [(0, 1, 0), (0, 2, 1)])
            mixed = wl.predict_wl(obj, [novel, *reversed(task.graphs["val"]), novel])
            np.testing.assert_array_equal(mixed[1:-1], logp[::-1])
            np.testing.assert_array_equal(mixed[0], mixed[-1])
            self.assertTrue(np.isfinite(mixed).all())

    def test_validation_labels_cannot_influence_oof_or_platt(self):
        task = fixture()
        with TemporaryDirectory() as tmp:
            audits = []
            for name in ("first", "flipped"):
                root = Path(tmp) / name
                wl.train_wl(task, PLAN, root, 3406)
                audits.append(json.loads((root / "wl_audit.json").read_text()))
                task.labels["val"] = 1 - task.labels["val"]
            self.assertEqual(audits[0]["folds"], audits[1]["folds"])
            for first, flipped in zip(audits[0]["candidates"], audits[1]["candidates"], strict=True):
                self.assertEqual(first["oof_margins"], flipped["oof_margins"])
                self.assertEqual(first["platt"], flipped["platt"])
                self.assertNotEqual(first["validation_nll"], flipped["validation_nll"])


if __name__ == "__main__":
    unittest.main()
