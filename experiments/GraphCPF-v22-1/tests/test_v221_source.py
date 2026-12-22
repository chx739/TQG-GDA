"""Synthetic only. CUDA is opt-in after the operator's idle-device check."""
import copy
import io
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v221_source as s

DEFAULT = json.loads((ROOT / "configs/plan.json").read_text())["defaults"]


def sample(n=11):
    graphs = [dict(gid=i+31, node_ids=[81, 13, 45], nodes=[22, 900, i%2],
                   attr=[float(i), None, 2.], edges=[(2, 0), (1, 2)] if i else [])
              for i in range(n)]
    return graphs, (np.arange(n) % 3 == 0).astype(int)


def fit(graphs, y, epochs=(2,), device="cpu"):
    return s.fit_source(graphs, y, 3405, dict(DEFAULT, batch_size=5), epochs, device)


class SourceTests(unittest.TestCase):
    def same_state(self, left, right):
        self.assertEqual(left["state"].keys(), right["state"].keys())
        for key in left["state"]:
            self.assertTrue(torch.equal(left["state"][key], right["state"][key]), key)

    def test_actual_batch_counts(self):
        graphs, y = sample()
        checkpoints, diag = fit(graphs, y)
        self.assertEqual(diag["counts"]["training_batches"], 6)
        self.assertEqual(diag["counts"]["optimizer_steps"], 6)
        self.assertEqual(diag["counts"]["train_eval_batches"], 6)
        engine = s.Inference(checkpoints[2], "cpu")
        engine.features(graphs)
        engine.predict(graphs)
        engine.predict(graphs[:1])
        self.assertEqual(engine.forward_counts, dict(feature_batches=3, prediction_batches=4))

    def test_weighting(self):
        y = np.array([0, 0, 0, 1])
        w = s._weights(y, "balanced")
        np.testing.assert_allclose(w, [2/3, 2/3, 2/3, 2])
        np.testing.assert_array_equal(s._weights(y, "natural"), np.ones(4))
        z = torch.tensor([-1000.])
        self.assertEqual(s._loss(z, torch.ones(1), torch.tensor(w[-1:])).item(), 2000.)
        with self.assertRaises(ValueError):
            s._weights(np.ones(3, int), "balanced")

    def test_source_scope_and_checkpoint(self):
        graphs, y = sample()
        domains = [graphs, sample(4)[0], sample(3)[0]]
        def train():
            return fit(domains[0], y, (1, 2, 3))
        ck, diag = train()
        json.dumps(diag, allow_nan=False)
        self.assertEqual(ck[2]["encoder"]["vocab"], {900: 0, 0: 1, 22: 2, 1: 3})
        domains[2][0]["nodes"][0] = 10**12
        second, _ = train()
        domains.pop()
        third, _ = train()
        for other in (second[2], third[2], fit(graphs, y)[0][2]):
            self.same_state(ck[2], other)
            self.assertEqual(ck[2]["encoder"], other["encoder"])
        buf = io.BytesIO()
        torch.save(ck, buf)
        buf.seek(0)
        restored = torch.load(buf, weights_only=True)
        self.same_state(restored[1], ck[1])
        self.assertFalse(torch.equal(ck[1]["state"]["head.weight"], ck[3]["state"]["head.weight"]))
        self.assertEqual(diag["embedding_rows"], 5)
        self.assertEqual(diag["gates"], 0)

    def test_equivariance(self):
        graphs, y = sample()
        moved = copy.deepcopy(graphs)
        rename = {900: -6, 22: 3, 0: 12345, 1: -12}
        for g in moved:
            for key in ("node_ids", "attr", "nodes"):
                g[key].reverse()
            g["nodes"] = [rename[t] for t in g["nodes"]]
            g["edges"] = [(2-b, 2-a) for a, b in reversed(g["edges"])]
            g["edges"] += g["edges"] + [(0, 0)]
            g["edge_attr"] = [999] * len(g["edges"])
        original = fit(graphs, y)[0][2]
        permuted = fit(moved[::-1], y[::-1])[0][2]
        self.same_state(original, permuted)
        a, b = (s.Inference(c, "cpu") for c in (original, permuted))
        np.testing.assert_array_equal(a.predict(graphs)[0], b.predict(moved)[0])
        masks = [[]] + [[(2, 0)]] * (len(y)-1)
        for left, right in zip(a.features(graphs, masks), b.features(moved, masks)):
            for key in ("ref", "u2"):
                np.testing.assert_array_equal(left[key], right[key][::-1])

    def test_fixed_capacity_and_oov(self):
        graphs, y = sample()
        _, before = fit(graphs, y)
        for g in graphs:
            g.update(nodes=[42]*3, attr=None, edges=[])
        ck, after = fit(graphs, y)
        for key in ("layers", "width", "non_embedding_parameters", "branch", "gates"):
            self.assertEqual(before[key], after[key])
        self.assertEqual(before["parameters"] - after["parameters"], 3*128)
        enc = ck[2]["encoder"]
        self.assertEqual((enc["mean"], enc["scale"]), (0., 1.))
        graphs[0].update(nodes=[17, 42, 42], attr=[4., None, 2.])
        engine = s.Inference(ck[2], "cpu")
        np.testing.assert_array_equal(engine.features(graphs)[0]["ref"], [[0, 4], [1, 0], [1, 2]])
        self.assertEqual(enc["vocab"], {42: 0})

    def test_forward_rotation_and_readout(self):
        graphs, y = sample()
        engine = s.Inference(fit(graphs, y)[0][2], "cpu")
        model = engine.model
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        p = np.eye(128)[:, :2]
        mu = np.linspace(-1, 1, 128)
        q = np.array([[0., -1.], [1., 0.]])
        z, h = engine.predict(graphs)
        self.assertEqual(h.shape, (len(y), 384))
        self.assertEqual(z.tobytes(), engine.predict(graphs, p, mu, np.eye(2))[0].tobytes())
        rotated, emb = engine.predict(graphs, p, mu, q)
        self.assertFalse(np.array_equal(emb[:, 256:], h[:, 256:]))
        u = engine.features(graphs)[1]["u2"].astype(float)
        v = torch.tensor((u.T + p @ (q-np.eye(2)) @ p.T @ (u-mu).T).T,
                         dtype=torch.float32).relu()
        adj = torch.tensor([[0., 0., 1.], [0., 0., 1.], [1., 1., 0.]])
        layer = model.layers[2]
        h3 = layer.mlp((1+layer.eps)*v + adj @ v).relu()
        expected = torch.cat([v, h3], 1).sum(0) / np.sqrt(3)
        np.testing.assert_allclose(emb[1, 128:], expected.numpy(), atol=3e-6)
        np.testing.assert_allclose(rotated, model.head(torch.tensor(emb)).flatten(), atol=2e-6)

    def test_cv(self):
        graphs, y = sample()
        for i, g in enumerate(graphs):
            g["nodes"][0] = 1000+i
        selected, info = s.source_cv(graphs[::-1], y[::-1], 3405, DEFAULT, "cpu")
        json.dumps(info, allow_nan=False)
        self.assertEqual(len(info["folds"]), 4)
        self.assertEqual(len({f["val_ids_sha256"] for f in info["folds"]}), 4)
        for f in info["folds"]:
            self.assertEqual(f["embedding_rows"], f["n_total"]+4)
        for j, row in enumerate(info["curves"]):
            expected = sum(sum(f["val_counts"])*f["curves"][j]["val_nll"]
                           for f in info["folds"]) / len(y)
            self.assertAlmostEqual(expected, row["oof_nll"], places=12)
        losses = {int(k): v for k, v in info["candidate_nll"].items()}
        self.assertEqual(selected, s._select(losses))
        self.assertEqual(s._select({e: 1 + (e == 5)*5e-11 for e in s.CANDIDATES}), 5)
        self.assertIsNone(s.source_cv(graphs[:6], y[:6], 3405, DEFAULT, "cpu")[0])

    @unittest.skipUnless(os.environ.get("V221_CUDA_SMOKE") == "1", "explicit GPU assignment required")
    def test_cuda(self):
        graphs, y = sample()
        a, _ = fit(graphs, y, (1, 2), "cuda:0")
        b, _ = fit(graphs, y, (2,), "cuda:0")
        self.same_state(a[2], b[2])
        engine = s.Inference(a[2], "cuda:0")
        self.assertEqual(engine.predict(graphs)[0].tobytes(), engine.predict(graphs)[0].tobytes())
        self.assertEqual(engine.features(graphs, [[]]*len(y))[0]["u2"].shape, (3, 128))


if __name__ == "__main__":
    unittest.main()
