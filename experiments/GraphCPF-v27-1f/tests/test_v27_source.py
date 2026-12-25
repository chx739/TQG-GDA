"""Synthetic tests for the shared source encoder, frozen heads and A18."""
import os
import pickle
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import v27_source as src


def path_graph(nodes):
    e = np.arange(len(nodes) - 1)
    edges = np.stack((np.r_[e, e + 1], np.r_[e + 1, e]))
    return np.asarray(nodes, np.int64), edges


def toy():
    graphs = [path_graph(g) for g in ([8], [8, 2], [8, 8], [8, 2, 4], [2], [2, 4, 4])]
    return graphs, np.array([0, 0, 0, 0, 1, 1])


def train(graphs, y, **kwargs):
    return src.train(graphs, y, 3405, 2, .003, .0001, "cpu", **kwargs)


class SourceTests(unittest.TestCase):
    def test_rounded_flat_map_cannot_stand_in_for_factored_head(self):
        from scipy.sparse import csr_matrix
        from v27_scan import W, ranks
        import v27_risk as risk
        u = np.array([[1.], [0.], [-1.]])
        phi = csr_matrix((3, 1))
        head = dict(common=dict(m_phi=np.zeros(1), m_bias=0.),
                    rest=dict(mu_h=np.array([.5]), p_h=np.ones(1), mu_m=-.5,
                              j_h=np.array([-2.**-54]), j_phi=np.zeros(1), j_bias=0.))
        tiny = src.merge_head(head, W[0])
        self.assertEqual(float(u[0] @ tiny["hbar"]) + tiny["bias"], 0.)
        self.assertEqual(src.apply_affine(tiny, u, phi)[0], -2.**-55)
        twin = dict(head, rest=dict(head["rest"], j_h=np.zeros(1)))
        other = src.merge_head(twin, W[0])
        for k in ("h", "hbar", "phi", "bias"):
            np.testing.assert_equal(tiny[k], other[k])
        self.assertEqual(src.apply_affine(other, u, phi)[0], 0.)
        for bad in (dict(tiny, hbar=np.zeros(1)), dict(tiny, bias=-.6),
                    dict(tiny, projection=(np.zeros(1), np.ones(1), -.5))):
            with self.assertRaises(ValueError):
                src.apply_affine(bad, u, phi)
        for width in (7, 15):
            z = ranks([u[:, 0] - 1., -2.**-54 * u[:, 0], np.zeros(3)], width)
            deployed = np.stack([src.apply_affine(src.merge_head(head, w), u, phi)
                                 for w in W[:width]])
            np.testing.assert_array_equal(deployed, z)
            cuts = np.stack([np.zeros(width), z[:, 0], np.nextafter(z[:, 0], np.inf)])
            block = dict(source_key="S121" if width == 15 else "S000", scores=z,
                         threshold=cuts.ravel(), rank_ref=np.tile(np.arange(width), 3))
            self.assertEqual(risk.check_merge(block, deployed), 0.)
            for j, w in enumerate(W[:width]):
                for tau in cuts[:, j]:
                    got = src.apply_affine(src.merge_head(head, w, tau), u, phi)
                    np.testing.assert_array_equal(got, z[j] - tau)
            deployed[0, 0] = 0.
            with self.assertRaises(ArithmeticError):
                risk.check_merge(block, deployed)

    @unittest.skipUnless(os.environ.get("V27_TEST_CUDA") == "1", "opt-in remote GPU")
    def test_deterministic_gpu(self):
        self.assertTrue(torch.cuda.is_available())
        self.assertEqual(os.environ.get("CUBLAS_WORKSPACE_CONFIG"), ":4096:8")
        device = torch.device("cuda", torch.cuda.current_device())
        S, y = toy()
        B = [path_graph([9]), path_graph([2]), path_graph([8, 8, 2])]

        def repeat():
            state, rows = src.train(S, y, 3405, 3, .003, .0001, device)
            head = src.fit_head(src.prepare(S, y, state, device), .2, .001)
            basis = src.target_basis(head, B, device)
            self.assertTrue(basis["inputs"][0].is_cuda)
            pred = src.predict(head, src.encode(head, B, device, frozen=basis), device)
            return state, [r["train_loss"] for r in rows], pred

        state, losses, pred = repeat()
        new, next_losses, next_pred = repeat()
        self.assertEqual(state["model_key"], new["model_key"])
        np.testing.assert_equal(next_losses, losses)
        np.testing.assert_equal(next_pred, pred)

    def test_analytic_forward_including_isolates(self):
        graphs, _ = toy()
        model = src.GIN(3)
        with torch.no_grad():
            a, h = model(src._pack(graphs, {8: 0, 2: 1, 4: 2}, "cpu"))
            for i, (nodes, edges) in enumerate(graphs):
                x = torch.tensor([[int(t == k) for k in (8, 2, 4)]
                                  for t in nodes], dtype=torch.float32)
                A = 1.5 * torch.eye(len(nodes))
                A[edges[0], edges[1]] = 1.
                rows = []
                for layer in model.layers:
                    self.assertEqual(len(layer), 6)
                    for norm in (layer[1], layer[4]):
                        self.assertFalse(norm.elementwise_affine)
                        self.assertEqual(norm.eps, 1e-5)
                    x = layer(A @ x)
                    rows.append(x.sum(0) / np.sqrt(len(nodes)))
                torch.testing.assert_close(h[i], torch.cat(rows))
                torch.testing.assert_close(a[i], model.head(h[i]).squeeze())

    def test_source_isolation_and_permutation(self):
        S, y = toy()
        B = [path_graph([8, 2]), path_graph([7]), path_graph([8, 7, 8])]
        mapping = {8: 100001, 2: -1, 4: 0, 7: 200002}

        def process(domains):
            # Input contract ignores attributes, edge types and unrelated domains.
            graphs, batch = [domains[k]["graphs"] for k in ("train", "batch")]
            state, curves = train(graphs, y)
            self.assertEqual(state["params"], 64 * 3 + 3 * 64 ** 2 + 4 * 64 + 129)
            self.assertEqual(curves[-1]["params"], curves[-1]["active_params"])
            self.assertEqual((curves[-1]["depth"], curves[-1]["width"], curves[-1]["views"]),
                             (2, 64, 1))
            base = src.prepare(graphs, y, state, "cpu")
            head = src.fit_head(base, .2, .001)
            return state, src.predict(head, batch, "cpu")

        domains = {"train": {"graphs": S}, "batch": {"graphs": B},
                   "other": {"graphs": [path_graph([999999])]}}
        state, out = process(domains)
        self.assertEqual(state["vocab"], {8: 0, 2: 1, 4: 2})
        del domains["other"]
        for renamed in (False, True):
            for key in ("train", "batch"):
                rows = domains[key]["graphs"]
                domains[key]["attr"] = [np.arange(len(g[0])) for g in rows]
                if renamed:
                    domains[key]["graphs"] = [path_graph([mapping[t] for t in x]) for x, _ in rows]
            new, other = process(domains)
            if not renamed:
                self.assertEqual(state["vocab"], new["vocab"])
            for name in state["weights"]:
                np.testing.assert_array_equal(state["weights"][name], new["weights"][name])
            for key in out:
                np.testing.assert_equal(other[key], out[key])
        self.assertEqual(out["o"][1], 1.)
        self.assertEqual(out["h"].shape, (3, 128))

    def test_one_hot_width_is_only_capacity_change(self):
        for n in (1, 2, 64, 65):
            model = src.GIN(n)
            self.assertEqual(sum(p.numel() for p in model.parameters()) - n * 64,
                             3 * 64 ** 2 + 4 * 64 + 129)
            self.assertEqual(tuple(model.head.weight.shape), (1, 128))
        with self.assertRaises(ValueError):
            train([path_graph([1])], [0])
        with self.assertRaises(ValueError):
            train([path_graph([]), path_graph([1])], [0, 1])
        with self.assertRaises(ValueError):
            train([(np.array([1]), np.array([[0], [1]])), path_graph([1])], [0, 1])

    def test_half_snapshots_blind_then_diagnose(self):
        graphs, y = toy()
        B = [path_graph([2]), path_graph([4, 8]), path_graph([5])]
        state, curves = train(graphs, y, validation=True)
        base = src.prepare(graphs, y, state, "cpu")
        head = src.fit_head(base, .2, .001)
        frozen = src.predict(head, B, "cpu")
        for labels in ([0, 0, 0], [1, 0, 1]):
            rows = src.validation_curves(curves, B, labels, "cpu")
            self.assertEqual([r["epoch"] for r in rows], [1, 2])
            self.assertEqual(rows[-1]["min_val_cls"], int(sum(labels) > 0))
            self.assertEqual(rows[-1]["val_auroc"] is None, sum(labels) == 0)
            self.assertEqual(rows[-1]["val_bal_acc"] is None, sum(labels) == 0)
            self.assertIsNotNone(rows[-1]["eff_rank"])
            np.testing.assert_allclose(rows[-1]["val_abs_logit"], np.mean(abs(frozen["a"])))
            np.testing.assert_equal(src.predict(head, B, "cpu"), frozen)
        with self.assertRaises(ValueError):
            train(graphs, y, validation=(B, [0, 0, 0]))

    def test_wl_unknown_propagation_and_per_round_norm(self):
        graphs = [path_graph([1, 1, 1, 1]), path_graph([1])]
        tables, counts, sizes, o = src._wl(graphs)
        phi = src._phi(counts)
        np.testing.assert_allclose(phi.multiply(phi).sum(axis=1).A1, 1.)
        np.testing.assert_array_equal(o, 0.)
        snapshot = pickle.dumps(tables)
        _, counts, sizes, o = src._wl([path_graph([2, 1, 1, 1]), path_graph([2])], tables)
        self.assertEqual(snapshot, pickle.dumps(tables))
        self.assertEqual([int(c.sum()) for c in counts], [3, 2, 1, 0])
        np.testing.assert_allclose(o, [.75, 1.])
        np.testing.assert_allclose(src._phi(counts).toarray()[0, 0], .5)
        self.assertFalse(src._phi(counts).toarray()[1].any())

    def test_zero_evidence_constant_logits_and_all_oov(self):
        S, y = [path_graph([9])] * 4, np.array([0, 0, 0, 1])
        state, _ = train(S, y)
        head = src.fit_head(src.prepare(S, y, state, "cpu"), .2, .001)
        out = src.predict(head, [path_graph([10])], "cpu")
        self.assertEqual(out["r_S"], -.5)
        np.testing.assert_array_equal(out["o"], [1.])
        np.testing.assert_allclose(out["g"], out["a"] / 1e-8)
        for cap in (48, 96, 192):
            self.assertEqual(out["events"][cap], 0)
            self.assertEqual(out["bf2"][cap], 0.)
            self.assertEqual(out["r_raw"][cap], 0.)

    def test_event_boundaries_and_median_denominator(self):
        # Exact 6% presence excluded, 94% has only a frequency event.
        from scipy.sparse import csr_matrix
        c = np.zeros((100, 5))
        c[:6, 0], c[:94, 1], c[:65, 2], c[:50, 3], c[:50, 4] = 1, 1, 2, 1, 1
        c[:20, 1] = 3
        c[:30, 2] = 4
        y = np.arange(100) // 50
        spec = src._events([csr_matrix(c)], np.full(100, 10), y)
        # Presence duplicate is filtered. Sort by descending a*(N-a).
        self.assertEqual(spec["cols"].tolist(), [3, 2, 2, 1])
        np.testing.assert_allclose(spec["thresholds"], [0., 0., .2, .1])
        raw, bf2, n = src._project_events(spec, [csr_matrix(c[:1])], np.array([10]))
        self.assertEqual(n, {48: 4, 96: 4, 192: 4})
        b = np.array([-1., -.7, -.6, -.4])
        self.assertAlmostEqual(bf2[48], b @ b)
        self.assertAlmostEqual(raw[48], 2 * np.array([.5, .35, .7, .8]) @ b / (b @ b))

    def test_cholesky_heads_cache_merge_and_binding(self):
        S, y = toy()
        B = [path_graph([8, 4]), path_graph([2, 8]), path_graph([7])]
        state, _ = train(S, y)
        patterns = src.fit_patterns(S, y)
        with self.assertRaises(ValueError):
            src.prepare(S, 1 - y, state, "cpu", patterns)
        base = src.prepare(S, y, state, "cpu", patterns)
        heads = [src.fit_head(base, k, p) for k in (.05, .2, .8)
                 for p in (.0001, .001, .01)]
        self.assertEqual(src.fit_counts(base), dict(m=3, j=3, p=9))
        other = src.prepare(S, y, state, "cpu", patterns)
        src.fit_head(other, .2, .001)
        self.assertEqual(src.fit_counts(other), dict(m=3, j=1, p=1))
        head = heads[4]
        common, rest = src.split_head(head)
        with self.assertRaises(ValueError):
            src.join_head(common, src.split_head(heads[0])[1])
        restored = src.join_head(*pickle.loads(pickle.dumps((common, rest))))
        train_batch = src.encode(head, S, "cpu")
        frozen = src.target_basis(heads[0], B)
        batch = src.encode(head, B, "cpu", frozen=frozen)
        with self.assertRaises(ValueError):
            src.encode(head, B[::-1], "cpu", frozen=frozen)
        other_state, _ = src.train(S, y, 3406, 2, .003, .0001, "cpu")
        other_head = src.fit_head(src.prepare(S, y, other_state, "cpu", patterns), .8, .01)
        shared = src.encode(other_head, B, "cpu", frozen=frozen)
        np.testing.assert_equal(src.predict(other_head, shared, "cpu"),
                                src.predict(other_head, B, "cpu"))
        with self.assertRaises(ValueError):
            src.predict(other_head, batch, "cpu")
        out = src.predict(restored, batch, "cpu")
        np.testing.assert_equal(out, src.predict(head, B, "cpu"))
        phi, phi_b = train_batch["phi"].toarray(), batch["phi"].toarray()
        H, HB = train_batch["h"], batch["h"]
        h = H / np.linalg.norm(H, axis=1, keepdims=True)
        hb = HB / np.linalg.norm(HB, axis=1, keepdims=True)
        R = np.diag(.2 * np.bincount(y)[y] / len(y))
        K, KB = 1 + phi @ phi.T, 1 + phi_b @ phi.T
        t = 2 * y - 1
        alpha = np.linalg.solve(K + R, t)
        np.testing.assert_allclose(out["m"], KB @ alpha, atol=1e-11)
        joint = np.linalg.solve(K + h @ h.T + R, t)
        np.testing.assert_allclose(out["j"], (KB + hb @ h.T) @ joint, atol=1e-11)
        m, X = K @ alpha, h - h.mean(0)
        p = np.linalg.solve(X.T @ X + .001 * np.sum(X ** 2) * np.eye(128),
                            X.T @ (m - m.mean()))
        np.testing.assert_allclose(out["p"], (hb - h.mean(0)) @ p + m.mean(), atol=1e-11)
        for i in range(5):
            for j in range(5 - i):
                w = np.array([i, j, 4 - i - j]) / 4
                margin = np.stack([out[k] for k in ("p", "j", "m")], axis=1) @ w - .123
                self.assertLess(src.verify_merge(head, batch, w, .123, margin), 1e-11)
                with self.assertRaises(ValueError):
                    src.verify_merge(head, batch, w, .123, -margin)

    def test_no_radial_information_in_projection_fit_and_deployment(self):
        from unittest.mock import patch
        S, y = toy()
        state, _ = train(S, y)
        baseline = src.prepare(S, y, state, "cpu")
        head = src.fit_head(baseline, .2, .001)
        B = [path_graph([8]), path_graph([2, 4]), path_graph([7, 2, 2])]
        original = src.predict(head, B, "cpu")
        evaluate = src._evaluate

        def rescale(fitted, batch):
            a, h = evaluate(fitted, batch)
            scale = np.geomspace(.1, 10., num=len(h))[:, None]
            return a, h * scale

        with patch.object(src, "_evaluate", side_effect=rescale):
            scaled = src.prepare(S, y, state, "cpu")
            np.testing.assert_allclose(scaled["H"], baseline["H"], atol=1e-13)
            rebuilt = src.fit_head(scaled, .2, .001)
            batch = src.encode(rebuilt, B, "cpu")
            result = src.predict(rebuilt, batch, "cpu")
            self.assertFalse(np.allclose(original["h"], result["h"]))
            for key in ("p", "j", "m", "g"):
                np.testing.assert_allclose(result[key], original[key], atol=1e-11, rtol=0)
            merged = src.merge_head(rebuilt, [1., 0., 0.])
            np.testing.assert_array_equal(merged["h"], np.zeros(128))
            np.testing.assert_allclose(src.merged_scores(rebuilt, batch, [1., 0., 0.]),
                                       original["p"], atol=1e-11, rtol=0)
        tiny = np.array([[0., 0.], [1e-11, 0.], [3., 4.]])
        np.testing.assert_allclose(src._unit(tiny), [[0., 0.], [.01, 0.], [.6, .8]])

    def test_structural_stable_partition(self):
        S, _ = toy()
        pairs = src.structural_splits(S)
        self.assertEqual(len(pairs), 5)
        np.testing.assert_array_equal(pairs[0][0], [0, 1, 4])
        for left, right in pairs:
            self.assertTrue(np.all(np.diff(left) > 0) and np.all(np.diff(right) > 0))
            np.testing.assert_array_equal(np.sort(np.r_[left, right]), np.arange(6))
        for left, right in src.structural_splits([path_graph([3])] * 7):
            np.testing.assert_array_equal(left, np.arange(3))
            np.testing.assert_array_equal(right, np.arange(3, 7))
