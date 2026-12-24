"""Synthetic, graph-ordered blind solver checks. Run remotely with unittest."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v251_gin as gin
import v251_solver as sol


def _graph(i):
    n = 3 + i % 5
    return dict(nodes=[(j * j + i) % 7 for j in range(n)],
                attr=[None if j == 1 else i - j * 0.4 for j in range(n)],
                edges=[(j, j + 1) for j in range(n - 1)] + [(0, n - 1)])


def _fixture():
    torch.manual_seed(398)
    graphs = [_graph(i) for i in range(13)]
    y = np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1])
    stat = gin.fit_stat(graphs)
    states = {tag: gin.Model(len(stat[0])).state_dict()
              for tag in ("A75", "O25", "A25", "O75")}
    return dict(stat=stat, states=states), graphs, y, [_graph(i) for i in range(15, 24)]


class TestEquations(unittest.TestCase):
    def test_balanced_refit_and_single_head_writeback(self):
        z = np.random.default_rng(9).normal(size=(8, 384))
        y = np.array([0, 1, 1, 1, 1, 1, 0, 1])
        w, mu, scale = sol._source_coordinates(z, y)
        np.testing.assert_allclose(mu, (z[y == 0].mean(0) + z[y == 1].mean(0)) / 2)
        self.assertAlmostEqual(w[y == 1].sum(), 0.5)
        x = sol._augment(z, mu, scale)
        self.assertAlmostEqual(w @ np.sum(x[:, :-1] ** 2, axis=1), 1)
        beta = sol._refit(x, y, w, 0.003, Counter())
        h = 0.25 * x.T @ np.diag(w) @ x + 0.003 * np.eye(385)
        np.testing.assert_allclose(h @ beta, (x[y == 1].mean(0) - x[y == 0].mean(0)) / 4,
                                   atol=1e-12)
        model = gin.Model(3).double()
        sol._write_head(model, beta, mu, scale)
        f = model.head(torch.from_numpy(z)).detach().numpy().ravel()
        np.testing.assert_allclose(f, x @ beta, atol=1e-12)
        with self.assertRaises(ValueError):
            sol._source_coordinates(z, np.ones(len(z)))
        with self.assertRaises(np.linalg.LinAlgError):
            sol._spd(-np.eye(2), np.ones(2), Counter(), "test")
        with self.assertRaises(FloatingPointError):
            sol._finite([np.nan])

    def test_joint_restrictions_line_step_blocks_and_residual_coordinates(self):
        rng = np.random.default_rng(193)
        s = rng.normal(size=(413, 388)) / 10
        t = rng.normal(size=(22, 388)) / 10
        s[:, 384] = t[:, 384] = 1
        y = rng.integers(2, size=len(s))
        ps, pt = expit(rng.normal(size=len(s))), expit(rng.normal(size=len(t)))
        system = sol._system(s, t, y, ps, pt)
        steps = dict(sol._steps(system, y, ps, pt, dict(head=.003, body=.25, eta=.5),
                                True, True, [], Counter()))
        hs = s.T @ np.diag(ps * (1 - ps)) @ s / len(s)
        ht = t.T @ np.diag(pt * (1 - pt)) @ t / len(t)
        g = (y - ps) @ s / len(s)
        reg = np.diag([.003] * 385 + [.25] * 3)
        a = (hs + ht) / 2 + reg
        np.testing.assert_allclose(a @ steps["S01"].v, g, atol=1e-12)
        src = steps["S03"].v
        np.testing.assert_allclose((hs + reg) @ src, g, atol=1e-12)
        np.testing.assert_allclose(steps["S06"].v, src * (g @ src) / (src @ a @ src))
        self.assertEqual(sol._line_step(a, g, np.zeros(388)), 0)
        for half, full in (("S04", "S12"), ("S13", "S03")):
            np.testing.assert_array_equal(2 * steps[half].v, steps[full].v)
        for key in ("S05", "S07", "S08", "S09", "S10", "S12", "S15"):
            arm = steps[key]
            matrix = hs + reg if key in ("S12", "S15") else a
            np.testing.assert_allclose((matrix @ arm.v)[arm.ids], g[arm.ids], atol=1e-12)
            self.assertFalse(np.delete(arm.v, arm.ids).any())
        self.assertAlmostEqual(steps["S15"].v[384], g[384] / (hs[384, 384] + .003))
        block = np.diag(np.diag(ht))
        block[:385, :385] = ht[:385, :385]
        np.testing.assert_allclose(((hs + block) / 2 + reg) @ steps["S14"].v, g, atol=1e-12)
        arm = steps["S11"]
        x, r = s[:, :385], arm.system.s[:, 385:]
        np.testing.assert_allclose(x.T @ r / len(x), 1e-8 * arm.projection, atol=1e-12)
        np.testing.assert_allclose(arm.system.t[:, 385:], t[:, 385:] - t[:, :385] @ arm.projection)
        deployed = np.r_[arm.head_delta(), arm.v[385:]]
        np.testing.assert_allclose(t @ deployed, arm.system.t @ arm.v, atol=1e-12)
        self.assertEqual(sol._temperature(np.zeros(2), np.array([1, 0]), Counter()), 1)


class TestBlindSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads((ROOT / "configs/plan.json").read_text(encoding="utf-8"))
        with (ROOT / "configs/grid.csv").open(encoding="utf-8", newline="") as f:
            cls.grid = list(csv.DictReader(f))
        cls.ck, cls.graphs, cls.y, cls.target = _fixture()
        with patch.object(gin, "evaluate", wraps=gin.evaluate) as forward, \
             patch.object(sol, "cho_factor", wraps=sol.cho_factor) as factor:
            cls.pred, cls.diag, cls.cost, cls.exports = sol.solve(
                cls.ck, cls.graphs, cls.y, cls.target, "cpu", cls.cfg, cls.grid)
            cls.forwards, cls.factors = forward.call_count, factor.call_count

    def test_complete_grid_actual_cost_and_diagnostics(self):
        keys = set(self.cfg["arms"]) | {row["grid_id"] for row in self.grid if not row["alias"]}
        keys.update(f"{tag}_{key}" for tag in self.cfg["prefixes"] for key in self.cfg["early"])
        self.assertEqual(len(keys), 165)
        self.assertEqual(keys, set(self.pred))
        self.assertEqual(keys, set(self.diag))
        self.assertEqual(self.cost["cholesky"], self.factors)
        self.assertEqual(self.cost["domain_forwards"], self.forwards)
        for k, n in dict(cholesky=160, reference_solves=6, gradient_sets=6, jvp_domains=12,
                         update_solves=153, projection_solves=1, grid_solves=133,
                         line_steps=1, half_step_reuses=2, temperature_candidates=65,
                         physical_predictions=165, grid_alias_reuses=2,
                         domain_forwards=332, writeback_forwards=312).items():
            self.assertEqual(self.cost[k], n, k)
        json.dumps((self.cost, self.diag), allow_nan=False)
        for k, row in self.diag.items():
            self.assertEqual(set(row), set(self.diag["S01"]))
            self.assertEqual(self.pred[k].shape, (len(self.target),))
            self.assertAlmostEqual(row["after_source_bce"] - row["before_source_bce"],
                                   row["source_C"] - row["source_B"])
            self.assertEqual(row["views"], 1)
        for row in self.grid:
            stats = self.diag[row["alias"] or row["grid_id"]]
            for name in ("ref", "eta", "head", "body"):
                self.assertEqual(stats[name], float(row[name]))
        with self.assertRaises(ValueError):
            sol._grid(self.cfg, self.grid[:-1])
        np.testing.assert_array_equal(self.pred["S16"],
                                      self.pred["S00"] / self.diag["S16"]["temperature"])

    def test_actual_nonlinear_deployment_and_wrong_domain_interface(self):
        info = self.diag["S01"]
        self.assertGreater(info["g_dot_v"], 0)
        self.assertAlmostEqual(info["g_dot_v"], info["source_cost"] + info["target_cost"]
                               + 2 * info["damping_cost"])
        self.assertGreater(info["linearization_mae"], 0)
        self.assertGreater(info["rel_body_movement"], 0)
        self.assertGreater(info["target_body_grad_norm"], 0)
        self.assertEqual(self.diag["S05"]["rel_body_movement"], 0)
        self.assertEqual(self.diag["S07"]["head_delta_norm"], 0)
        out = sol.infer_export({"stat": self.ck["stat"]}, self.target, "cpu", self.exports)
        self.assertEqual(set(out), {"S01", "O25_S01"})
        for key, state in self.exports.items():
            self.assertEqual(set(state), set(self.ck["states"]["A75"]))
            self.assertTrue(all(t.device.type == "cpu" for t in state.values()))
            np.testing.assert_array_equal(out[key], self.pred[key])

    def test_determinism_and_noncurrent_domain_independence(self):
        domains = [self.graphs, self.target, [_graph(51)]]
        domains[2][0]["nodes"][1] = 10 ** 9
        domains.pop()
        result, diag, ledger, _ = sol.solve(self.ck, domains[0], self.y, domains[1],
                                           "cpu", self.cfg, self.grid)
        self.assertEqual(ledger, self.cost)
        self.assertEqual(diag, self.diag)
        for key in self.pred:
            np.testing.assert_array_equal(result[key], self.pred[key])

    def test_pure_source_controls_independent_of_unlabeled_destination(self):
        # Hold evaluation graphs fixed and append unrelated graphs to change target curvature.
        larger = self.target + [_graph(i) for i in range(5)]
        pred, diag, _, _ = sol.solve(self.ck, self.graphs, self.y, larger,
                                     "cpu", self.cfg, self.grid)
        pure = {"S00", "S02", "S03", "S04", "S12", "S13", "S15", "S16"}
        pure.update(row["grid_id"] for row in self.grid if row["eta"] == "0" and not row["alias"])
        for k in pure:
            self.assertEqual(diag[k]["after_source_bce"], self.diag[k]["after_source_bce"])
            np.testing.assert_allclose(pred[k][:len(self.target)], self.pred[k], atol=1e-5)
        self.assertFalse(np.allclose(pred["S01"][:len(self.target)], self.pred["S01"]))

    def test_degenerate_representation_preserves_original_model(self):
        graphs = [self.graphs[0]] * 4
        pred, diag, ledger, _ = sol.solve(self.ck, graphs, np.array([0, 1, 0, 1]),
                                         self.target, "cpu", self.cfg, self.grid)
        self.assertEqual(ledger["cholesky"], 0)
        self.assertEqual(ledger["degenerate_tags"], 4)
        self.assertEqual(ledger["fallback_predictions"], 161)
        for key in self.pred:
            original = key.split("_")[0] + "_S02" if "_" in key else "S02"
            self.assertEqual(diag[key]["degenerate"], 1)
            np.testing.assert_array_equal(pred[key], self.pred[original])


if __name__ == "__main__":
    unittest.main()
