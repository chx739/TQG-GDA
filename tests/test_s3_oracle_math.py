"""The supervised oracle uses the same eight-order posterior as frozen CELA."""

from importlib import import_module
import unittest

import numpy as np
import torch
from scipy.special import log_softmax

from cela.model import Trace
from cela.pipeline import ensemble


oracle = import_module("experiments.s3_共享结构偏移与源损失诊断_20261129.scripts.oracle_math")
IDS = torch.zeros(10, dtype=torch.long)


def traces(prior=0.):
    rng = np.random.default_rng(510)
    graphs = []
    for graph, steps in enumerate([3, 6, 0, 4, 2]):
        orders = []
        for _ in range(8):
            groups = rng.integers(3, size=steps)
            tokens = rng.integers(9, size=steps)
            masses = rng.normal(size=(steps, 3, 10))
            masses[:, :, 9] = -np.inf
            scores = rng.normal(size=(steps, 3, 2)) * 1.6
            observed = masses[np.arange(steps), groups, tokens] - rng.uniform(size=steps)
            arrays = (np.array([0., prior + graph * .12]), masses, scores, groups, tokens, observed)
            orders.append(Trace(*(torch.from_numpy(x) for x in arrays)))
        graphs.append(orders)
    return graphs


def pack(graphs):
    frozen = [[oracle.freeze_order(trace) for trace in orders] for orders in graphs]
    lengths = [[len(rho) for _, rho in orders] for orders in frozen]
    zero = [[baseline for baseline, _ in orders] for orders in frozen]
    rho = np.concatenate([rho for orders in frozen for _, rho in orders])
    return oracle.PackedOrders(zero, rho, lengths)


def production_logp(graphs, eta):
    return torch.stack([ensemble(orders, eta, IDS, None)[0] for orders in graphs])


class S3OracleTests(unittest.TestCase):
    def setUp(self):
        self.graphs = traces()
        self.panel = pack(self.graphs)
        self.hat = np.array([.3, -.2, .6, -.9, .2, .1, -.1, .5, 0., -.5])
        self.labels = np.array([1, 0, 1, 1, 0])

    def test_frozen_nll_and_gradient_match_production(self):
        for eta in (self.hat, np.zeros(10), self.hat * 11):
            arg = torch.tensor(eta, requires_grad=True)
            expected = production_logp(self.graphs, arg)
            expected_nll = -expected[np.arange(len(self.labels)), self.labels].mean()
            grad, = torch.autograd.grad(expected_nll, arg)
            nll, actual_grad = self.panel.nll_grad(eta, self.labels)
            np.testing.assert_allclose(self.panel.log_probs(eta), expected.detach().numpy(), atol=1e-12)
            np.testing.assert_allclose(actual_grad, grad.numpy(), atol=1e-12)
            self.assertAlmostEqual(nll, expected_nll.item(), places=12)
        eps = 1e-5
        fd = [(self.panel.nll_grad(self.hat + eps * d, self.labels)[0]
               - self.panel.nll_grad(self.hat - eps * d, self.labels)[0]) / (2. * eps)
              for d in np.eye(10)]
        np.testing.assert_allclose(self.panel.nll_grad(self.hat, self.labels)[1], fd, atol=5e-11)
        np.testing.assert_allclose(self.panel.log_probs(self.hat + 300.), self.panel.log_probs(self.hat),
                                   atol=1e-13)

    def test_absent_dominant_token_and_underflowed_source_mass(self):
        # Dominating global eta falls on an absent token. Other tokens with
        # subnormal source probability become occupied after this large tilt.
        raw = np.full((8, 2, 10), -np.inf)
        raw[:, :, 0] = 0.
        raw[:, 0, 1] = -900.
        raw[:, 1, 1] = -903.
        raw = log_softmax(raw, axis=2)
        panel = oracle.PackedOrders(np.full((1, 8), 900.), raw, np.ones((1, 8), int))
        eta = np.zeros(10)
        eta[[1, 9]] = [901., 1e9]
        nll, grad = panel.nll_grad(eta, [0])
        delta = np.logaddexp(0., 1.) - np.logaddexp(0., -2.)
        self.assertAlmostEqual(nll, 900. + delta)
        expected = 1. / (1. + np.exp(-1.)) - 1. / (1. + np.exp(2.))
        np.testing.assert_allclose(grad, [-expected, expected] + [0.] * 8, atol=1e-12)
        self.assertAlmostEqual(panel.log_probs(eta)[0, 0], -nll)

    def test_multistart_constraints_and_selection(self):
        fits = oracle.fit_oracles(self.panel, self.labels, self.hat, seed=21, max_iter=65)
        radius = np.linalg.norm(self.hat)
        for mode, fit in fits.items():
            self.assertGreaterEqual(len(fit["starts"]), 4)
            self.assertEqual(fit["fit_nll"], min(row["fit_nll"] for row in fit["starts"]))
            for row in fit["starts"]:
                eta = np.array(row["eta"])
                self.assertLess(abs(eta.mean()), 1e-12)
                self.assertLessEqual(row["fit_nll"], row["initial_fit_nll"] + 1e-14)
                self.assertAlmostEqual(np.linalg.norm(eta), row["eta_norm"])
                self.assertTrue(row["stop"])
                if mode == "sphere":
                    self.assertAlmostEqual(np.linalg.norm(eta), radius, places=12)
                    self.assertLess(row["radius_error"], 1e-12)
            selected = production_logp(self.graphs, torch.tensor(fit["eta"], dtype=torch.float64))
            nll = -selected[np.arange(len(self.labels)), self.labels].mean().item()
            self.assertAlmostEqual(fit["fit_nll"], nll, places=12)
            self.assertEqual(fit["fit_accuracy"], np.mean(selected.argmax(axis=1).numpy() == self.labels))
        self.assertLess(fits["unrestricted"]["fit_nll"], fits["sphere"]["fit_nll"] - .01)
        self.assertGreater(fits["unrestricted"]["eta_norm"], 2 * radius)

    def test_zero_radius_and_iteration_limit(self):
        fits = oracle.fit_oracles(self.panel, self.labels, np.zeros(10), seed=4, max_iter=1)
        self.assertEqual(fits["sphere"]["eta"], [0.] * 10)
        self.assertEqual(fits["sphere"]["iterations"], 0)
        self.assertEqual(fits["sphere"]["stationary_grad_norm"], 0.)
        self.assertFalse(fits["unrestricted"]["solver_success"])
        self.assertIn("LIMIT", fits["unrestricted"]["stop"].upper())
        with self.assertRaisesRegex(ValueError, "normalized"):
            oracle.PackedOrders(np.zeros((1, 8)), np.zeros((8, 2, 10)), np.ones((1, 8), int))


if __name__ == "__main__":
    unittest.main()
