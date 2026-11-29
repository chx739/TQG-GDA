"""Check the diagnostic on synthetic traces against the production posterior."""

from importlib import import_module
import unittest

import numpy as np
import torch

from cela.model import Trace, order_logits
from cela.pipeline import ensemble


analyze_traces = import_module(
    'experiments.s2_Mutagenicity单源P1与强基线_20261128.diagnostics.response_gradient'
).analyze_traces

COMPONENTS = torch.tensor([0, 1, 1, 2, 0, 2, 3, 1, 0, 2])
ETA = torch.tensor([.6, -.4, .7, -.9, .2, .3, 0., -.3, -.8, .6], dtype=torch.float64)


def fixture(positive_prior=.6):
    random = torch.Generator().manual_seed(467)
    prior = torch.tensor([0., positive_prior], dtype=torch.float64)
    traces = []
    for _ in range(4):
        masses = torch.randn(5, 3, 10, dtype=torch.float64, generator=random)
        groups = torch.tensor([0, 1, 2, 0, 1])
        tokens = torch.tensor([0, 1, 3, 5, 6])
        masses[0, 2, :] = -torch.inf
        masses[3, :, 9] = -torch.inf
        scores = torch.randn(5, 3, 2, dtype=torch.float64, generator=random) * 2
        observed = masses[torch.arange(5), groups, tokens]
        traces.append(Trace(prior, masses, scores, groups, tokens, observed))
    return traces


def graph_odds(traces, eta):
    logp, _, _ = ensemble(traces, eta, COMPONENTS, None)
    return logp[1] - logp[0]


def order_odds(trace, eta):
    logits = order_logits(trace, eta, COMPONENTS)
    return logits[1] - logits[0]


class P1ResponseGradientTests(unittest.TestCase):
    def test_gradients_and_exact_finite_step(self):
        traces = fixture()
        graph, orders = analyze_traces(traces, ETA.tolist(), COMPONENTS.tolist())
        self.assertEqual(len(orders), len(traces))
        origin = torch.zeros_like(ETA, requires_grad=True)
        cases = [(graph, graph_odds(traces, origin), graph_odds(traces, ETA))]
        cases.extend((row, order_odds(trace, origin), order_odds(trace, ETA))
                     for row, trace in zip(orders, traces, strict=True))
        for row, baseline, adapted in cases:
            b, = torch.autograd.grad(baseline, origin)
            norm = b.norm().item()
            linear = (b @ ETA).item()
            bound = norm * ETA.norm().item()
            np.testing.assert_allclose(row['b'], b.numpy(), rtol=1e-10, atol=1e-13)
            self.assertAlmostEqual(row['b_norm'], norm, places=12)
            self.assertAlmostEqual(row['linear'], linear, places=12)
            self.assertAlmostEqual(row['local_max'], bound, places=12)
            self.assertAlmostEqual(row['cosine'], linear / bound, places=12)
            self.assertAlmostEqual(row['zero_log_odds'], baseline.item(), places=12)
            self.assertAlmostEqual(row['adapted_log_odds'], adapted.item(), places=12)
            self.assertAlmostEqual(row['actual'], (adapted - baseline).item(), places=12)
            for component in COMPONENTS.unique():
                self.assertAlmostEqual(b[COMPONENTS == component].sum().item(), 0., places=12)
        # The fixture distinguishes both aggregation order and nonlinear response.
        self.assertGreater(abs(graph['linear'] - np.mean([r['linear'] for r in orders])), .01)
        self.assertGreater(abs(graph['actual'] - graph['linear']), .001)
        eps = 1e-5
        fd = (graph_odds(traces, eps * ETA) - graph_odds(traces, -eps * ETA)) / (2 * eps)
        self.assertAlmostEqual(fd.item(), graph['linear'], places=8)

    def test_saturated_orders_keep_ensemble_derivative(self):
        traces = fixture(positive_prior=1100.)
        origin = torch.zeros_like(ETA, requires_grad=True)
        before = graph_odds(traces, origin)
        self.assertGreater(before.item(), 1000.)
        expected, = torch.autograd.grad(before, origin)
        graph, _ = analyze_traces(traces, ETA, COMPONENTS)
        np.testing.assert_allclose(graph['b'], expected.numpy(), rtol=1e-10, atol=1e-12)
        self.assertAlmostEqual(graph['actual'], (graph_odds(traces, ETA) - before).item(), places=10)

        # Replicating one order cannot change its posterior or derivative, even
        # when torch/scipy logsumexp(-1e20 + log K) rounds back to -1e20.
        extreme = fixture(positive_prior=1e20)[0]
        graph, orders = analyze_traces([extreme] * 4, ETA, COMPONENTS)
        np.testing.assert_allclose(graph['b'], orders[0]['b'], atol=1e-14)

    def test_zero_fit_and_zero_sensitivity(self):
        traces = fixture()
        graph, orders = analyze_traces(traces, torch.zeros_like(ETA), COMPONENTS)
        for row in [graph, *orders]:
            self.assertGreater(row['b_norm'], 0.)
            self.assertIsNone(row['cosine'])
            self.assertEqual((row['local_max'], row['linear'], row['actual']), (0., 0., 0.))

        empty = Trace(traces[0].prior_logits, torch.empty(0, 0, 10), torch.empty(0, 0, 2),
                      torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long),
                      torch.empty(0))
        graph, orders = analyze_traces([empty], ETA, COMPONENTS)
        self.assertEqual(graph, orders[0])
        self.assertEqual(graph['b'], [0.] * 10)
        self.assertEqual(graph['local_max'], 0.)
        self.assertIsNone(graph['cosine'])
        self.assertAlmostEqual(graph['actual'], 0.)


if __name__ == '__main__':
    unittest.main()
