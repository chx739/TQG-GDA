import importlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from cela.data import Graph, TaskData
from cela.model import Model
from cela.pipeline import Settings, orders


probe = importlib.import_module("experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts.probe")
PLAN = json.loads((Path(probe.__file__).parents[1] / "configs/plan.json").read_text())["probe"]


def graph(gid, x, edges, marks):
    return Graph(gid, x, torch.zeros(len(x), dtype=torch.long),
                 torch.tensor(edges, dtype=torch.long).reshape(-1, 2), torch.tensor(marks, dtype=torch.long))


class ProbeTests(unittest.TestCase):
    def test_exact_observed_edge_nll_and_derivative(self):
        torch.manual_seed(28)
        model = Model(3, 2, 2, [], hidden=5, blocks=3, backbone="prefix_gin").double().eval()
        with torch.no_grad():
            model.w.copy_(torch.linspace(-2, 3, 10))
        g = graph("9", torch.randn(7, 3, dtype=torch.double),
                  [(0, 1), (0, 2), (1, 2), (0, 5), (1, 4), (4, 5), (3, 6), (1, 3)],
                  [0, 1, 0, 1, 1, 0, 1, 0])
        bank = probe._collect(model, g, 1, 31, "probe_train", 1)
        order = next(orders(g, 31, "probe_train", 1))
        tr = model.trace(g, order)
        rows = torch.arange(len(order))
        expected = tr.log_w[rows, tr.true_k].logsumexp(-1) - tr.true_u
        # Opposite bond marks delete the same pair during the first block.
        np.testing.assert_array_equal(bank.sizes[:3], [21, 20, 19])
        theta = np.zeros(bank.features.shape[1])
        loss, grad = bank.losses(theta, gradient=True)
        np.testing.assert_allclose(loss, expected.detach().numpy()[bank.sizes > 1], atol=2e-14)
        self.assertTrue(np.all(expected.detach().numpy()[bank.sizes == 1] == 0))
        # A token can represent multiple edges with distinct frozen scores.
        token_nll = tr.log_w[rows, tr.true_k].logsumexp(-1) - tr.log_w[rows, tr.true_k, tr.true_j]
        self.assertGreater(float((expected-token_nll).detach().abs().max()), 1.)
        direction = np.random.default_rng(12).normal(size=len(theta))
        step = 1e-6
        signed_losses = [bank.losses(sign * direction * step)[0].sum() for sign in (1., -1.)]
        self.assertAlmostEqual((signed_losses[0] - signed_losses[1]) / (2 * step),
                               float(grad @ direction), places=7)

    def test_class_interaction_frozen_train_validation_and_singletons(self):
        # For the same observed group, classes select opposite ends of the same
        # covariate range. Frozen baseline logits are identical for all three edges.
        model = Model(1, 2, 1, [], hidden=1, backbone="prefix_gin")

        class IdentityNodes(nn.Module):
            def forward(self, x, degree, edges, marks):
                return x

        model.encoder = IdentityNodes()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
                p.grad = torch.ones_like(p)
        model.train()
        model.shared.eval()
        original = {k: v.clone() for k, v in model.state_dict().items()}
        x = torch.tensor([[1.], [2.], [3.]])
        edges = [[(0, 1)], [(1, 2)]]
        role_graphs = {role: [graph(role + str(i), x, edges[i % 2], [0]) for i in range(4)]
                       for role in ("train", "val")}
        role_graphs["val"].append(graph("single", x[:2], [(0, 1)], [0]))
        labels = dict(train=[0, 1, 0, 1], val=[0, 1, 0, 1, 0], H=object())
        opts = Settings(seed=33, source_orders=5)
        with patch.object(probe, "orders", wraps=orders) as seen:
            result = probe.run_probe(model, TaskData(role_graphs, labels, {}), opts, PLAN)
        json.dumps(result, allow_nan=False)
        self.assertEqual([c.args[2:] for c in seen.call_args_list], [("probe_train", 1)] * 4 + [("validation", 8)] * 5)
        self.assertEqual(result["train"]["multicandidate_choices"], 4)
        val = result["validation"]
        self.assertEqual(val["multicandidate_fraction"], .8)
        self.assertEqual(val["single_candidate_choices"], 8)
        self.assertEqual(val["single_candidate_nll"], 0.)
        self.assertIsNone(val["per_graph"][-1]["interaction_minus_shared"])
        self.assertLess(val["interaction_minus_shared"], -.4)
        self.assertLess(val["bootstrap"]["interval"][1], 0.)
        self.assertEqual(val["bootstrap"]["samples"], 2000)
        centered = np.array(result["fit"][probe.INTERACTION]["centered_class_weights"])
        np.testing.assert_allclose(centered.sum(0), 0., atol=1e-14)
        self.assertTrue(model.training)
        self.assertFalse(model.shared.training)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, original[key]))
        self.assertTrue(all(p.requires_grad and torch.equal(p.grad, torch.ones_like(p)) for p in model.parameters()))

    def test_paired_bootstrap_resamples_graphs_and_whole_choice_counts(self):
        counts = np.array([1, 25, 0])
        differences = np.array([2., -10., 0.])
        info = probe._bootstrap(counts, differences, 2000, 104)
        rng = np.random.default_rng(104)
        values = []
        for _ in range(2000):
            indices = rng.integers(3, size=3)
            denominator = counts[indices].sum()
            if denominator:
                values.append(differences[indices].sum() / denominator)
        self.assertEqual(info["valid_samples"], len(values))
        np.testing.assert_array_equal(info["interval"], np.quantile(values, [.025, .975]))

    def test_no_effective_training_or_validation_choices(self):
        model = Model(1, 2, 1, [], hidden=2, backbone="prefix_gin")
        x = torch.ones(2, 1)
        task = TaskData(dict(train=[graph("t", x, [(0, 1)], [0])], val=[graph("v", x, [], [])]),
                        dict(train=[1], val=[0]), {})
        output = probe.run_probe(model, task, Settings(), PLAN)
        json.dumps(output, allow_nan=False)
        self.assertEqual(output["train"]["single_candidate_nll"], 0.)
        self.assertEqual(output["fit"][probe.INTERACTION]["status"], "no_effective_training_choices")
        self.assertIsNone(output["validation"]["single_candidate_nll"])
        self.assertIsNone(output["validation"]["multicandidate_fraction"])
        self.assertIsNone(output["validation"]["interaction_minus_shared"])
        self.assertEqual(output["validation"]["bootstrap"]["valid_samples"], 0)
        self.assertIsNone(output["validation"]["bootstrap"]["interval"])
