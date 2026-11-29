import itertools
import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from cela.adaptation import _order_response, _structural_risk, prefix_moments
from cela.model import Model, Trace, edge_log_probs, order_logits, source_loss
from cela.structure import NUM_TOKENS, block_bounds, prefix_layout


def graph(x, edges, marks, types=None):
    n = len(x)
    return SimpleNamespace(
        id="example", x=x, node_type=torch.arange(n) % 3 if types is None else types,
        edges=torch.as_tensor(edges, dtype=torch.long).reshape(-1, 2),
        edge_type=torch.as_tensor(marks, dtype=torch.long),
    )


class ModelTests(unittest.TestCase):
    def test_declared_single_mark_uses_typed_prefix_messages(self):
        typed = Model(1, 2, 1, [], hidden=8, typed_edges=True, backbone="prefix_gin")
        untyped = Model(1, 2, 1, [], hidden=8, typed_edges=False, backbone="prefix_gin")
        self.assertEqual(len(typed.encoder.edge_embeddings), 2)
        self.assertEqual(len(untyped.encoder.edge_embeddings), 0)

    def setUp(self):
        torch.manual_seed(33)
        self.model = Model(3, 3, 2, (0, 1), hidden=8, blocks=3).double()
        self.g = graph(torch.randn(6, 3, dtype=torch.double),
                       [(0, 3), (1, 3), (3, 5), (1, 4), (0, 2), (0, 4), (2, 3)], [0, 1, 0, 1, 0, 0, 1])
        self.order = torch.tensor([4, 6, 5, 0, 1, 2, 3])
        self.eta = torch.linspace(-1., 2., NUM_TOKENS, dtype=torch.double)
        self.components = torch.arange(NUM_TOKENS) % 2

    def test_blocks_and_prefix_roles(self):
        self.assertEqual(list(block_bounds(9, 4)), [(0, 3), (3, 6), (6, 8), (8, 9)])
        self.assertEqual(list(block_bounds(2, 4)), [(0, 1), (1, 2)])
        edges = np.array([[0, 1], [1, 2], [2, 3]])
        layout = prefix_layout(5, edges, np.array([0, 0, 1]), np.array([2, 3, 4]),
                               np.zeros(5, dtype=int), 1)
        np.testing.assert_equal(layout.group_key[layout.group], [1, 2, 0])
        np.testing.assert_equal(layout.token, [5, 4, 2])

    def test_typed_order_cache_counts(self):
        for par in self.model.parameters():
            torch.nn.init.zeros_(par)
        cache = self.model.trace(self.g, self.order)
        n, m = len(self.g.x), len(self.g.edges)
        available = 2 * (math.comb(n, 2) - torch.arange(m, dtype=torch.double))
        torch.testing.assert_close(cache.log_w.exp().sum((1, 2)), available)
        direct = -available.log()[:, None].expand(m, self.model.num_classes)
        torch.testing.assert_close(edge_log_probs(cache), direct)

    def test_reverse_cache_values_and_training_gradients(self):
        cache = self.model.trace(self.g, self.order)
        ref = self.model.trace(self.g, self.order, reference=True)
        torch.testing.assert_close(cache.log_w, ref.log_w)
        self.assertTrue(cache.log_w.isneginf().any())
        for name in ("a", "true_k", "true_j", "true_u", "prior_logits"):
            torch.testing.assert_close(getattr(cache, name), getattr(ref, name))
        params = tuple(self.model.parameters())
        fast = torch.autograd.grad(source_loss(cache, 2, 9), params)
        slow = torch.autograd.grad(source_loss(ref, 2, 9), params)
        for left, right in zip(fast, slow):
            self.assertTrue(left.isfinite().all())
            torch.testing.assert_close(left, right)
        for layer in (self.model.shared[0], self.model.shared[2]):
            self.assertGreater(fast[next(i for i, p in enumerate(params) if p is layer.weight)].norm(), 0)
        grad_w = fast[next(i for i, p in enumerate(params) if p is self.model.w)]
        self.assertGreater(grad_w.norm(), 0)
        self.assertAlmostEqual(float(grad_w.sum()), 0., places=12)

    def test_corresponding_relabel_is_invariant_and_suffix_cannot_change_prefix(self):
        mapping = torch.tensor([1, 4, 5, 0, 3, 2])
        new_edges = mapping[self.g.edges].sort(dim=1).values
        inv = mapping.argsort()
        relabeled = graph(self.g.x[inv], new_edges, self.g.edge_type, self.g.node_type[inv])
        altered = graph(self.g.x, self.g.edges[self.order].clone(), self.g.edge_type[self.order].clone())
        altered.edges[-2:] = torch.tensor([[0, 5], [2, 5]])
        altered.edge_type[-2:] = 1 - altered.edge_type[-2:]
        for dtype, bias in ((torch.float64, 0.), (torch.float32, 1e8)):
            model = self.model.to(dtype)
            with torch.no_grad():
                model.shared[2].bias.fill_(bias)
            original = model.trace(self.g, self.order)
            rel = model.trace(relabeled, self.order)
            # Relabeling reorders the floating-point sums in the encoder.
            atol = 10 * torch.finfo(dtype).eps
            torch.testing.assert_close(original.log_w, rel.log_w, rtol=0, atol=atol)
            torch.testing.assert_close(order_logits(original, self.eta, self.components),
                                       order_logits(rel, self.eta, self.components), rtol=0, atol=7 * atol)
            changed = model.trace(altered, torch.arange(len(altered.edges)))
            torch.testing.assert_close(original.prior_logits, changed.prior_logits)
            for prob in (edge_log_probs, lambda t: edge_log_probs(t, self.eta, self.components)):
                torch.testing.assert_close(prob(original)[:-2], prob(changed)[:-2], rtol=0, atol=1e-14)

    @torch.no_grad()
    def test_all_typed_sequences_sum_to_one_per_class(self):
        x, pairs = self.g.x[:4], list(itertools.combinations(range(4), 2))
        source = torch.zeros(3, dtype=torch.double)
        adapted = torch.zeros_like(source)
        for sequence in itertools.permutations(pairs, 2):
            for marks in itertools.product((0, 1), repeat=2):
                tr = self.model.trace(graph(x, sequence, marks), [0, 1])
                source += edge_log_probs(tr).sum(0).exp()
                adapted += edge_log_probs(tr, self.eta, self.components).sum(0).exp()
        torch.testing.assert_close(source, torch.ones_like(source))
        torch.testing.assert_close(adapted, torch.ones_like(adapted))

    def test_empty_graph_and_invalid_orders(self):
        for n in (0, 3):
            empty = graph(self.g.x[:n], [], [])
            tr = self.model.trace(empty, [])
            self.assertEqual(edge_log_probs(tr).shape, (0, 3))
            torch.testing.assert_close(order_logits(tr, self.eta, self.components), tr.prior_logits)
        with self.assertRaisesRegex(ValueError, "permutation"):
            self.model.trace(self.g, [0] * len(self.g.edges))
        duplicate = graph(self.g.x, [(0, 1), (0, 1)], [0, 1])
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.model.trace(duplicate, [0, 1])

    def test_float32_source_double_zero_tilt_recovers_exactly(self):
        tr = self.model.float().trace(self.g, self.order)
        self.assertEqual(tr.a.dtype, torch.float64)
        self.assertEqual(tr.log_w.dtype, torch.float64)
        self.assertEqual(tr.true_u.dtype, tr.log_w.dtype)
        eta = torch.zeros(NUM_TOKENS, dtype=torch.float64, requires_grad=True)
        source = edge_log_probs(tr)
        for components in (None, self.components):
            log_p = edge_log_probs(tr, eta, components)
            self.assertEqual(log_p.dtype, torch.float64)
            self.assertTrue(torch.equal(log_p, source))
            gradient, = torch.autograd.grad(log_p.sum(), eta)
            self.assertTrue(gradient.isfinite().all())

    def test_float32_shared_intercept_preserves_probabilities_and_gradients(self):
        model = self.model.float().eval()
        pairs = list(itertools.combinations(range(4), 2))
        orders = [graph(self.g.x[:4], edges, marks) for edges in itertools.permutations(pairs, 2)
                  for marks in itertools.product((0, 1), repeat=2)]
        components = torch.arange(NUM_TOKENS) // 2

        def probabilities():
            with torch.no_grad():
                values = []
                for g in orders:
                    tr = model.trace(g, [0, 1])
                    values.append(torch.stack([edge_log_probs(tr).sum(0),
                                               edge_log_probs(tr, self.eta, components).sum(0)]))
                return torch.stack(values).exp()

        def gradients(reference=False):
            tr = model.trace(self.g, self.order, reference=reference)
            return torch.autograd.grad(source_loss(tr, 2, 9), tuple(model.parameters()))

        baseline = probabilities()
        torch.testing.assert_close(baseline.sum(0), torch.ones_like(baseline[0]), atol=2e-14, rtol=0)
        self.assertGreater(baseline[:, 0, 0].std().item(), 1e-5)
        self.assertGreater((baseline[:, 0] - baseline[:, 1]).abs().max().item(), 1e-5)
        base_grad = gradients()
        for bias in (100., 1e8, -1e30):
            with torch.no_grad():
                model.shared[2].bias.fill_(bias)
            torch.testing.assert_close(probabilities(), baseline, rtol=0, atol=0)
            for expected, actual in zip(base_grad, gradients(), strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for expected, actual in zip(base_grad, gradients(reference=True), strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-7)

    def test_common_group_intercepts_preserve_each_class_choice_distribution(self):
        model = self.model.float().eval()
        graphs = [graph(self.g.x[:4], [edge], [mark])
                  for edge in itertools.combinations(range(4), 2) for mark in (0, 1)]
        def distributions():
            result = []
            for g in graphs:
                trace = model.trace(g, [0])
                result.append(torch.stack([edge_log_probs(trace)[0],
                                           edge_log_probs(trace, self.eta, self.components)[0]]))
            return torch.stack(result).exp()
        with torch.no_grad():
            baseline = distributions()
            torch.testing.assert_close(baseline.sum(0), torch.ones_like(baseline[0]), atol=2e-14, rtol=0)
            self.assertGreater((baseline[:, :, 0] - baseline[:, :, 1]).abs().max().item(), 1e-6)
            for scale in (1e8, 1e20):
                model.group_head[-1].bias.copy_(torch.tensor([scale, -scale, scale]))
                torch.testing.assert_close(distributions(), baseline, atol=0, rtol=0)
        loss = source_loss(model.trace(self.g, self.order), 1, len(self.g.edges))
        last = model.group_head[-1]
        wgrad, bgrad = torch.autograd.grad(loss, [last.weight, last.bias])
        self.assertGreater(wgrad.abs().max().item(), 0.)
        self.assertTrue(torch.equal(bgrad, torch.zeros_like(bgrad)))

    def test_prior_keeps_class_bias_contrasts_and_cancels_common_intercept(self):
        model = self.model.float().eval()
        with torch.no_grad():
            bias = model.prior_head[-1].bias
            bias.zero_()
            tr = model.trace(self.g, self.order)
            original = order_logits(tr).softmax(0)
            bias.fill_(1e20)
            torch.testing.assert_close(model.prior_logits(self.g), tr.prior_logits, atol=0, rtol=0)
            torch.testing.assert_close(order_logits(model.trace(self.g, self.order)).softmax(0),
                                       original, atol=0, rtol=0)
            bias.copy_(torch.tensor([1., -1., 0.]))
            torch.testing.assert_close(model.prior_logits(self.g).log_softmax(0),
                                       (tr.prior_logits + bias).log_softmax(0))

    def test_equal_large_class_tilts_retain_source_odds(self):
        from cela.pipeline import ensemble
        tr = self.model.trace(graph(self.g.x[:3], [], []), [])
        tr.prior_logits = torch.tensor([0., 2., 0.], dtype=torch.float64)
        nu = torch.tensor([5e16, 5e16, -1e17], dtype=torch.float64)
        expected = torch.tensor([0., 2., -1.5e17], dtype=torch.float64).softmax(0)
        torch.testing.assert_close(order_logits(tr, nu=nu).softmax(0), expected)
        for logp in ensemble([tr], None, None, nu)[:2]:
            torch.testing.assert_close(logp.exp(), expected)

    def test_large_component_constants_in_cross_component_groups(self):
        # A new graph can compare A's two components in the same group.
        lw = torch.full((3, 2, NUM_TOKENS), -torch.inf, dtype=torch.double)
        lw[:, :, :4] = torch.tensor([[2., 1., 4., .3], [.4, 2., 1., 5.]], dtype=torch.double).log()
        a = torch.tensor([[.7, -.5, 1.1], [1.3, 2.1, -.3]], dtype=torch.double).expand(3, -1, -1)
        k, j = torch.tensor([0, 1, 0]), torch.tensor([0, 1, 3])
        tr = Trace(a.new_zeros(3), lw, a, k, j, lw[torch.arange(3), k, j])
        ids = torch.tensor([0, 0, 1, 1, 2, 3, 4, 5, 6, 7])
        eta = a.new_tensor([-.25, .5, .75, -.5] + [0.] * 6)
        for base, gauge in ((eta, 1e15), (torch.zeros_like(eta), torch.finfo(eta.dtype).max)):
            for groups in (torch.zeros_like(ids), ids):
                shift = torch.where(groups % 2 == 0, torch.ones_like(eta), -torch.ones_like(eta)) * gauge
                shifted = base + shift
                log_p = edge_log_probs(tr, base, groups)
                for comp in (groups, None) if groups.max() == 0 else (groups,):
                    torch.testing.assert_close(edge_log_probs(tr, shifted, comp), log_p, atol=0, rtol=0)
                if not base.any():
                    torch.testing.assert_close(log_p, edge_log_probs(tr), atol=0, rtol=0)
                d, matrix, observed = prefix_moments(tr, shifted, groups)
                ref_d, ref_matrix, ref_observed = prefix_moments(tr, base, groups)
                for actual, expected in ((d, ref_d), (matrix, ref_matrix), (observed, ref_observed)):
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                torch.testing.assert_close(d[1:], log_p.cumsum(0)[:-1], atol=2e-14, rtol=0)
                response = _order_response(tr, shifted.numpy(), groups.numpy())
                for actual, expected in zip(response, _order_response(tr, base.numpy(), groups.numpy())):
                    np.testing.assert_array_equal(actual, expected)
                np.testing.assert_allclose(response[1], log_p.sum(0).log_softmax(0), atol=2e-14, rtol=0)

        # Only within-component cells co-occur in each observed training group.
        mass = np.full((2, NUM_TOKENS), -np.inf)
        mass[0, :2] = np.log([2., .3])
        mass[1, 2:4] = np.log([.4, 5.])
        def risk(offset):
            return _structural_risk(mass, np.array([0, 3]), np.ones(2), offset.numpy(), information=True)
        shift = torch.where(ids % 2 == 0, torch.ones_like(eta), -torch.ones_like(eta)) * 1e15
        for actual, expected in zip(risk(eta + shift), risk(eta)):
            np.testing.assert_array_equal(actual, expected)

    def test_cross_component_strata_and_log_odds(self):
        # One abstract candidate in every (k,j) cell, including unseen comparisons.
        W = torch.tensor([[1., 3., 2., 4.], [3., 1., 4., 1.]], dtype=torch.double)
        a = torch.tensor([[0., 0.4, -0.1], [-0.2, 0., 0.5]], dtype=torch.double)
        src = W[:, :, None] * a.exp()[:, None, :]
        src /= src.sum((0, 1))
        eta = self.eta[:4]
        comp = torch.tensor([0, 0, 1, 1])
        tilt = src * eta.exp()[None, :, None]
        normalized = torch.zeros_like(src)
        for i in range(2):
            j = comp == i
            normalized[:, j] = tilt[:, j] * (src[:, j].sum((0, 1)) / tilt[:, j].sum((0, 1)))
        for k, j in itertools.product(range(2), range(4)):
            tr = Trace(torch.zeros(3, dtype=torch.double), W.log()[None], a[None],
                       torch.tensor([k]), torch.tensor([j]), W[k, j].log()[None])
            adapted = edge_log_probs(tr, eta, comp)[0]
            torch.testing.assert_close(adapted.exp(), normalized[k, j])
            torch.testing.assert_close(edge_log_probs(tr, eta + torch.tensor([5, 5, -2, -2]), comp)[0], adapted)
            torch.testing.assert_close(edge_log_probs(tr, torch.zeros_like(eta), comp), edge_log_probs(tr))
            src_l = src[:, comp == comp[j]].sum((0, 1))
            tilt_l = tilt[:, comp == comp[j]].sum((0, 1))
            corr = src_l.log() - tilt_l.log()
            observed = adapted - edge_log_probs(tr)[0]
            torch.testing.assert_close(observed[0] - observed, corr[0] - corr)
            # Within a selected (group,component), token choice is independent of class/prior.
            in_comp = comp == comp[j]
            conditional = normalized[k, j] / normalized[k, in_comp].sum(0)
            expected = (W[k, j] * eta[j].exp()) / (W[k, in_comp] * eta[in_comp].exp()).sum()
            torch.testing.assert_close(conditional, expected.expand_as(conditional))

    def test_section_313_ranking_reversal(self):
        log3 = math.log(3)
        a = torch.tensor([[[0., log3], [log3, 0.]]], dtype=torch.double)
        eta = torch.tensor([-log3 / 2, log3 / 2], dtype=torch.double)
        comp = torch.zeros(2, dtype=torch.long)
        for mass, expected in (([[.05, .45], [.9, .1]], [21 / 26, 25 / 34]),
                               ([[.9, .1], [.1, .9]], [.75, 9 / 11])):
            w = torch.tensor(mass, dtype=torch.double).log()[None]
            tr = Trace(torch.zeros(2, dtype=torch.double), w, a, torch.tensor([0]), torch.tensor([0]),
                       w[0, 0, :1])
            for posterior, p in zip((order_logits(tr), order_logits(tr, eta, comp)), expected):
                self.assertAlmostEqual(float(posterior.softmax(0)[1]), p, places=12)


if __name__ == "__main__":
    unittest.main()
