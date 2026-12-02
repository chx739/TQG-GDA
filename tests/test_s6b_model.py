import itertools
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from cela.data import Graph
from cela.model import edge_log_probs, source_loss
from cela.structure import pair_ids, prefix_layout
from importlib import import_module

b = import_module("experiments.s6_ogbg-molhiv节点规模迁移_20261201.scripts.b_model")


class S6BPrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = torch.Generator().manual_seed(17)
        cls.graphs = []
        for gid, (n, m) in enumerate([(9, 14), (6, 8), (3, 1), (2, 0)]):
            pairs = torch.tensor(list(itertools.combinations(range(n), 2)), dtype=torch.long)
            edges = pairs[torch.randperm(len(pairs), generator=rng)[:m]]
            atoms = torch.randint(5, 9, (n,), generator=rng)
            cls.graphs.append(Graph(str(gid), torch.nn.functional.one_hot(atoms, 119).float(),
                                    atoms, edges, torch.randint(5, (m,), generator=rng)))
        pre = dict(input_dim=119, num_edge_types=5, common_types=[5, 7, 6, 15])
        cls.model = b.make_model(SimpleNamespace(pre=pre), "cpu").double()
        cls.perms = [next(b.orders(g, b.SEED, "validation", 1)) for g in cls.graphs]

    def test_batched_values_and_gradients_match_forward_deletion(self):
        model, graphs, perms = self.model, self.graphs, self.perms
        fast = b.batch_traces(model, graphs, perms)
        exact = [model.trace(g, order, reference=True) for g, order in zip(graphs, perms)]
        for a, z in zip(fast, exact):
            for field in vars(a):
                torch.testing.assert_close(getattr(a, field), getattr(z, field), atol=1e-12, rtol=1e-10)
        def grad(ts):
            loss = sum(source_loss(t, i % 2, 7.) for i, t in enumerate(ts))
            return torch.autograd.grad(loss, tuple(model.parameters()))
        for a, z in zip(grad(fast), grad(exact)):
            torch.testing.assert_close(a, z, atol=1e-11, rtol=1e-10)

    def test_strata_do_not_depend_on_prefix_path(self):
        edges = np.array([[0, 1], [1, 2], [2, 3]])
        candidates = np.array([[0, 2], [0, 3], [0, 4]])
        layout = prefix_layout(5, edges, *candidates.T, np.zeros(5, dtype=int), 5, group_by_path=False)
        np.testing.assert_array_equal(layout.group, [0, 0, 0])
        np.testing.assert_array_equal(layout.token, [5, 4, 1])
        self.assertIsNone(self.model.path_emb)

    def test_unrevealed_bond_edits_preserve_prefix_probabilities(self):
        g, order = self.graphs[0], self.perms[0]
        all_pairs = list(itertools.combinations(range(len(g.x)), 2))
        used = set(pair_ids(*g.edges.numpy().T, len(g.x)).tolist())
        fresh = [pair for i, pair in enumerate(all_pairs) if i not in used][:2]
        edges, marks = g.edges.clone(), g.edge_type.clone()
        edges[order[-2:]] = torch.tensor(fresh)
        marks[order[-2:]] = (marks[order[-2:]] + 1) % 5
        changed = Graph(g.id, g.x, g.node_type, edges, marks)
        orig, edit = b.batch_traces(self.model, [g, changed], [order, order])
        torch.testing.assert_close(orig.prior_logits, edit.prior_logits)
        torch.testing.assert_close(edge_log_probs(orig)[:-2], edge_log_probs(edit)[:-2], atol=2e-12, rtol=1e-10)
