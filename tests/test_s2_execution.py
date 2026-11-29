import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from cela import pipeline
from cela.data import Graph
from legacy.s2_20261126.scripts import score, source
import torch
from torch_geometric.data import Batch


class S2ExecutionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3405)
        self.cfg = pipeline.Settings(hidden=4)
        self.pre = dict(input_dim=2,num_classes=2,num_edge_types=2,common_types=[0,1],typed_edges=True)
        self.graphs = [Graph(str(i),torch.eye(2),torch.arange(2),torch.tensor([[0,1]]),torch.tensor([i])) for i in range(2)]

    def test_graph_gradients_combine_like_original_batch(self):
        serial = pipeline.make_model(self.pre,self.cfg)
        isolated = copy.deepcopy(serial)
        grads = []
        for g, y in zip(self.graphs,range(2),strict=True):
            source.graph_grad(serial,g,y,self.cfg,0,1,2)
            isolated.zero_grad(set_to_none=True)
            source.graph_grad(isolated,g,y,self.cfg,0,1,2)
            grads.append([None if p.grad is None else p.grad.clone() for p in isolated.parameters()])
        for p,a,b in zip(serial.parameters(),*grads,strict=True):
            if p.grad is None:
                self.assertIsNone(a)
                self.assertIsNone(b)
            else:
                torch.testing.assert_close(p.grad,a+b,rtol=0,atol=0)

    def test_full_graph_budget_preserves_masks_and_edge_marks(self):
        base = source.BudgetGNN(self.pre,dict(hidden=4,layers=3)).eval()
        pyg = [source.pyg_graph(g,self.pre) for g in self.graphs]
        logits = base(Batch.from_data_list(pyg))
        self.assertEqual(tuple(logits.shape),(2,2))
        torch.testing.assert_close(logits,torch.cat([base(Batch.from_data_list([g])) for g in pyg]))
        torch.testing.assert_close(pyg[1].budget,torch.tensor([[np.log1p(2),np.log1p(1),1.]],dtype=torch.float32))
        torch.testing.assert_close(pyg[1].edge_attr,torch.tensor([[0.,1.],[0.,1.]]))

    def test_worker_prefix_batch_norm_matches_serial_and_validation_is_read_only(self):
        cfg = pipeline.Settings(hidden=6, source_orders=2)
        serial = pipeline.make_model(self.pre, cfg)
        parallel = copy.deepcopy(serial)
        opts = [serial.encoder, parallel.encoder]
        norms = [m for m in parallel.modules() if isinstance(m, torch.nn.BatchNorm1d)]
        graphs = [Graph(str(i), torch.eye(2)[[0, 0, 1, i]], torch.tensor([0, 0, 1, i]),
                        torch.tensor([[0, 1], [1, 2], [0, 3]]), torch.tensor([0, 1, i])) for i in range(2)]
        data = SimpleNamespace(graphs=dict(train=graphs, val=graphs),
                               labels=dict(train=torch.arange(2), val=torch.arange(2)))
        grads = torch.empty(2, sum(p.numel() for p in parallel.parameters()))
        for i, graph in enumerate(graphs):
            source.graph_grad(serial, graph, i, cfg, 0, 3, 2)
        with patch.object(source, '_worker_state', (parallel, data, cfg, 3, grads)):
            updates = [source.worker((0, i, i, 2))[1] for i in range(2)]
            self.assertTrue(all(layer.num_batches_tracked.item() == 0 for layer in norms))
            for graph_updates in updates:
                source.apply_batch_stats(norms, graph_updates)
            self.assertTrue(all(layer.num_batches_tracked.item() > 0 for layer in norms))
            buffers = [{k: b.clone() for k, b in model.named_buffers()} for model in opts]
            for key in buffers[0]:
                torch.testing.assert_close(buffers[0][key], buffers[1][key])
            serial.eval()
            for i, graph in enumerate(graphs):
                value, _ = source.worker((None, i, 0, 0))
                target, _ = source.val_cela(serial, graph, i, cfg)
                self.assertAlmostEqual(value, target, places=5)
            for k, b in parallel.encoder.named_buffers():
                torch.testing.assert_close(b, buffers[1][k], atol=0, rtol=0)
    def test_paired_corrections_use_same_graphs(self):
        y,a,b = (np.asarray(x) for x in ([0,1,1,0],[0,1,0,0],[1,1,1,1]))
        values = score.paired(y,a,b,np.tile(np.arange(4),(20,1)))
        self.assertEqual((values['corrected'],values['harmed'],values['net']),(2,1,1))
        self.assertEqual(values['ci_low_pp'],25)
