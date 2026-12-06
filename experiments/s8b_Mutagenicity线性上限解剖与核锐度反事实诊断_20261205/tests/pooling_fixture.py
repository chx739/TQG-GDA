"""Synthetic SourceClassifier parity in the frozen model interpreter."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from s8b_features import extract_pools, head_blocks
from features import embed
from cela.data import Graph
from cela.warmup import SourceClassifier, graph_data

torch.manual_seed(564)
torch.set_num_threads(1)
pre = dict(input_dim=5, num_edge_types=3, typed_edges=True, num_classes=2)
model = SourceClassifier(pre, 64, 'pyg_gin_layernorm', 'mean_max_concat').eval()
graphs = []
for idx in range(7):
    n = idx + 3
    ends = torch.arange(n - 1)
    edges = torch.stack((ends, ends + 1), dim=1)
    g = Graph(str(idx), torch.randn(n, 5), torch.arange(n) % 5, edges, ends % 3)
    graphs.append(graph_data(g))

score, full = embed(model, graphs, 3)
terms, _, bias = head_blocks(full, model.head.weight.detach().numpy(), model.head.bias.detach().numpy())
assert np.max(np.abs(score - (terms.sum(axis=1) + bias))) < 1e-5
pool, native = extract_pools(model, graphs, 3)
assert np.array_equal(native, full[:, 128:])
assert np.max(np.abs(native - pool['mean_max'])) < 1e-6
assert set(pool) == {'mean', 'max', 'sum', 'logsumexp', 'q90', 'mean_max', 'mean_q90', 'mean_std'}
assert all(entries.dtype == np.float64 for entries in pool.values())
