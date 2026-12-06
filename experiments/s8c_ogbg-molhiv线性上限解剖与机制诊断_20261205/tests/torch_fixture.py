"""Check both native forwards with a synthetic graph store."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from s8c_extract import blocks, extract_role, pool_view
from b_gine import GINE
from neural import Classifier

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(3405)


class Graphs:
    def batch(self, ids):
        lengths = torch.tensor([3 + int(i) % 3 for i in ids])
        nn = int(lengths.sum())
        starts = torch.cumsum(lengths, 0) - lengths
        a = torch.cat([torch.arange(s, s+c-1) for s, c in zip(starts, lengths, strict=True)])
        edges = torch.stack((torch.cat((a, a+1)), torch.cat((a+1, a))))
        x = torch.zeros((nn, 9), dtype=torch.long)
        x[:, 0] = torch.arange(nn) % 4
        bonds = torch.zeros((edges.shape[1], 3), dtype=torch.long)
        return x, edges, bonds, lengths


for model in (Classifier('gine'), GINE()):
    row, stats = extract_role(model.eval(), Graphs(), np.arange(7), 3)
    w = np.diff(model.head.weight.detach().double().numpy(), axis=0)[0]
    b = float(np.diff(model.head.bias.detach().double().numpy())[0])
    _, result = blocks(row['full'], w, b)
    np.testing.assert_allclose(result, row['score'], atol=1e-5, rtol=0)
    np.testing.assert_allclose(pool_view(row, 'mean_max'), row['full'][:, -256:], atol=1e-5, rtol=0)
    assert stats['n'] == 27 and stats['covariance_trace'] > 0.
