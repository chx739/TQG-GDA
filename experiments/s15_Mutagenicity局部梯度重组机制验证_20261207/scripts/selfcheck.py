"""Small synthetic checks; real runs also assert source/target gradient closure."""
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Data

from diagnostics import conditionals
from gradients import BLOCKS, GRID, capture, stats, target_ratios, updated_logits
from model import Model, Inputs

torch.manual_seed(0)


def graph(n):
    chain = torch.stack([torch.arange(n-1), torch.arange(1, n)])
    return Data(x=F.one_hot(torch.arange(n) % 14, 14).float(),
                edge_index=torch.cat([chain, chain.flip(0)], dim=1),
                edge_attr=F.one_hot(torch.arange(2*(n-1)) % 3, 3).float())


data = SimpleNamespace(graphs=[graph(n) for n in (2, 3, 4, 5)])
model = Model().cuda().double().eval()
source = capture(model, Inputs.batch(data, [0, 1]), np.array([0, 1]))
target = capture(model, Inputs.batch(data, [2, 3]), np.array([1, 0]))
s_codes = np.array([0, 1, 1, 2, 2])
t_codes = np.array([0, 0, 1, 3, 0, 1, 2, 3, 3])
for block in BLOCKS:
    ss = stats(source, s_codes, block, True)
    ts = stats(target, t_codes, block, True)
    summary = conditionals(ss, ts, {i: i for i in range(4)})
    ratio, cov = target_ratios(ss[0], ss[1], ts[0], ts[1])
    assert abs(cov + summary["unseen_mass"] - 1) < 1e-12
    assert summary["support_mismatch_mass"] > 0
    assert summary["error"]["norms"]["single_class_support"] > 0
    arr = ratio.cpu().numpy()
    assert np.array_equal(np.sort(arr), np.sort(arr[np.random.default_rng(0).permutation(len(arr))]))

    uncapped = Inputs.batch(data, [2, 3])
    uncapped.x, uncapped.edge_attr = uncapped.x.double(), uncapped.edge_attr.double()
    grad = target.gradient[block]
    layer = model.readout if block == "W_cls" else model.last
    original = layer.weight.detach().clone()
    with torch.no_grad():
        for rms, step in zip(GRID, updated_logits(target, block, grad), strict=True):
            layer.weight.copy_(original - step["eta"] * grad)
            assert abs(step["rms"] - rms) < 1e-4
            np.testing.assert_allclose(step["logits"], model(uncapped).cpu().numpy(), atol=1e-10)
        layer.weight.copy_(original)
print("PASS: FP64 autograd closure, unseen plus missing-class closure, shuffle histogram, RMS matching and full-forward parity")
