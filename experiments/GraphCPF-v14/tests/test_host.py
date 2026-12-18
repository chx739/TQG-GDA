import importlib
import sys

import numpy as np
import pytest
import torch

from src import data14 as d
from src import host14 as h


@pytest.mark.parametrize(
    "track,project", [("S", "GraphCPF-v12")]
)
def test_v12(monkeypatch, track, project):
    monkeypatch.syspath_prepend(str(d.ROOT.parent / project / "src"))
    for module in ("aux12", "host12", "host12_linear"):
        monkeypatch.delitem(sys.modules, module, raising=False)
    ref = importlib.import_module("host12")
    cfg = dict(
        node_categories=list(range(14)),
        edge_categories=track == "S",
        dataset="Mutagenicity",
        strong_host=dict(width=64, layers=3, head="R1"),
    )
    net = h.network(track, 3)
    old = (ref.GINE if track == "S" else ref.GIN)(cfg, 3)
    for k, v in old.state_dict().items():
        assert torch.equal(v, net.state_dict()[k])
    graphs = d.graphs(track)[:67]
    a = h.encode(net, graphs)
    b, _ = ref.features(old, cfg, graphs, None)
    assert a.dtype == np.float64 and a.tobytes() == b.tobytes()
    y = np.arange(len(a)) % 2
    pred = h.probability(h.logistic(a, y), a)
    assert pred.tobytes() == ref.probability(ref.logistic(b, y), b).tobytes()
    # Two epochs with a tail batch. Compare each update before fitting the LR.
    trainer = ref.Trainer(cfg, graphs, y, 0, 3, "cpu")
    step = torch.optim.AdamW.step
    trajectory = []

    def capture(opt, *args, **kwargs):
        result = step(opt, *args, **kwargs)
        trajectory.append(
            [v.detach().numpy().tobytes() for v in opt.param_groups[0]["params"]]
        )
        return result

    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.AdamW, "step", capture)
        state, head = h.fit(track, graphs, y, (3, 3), epochs=2, device="cpu")
    assert len(trajectory) == 4
    for expected in trajectory:
        trainer.step()
        assert expected == [
            v.detach().numpy().tobytes() for v in trainer.net.parameters()
        ]
    assert all(
        v.detach().numpy().tobytes() == state[k].tobytes()
        for k, v in trainer.net.state_dict().items()
    )
    only = h.fit(track, graphs, np.ones_like(y), (3, 3))
    assert only[0] is None and np.all(h.predict(track, only, graphs) == 1)


@pytest.mark.parametrize("failure", ["first_batch", "final_weights"])
def test_training_fail_fast(monkeypatch, failure):
    graphs = [
        dict(
            x=np.arange(3)[:, None],
            edge_index=np.array([[0, 1], [1, 0]]),
            edge_attr=np.zeros((2, 1), dtype=int),
        )
    ] * 65
    if failure == "first_batch":
        ce = torch.nn.functional.cross_entropy

        def corrupt_loss(logits, y):
            loss = ce(logits, y)
            # Constant offset leaves the gradient and the last batch finite.
            return loss + float("inf") if len(y) == 64 else loss

        monkeypatch.setattr(torch.nn.functional, "cross_entropy", corrupt_loss)
    else:
        step = torch.optim.AdamW.step

        def corrupt_parameters(opt, *args, **kwargs):
            step(opt, *args, **kwargs)
            param = opt.param_groups[0]["params"][-1]
            if opt.state[param]["step"] == 2:
                with torch.no_grad():
                    param.fill_(float("inf"))

        monkeypatch.setattr(torch.optim.AdamW, "step", corrupt_parameters)
    with pytest.raises(
        ArithmeticError,
        match="CE" if failure == "first_batch" else "nonfinite final host",
    ):
        h.fit("S", graphs, np.arange(65) % 2, (4, 4), epochs=1, device="cpu")
