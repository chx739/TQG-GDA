"""Diagnostics on detached activations or independent autograd traversals."""

import numpy as np
import torch

from nn11 import reduce_rows
from spectrum11 import require, summary


def ratio(a, b):
    require(np.isfinite(a).all() and np.isfinite(b).all(), "diagnostic inputs")
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def norm(x):
    return x.double().square().sum(1).sqrt()


def graph_norm(x, g):
    return reduce_rows(x.double().square().sum(1), g.lengths).sqrt()


def divide(a, b):
    # Keep a zero denominator distinct from unexpected non-finite arithmetic.
    return ratio(a.cpu().numpy(), b.cpu().numpy())


def collect_metrics(rows):
    result = {}
    for key in rows[0]:
        values = np.concatenate([row[key] for row in rows])
        result[key] = summary(values, "zero delta norm" if key == "cosine" else "zero reference norm")
    return result


def gain_summary(metrics, donors):
    out = dict(donors=len(donors), graphs=sum(len(d["alpha"]) for d in metrics))
    no_positive = np.concatenate([d["no_positive"] for d in metrics])
    for key in metrics[0]:
        values = np.concatenate([d[key] for d in metrics])
        require(np.isfinite(values).all(), "gain statistics")
        if key in (
            "clip_lower",
            "clip_upper",
            "clip_denominator",
            "clip_graphs",
            "eligible_graphs",
            "no_positive",
            "donor_empty",
        ):
            out[key] = int(values.sum())
        elif key == "identity":
            out[key] = float(values.mean())
        elif key in ("alpha", "operator_strength"):
            out[key] = summary(values)
        else:
            out[key] = summary(np.where(no_positive, np.nan, values), "no positive source modes")
    for key in ("clip_lower", "clip_upper"):
        out[key + "_rate"] = out[key] / out["clip_denominator"] if out["clip_denominator"] else None
    out["clip_graph_rate"] = out["clip_graphs"] / out["eligible_graphs"] if out["eligible_graphs"] else None
    out["clip_all_graph_rate"] = out["clip_graphs"] / out["graphs"]
    out["clip_null_reason"] = None if out["eligible_graphs"] else "no eligible mapping"
    return out


def gradient_stats(first, second):
    a, b = (torch.cat([t.detach().flatten().double() for t in items]) for items in (first, second))
    na, nb, diff, combined, dot = torch.stack(
        [a.norm(), b.norm(), (b - a).norm(), ((a + b) * 0.5).norm(), a @ b]
    ).tolist()
    require(np.isfinite([na, nb, diff, combined, dot]).all(), "nonfinite gradient")
    return dict(
        native=na,
        replay=nb,
        difference=diff,
        combined=combined,
        cosine=dot / (na * nb) if na * nb else None,
        valid=int(bool(na * nb)),
        reason=None if na * nb else "zero gradient norm",
    )


def gradients(net, losses, batch, identity):
    params = dict(net.named_parameters())
    # No accumulation into .grad. The combined training backward is separate.
    a, b = [torch.autograd.grad(loss, tuple(params.values()), retain_graph=True) for loss in losses]
    report = dict(
        batch=batch,
        identity=bool(identity),
        all=gradient_stats(a, b),
        bce_native=losses[0].item(),
        bce_replay=losses[1].item(),
    )
    for key in ("encoder", "head"):
        indices = [i for i, k in enumerate(params) if k.startswith("head.") == (key == "head")]
        report[key] = gradient_stats([a[i] for i in indices], [b[i] for i in indices])
    return report


@torch.no_grad()
def propagation(net, g, traces, native, replay):
    layers = []
    for block, ref, (h, m, rm, z, out) in zip(net.layers, *traces, strict=True):
        local = block(h + m)
        base = graph_norm(m, g)
        layers.append(
            dict(
                eta=divide(graph_norm(rm.double() - m, g), base),
                E0=divide(reduce_rows(z, g.lengths), base.square()),
                negative=reduce_rows((rm < 0).double().mean(1), g.lengths, "mean").cpu().numpy(),
                eta_B=divide(graph_norm(out.double() - local, g), graph_norm(local, g)),
                hidden=divide(graph_norm(out.double() - ref[-1], g), graph_norm(ref[-1], g)),
            )
        )
    delta = (replay[0].double() - native[0]).cpu().numpy()
    require(np.isfinite(delta).all(), "margin delta")
    return layers, dict(
        readout=divide(norm(replay[1].double() - native[1]), norm(native[1])),
        margin_delta=delta,
        margin_abs=np.abs(delta),
        flip=((native[0] > 0) != (replay[0] > 0)).cpu().numpy(),
    )


def summarize_layers(batches):
    results = [collect_metrics(layer) for layer in zip(*batches, strict=True)]
    for row in results:
        row["zero_message"] = row.get("eta", row.get("eta_target"))["null"]
    return results


def compare_deltas(g, m, target, source, controls=None):
    base = graph_norm(m, g)
    nt, ns = graph_norm(target, g), graph_norm(source, g)
    dot = reduce_rows((target.double() * source).sum(1), g.lengths)
    row = dict(
        eta_target=divide(nt, base),
        eta_source=divide(ns, base),
        difference=divide(graph_norm(target - source, g), base),
        cosine=divide(dot, nt * ns),
    )
    if controls is not None:
        for key, d in controls.items():
            row["eta_" + key] = divide(graph_norm(d, g), base)
            row["target_minus_" + key] = row["eta_target"] - row["eta_" + key]
    return row
