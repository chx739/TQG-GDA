"""V12 source API. All inputs are in domain order, all fitted parameters are source-only."""

from time import perf_counter

import numpy as np

from aux12 import answers, binary, descriptors, labels, moments, standardize, tasks, vS
from host12 import benchmark, continuous, ensemble_seeds, fit, predict
from host12_linear import logistic, metrics, pca, probability, wl

__all__ = [
    "continuous",
    "prepare",
    "labels",
    "vS",
    "static",
    "benchmark",
    "fit",
    "predict",
    "metrics",
    "pca",
    "ensemble_seeds",
]


def prepare(cfg, graphs, y, s, timings=None):
    y = binary(y, len(graphs))
    start = perf_counter()
    bank, X = tasks(cfg, graphs, y, s)
    bank["continuous"] = continuous(graphs)
    middle = perf_counter()
    bank["standard"] = moments(X)
    bank["descriptor"] = logistic(standardize(X, bank["standard"]), y)
    counts, bank["tables"] = wl(graphs)
    bank["wl"] = logistic(counts, y)
    bank["diag"]["static_lr"] = sum("theta" in bank[k] for k in ("descriptor", "wl"))
    bank["diag"]["heads"] = {k: bank[k]["diag"] for k in ("descriptor", "wl")}
    if timings is not None:
        timings.update(tasks=middle - start, static=perf_counter() - middle)
    return bank


def static(bank, graphs):
    x, v = descriptors(bank, graphs), vS(bank, graphs)
    X = np.column_stack((x, v, answers(bank, x, v)))
    counts, _ = wl(graphs, bank["tables"])
    return dict(
        WL=probability(bank["wl"], counts),
        Descriptor_LR=probability(bank["descriptor"], standardize(X, bank["standard"])),
    )
