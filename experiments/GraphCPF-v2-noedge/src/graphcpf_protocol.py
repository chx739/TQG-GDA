"""Shared blind and scoring identifiers and summaries."""
import numpy as np


REPLAY_TOLERANCE = 1e-6
ARCHIVED_MODELS = ("A_0", "A_mu", "B_var", "B_2", "C_2")
PROJECTION_EPSILON = 1e-12
PAIR = ("B_no_edge", "C_no_edge")
MODELS = ("B_2", "C_2", *PAIR)
SWAPS = ("w_B_r_C", "w_C_r_B")
COMPONENTS = ("parallel", "perpendicular", "constant")
MSE_MODELS = ("A_mu", *MODELS)


def stats(values):
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite blind diagnostic")
    if not len(values):
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None}
    p10, median, p90 = np.quantile(values, [0.1, 0.5, 0.9])
    return {"count": len(values), "mean": float(values.mean()), "median": float(median),
            "p10": float(p10), "p90": float(p90)}


