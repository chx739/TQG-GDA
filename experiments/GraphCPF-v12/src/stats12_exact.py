"""Exact percentage points for ACC and the two pair-count AUC metrics."""
from fractions import Fraction
from math import lcm

import numpy as np


def percentages(methods):
    """Return three rationals per method. An undefined AUC stays missing."""
    strong = methods["Strong"]
    n = int(strong["n"])
    base = n - int(strong["fp"]) - int(strong["fn"])
    pairs = int(strong["auc"]["pairs"])
    within = int(strong["within_pairs"])
    out = {}
    for name, row in methods.items():
        if name == "WrongAvg":
            continue
        correct = base + int(row["fixed"]) - int(row["broken"])
        if (int(row["n"]) != n or correct != n - int(row["fp"]) - int(row["fn"])
                or row["auc"]["pairs"] != pairs or row["within_pairs"] != within):
            raise ValueError("inconsistent paired counts")
        out[name] = (
            Fraction(100 * correct, n),
            Fraction(50 * int(row["auc"]["wins2"]), pairs) if pairs else np.nan,
            Fraction(50 * int(row["within_wins2"]), within) if within else np.nan,
        )
    out["WrongAvg"] = tuple((a+b)/2 for a, b in zip(out["Wrong1"], out["Wrong2"]))
    return out


def linear_limits(samples, divisor):
    """Linear 2.5% and 97.5% quantiles of integer totals, along the last axis."""
    ranks = [divmod((samples.shape[-1]-1)*p, 40) for p in (1, 39)]
    sample = np.partition(samples, [j for i, _ in ranks for j in (i, i+1)], axis=-1)
    # Convert each order statistic before multiplication, even on the int64 path.
    return [[Fraction((40-r)*int(row[i]) + r*int(row[i+1]), 40*divisor)
             for i, r in ranks] for row in sample]


class Bootstrap:
    """Share exact denominators across directions before summing checkpoint draws."""

    def __init__(self, differences, draws, sources):
        # differences[direction, seed, comparison] is in percentage points.
        # Missing rows cannot enter a complete layer. Mask them again at output.
        denom = lcm(*(v.denominator for v in differences.flat if isinstance(v, Fraction)))
        self.denom = denom
        # A difference is bounded by 100 pp. Includes all three draws in all directions.
        dtype = np.int64 if 100 * denom * differences.shape[0] * 3 <= np.iinfo(np.int64).max else object
        numerators = np.array([v.numerator * (denom // v.denominator)
                               if isinstance(v, Fraction) else 0 for v in differences.flat],
                              dtype=dtype).reshape(differences.shape)
        self.sums = np.stack([numerators[i, draws[s]].sum(axis=1).T for i, s in enumerate(sources)])

    def limits(self, indices):
        totals = self.sums[indices].sum(axis=0)
        return linear_limits(totals, self.denom * 3 * len(indices))


def exact(row, field):
    """Rehydrate the rational evidence, checking the published numeric value."""
    value = row[field]
    if value is None:
        return None
    if field == "ci":
        result = [Fraction(v) for v in row["exact_ci"]]
        if list(map(float, result)) != value:
            raise ValueError("inconsistent interval")
        return result
    result = Fraction(row["exact_"+field])
    if float(result) != value:
        raise ValueError("inconsistent percentage difference")
    return result
