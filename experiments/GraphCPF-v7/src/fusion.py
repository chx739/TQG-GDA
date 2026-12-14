"""Blind same-unit fusion and consistency checks, shared with both CPU audits."""

from scipy.special import expit
from common import P, OLD, ARMS, np, stats, ratio, require, unit, error
from geometry import source_key
from branch import state_key


def fuse_key(k):
    return k.replace("R/", "Fuse/", 1) if k.startswith("R/") else k[:-1] + "Fuse"


RKEYS = {k for k in P["keys"] if k.startswith("R/") or k.endswith("/R")}


def check_r(row, i, s, t, ids, weights):
    n = len(ids[t])
    require((row["unit"], row["source_ids"], row["ids"]) == (unit(i, s, t), ids[s], ids[t]))
    require(row["weights"] == {k: weights[k] for k in (state_key(i, s, a, t) for a in ARMS)})
    require(set(row["margin"]) == RKEYS and len(RKEYS) == 10)
    require(len(row["rho"]) == len(row["sizes"]) == n)
    for size, rho in zip(row["sizes"], row["rho"]):
        require(
            type(size) == int
            and size >= 0
            and ((size == 0 and rho is None) or (size > 0 and 0 <= rho <= 1))
        )
    for v in row["margin"].values():
        require(np.shape(v) == (n,) and np.isfinite(v).all())


def combine(row, old, i, s, t):
    n = len(row["ids"])
    require(
        [
            old[k]
            for k in (
                "width",
                "seed",
                "source",
                "target",
                "ids",
                "source_ids",
                "source_model_sha256",
                "source_ready_sha256",
            )
        ]
        == [64, i, s, t, row["ids"], row["source_ids"], P["assets"][source_key(i, s)], P["source_barrier"]],
        "historical identity",
    )
    prob = {k: np.asarray(old["prob"][k], float) for k in OLD}
    c = prob["C"]
    mc = np.asarray(old["margin"]["C"], float)
    require(mc.shape == (n,) and np.isfinite(mc).all())
    report = {}
    mismatches = {}

    def iqr(x):
        return float(np.diff(np.quantile(x, [0.25, 0.75]))[0])

    for k, v in row["margin"].items():
        m = np.asarray(v, float)
        p = prob[k] = expit(m)
        f = prob[fuse_key(k)] = (p + c) / 2
        disagree = (p > 0.5) != (c > 0.5)
        bad = np.flatnonzero((f > 0.5) != (mc + m > 0))
        mismatches[k] = [
            dict(
                id=row["ids"][j],
                margin_sum=float(mc[j] + m[j]),
                probability=float(f[j]),
                cause=(
                    "saturation"
                    if p[j] in (0, 1) or c[j] in (0, 1)
                    else "probability precision" if c[j] != expit(mc[j]) else "rounding"
                ),
            )
            for j in bad
        ]
        report[k] = dict(
            sign_disagreement=stats((mc > 0) != (m > 0)),
            median_ratio=ratio(np.median(abs(m)), np.median(abs(mc))),
            iqr_C=iqr(mc),
            iqr_R=iqr(m),
            disagree=stats(disagree),
            follow_R=stats(((f > 0.5) == (p > 0.5))[disagree]),
            flips=stats((f > 0.5) != (c > 0.5)),
            mismatch=len(bad),
            saturated=int(((p == 0) | (p == 1)).sum()),
        )
    require(len(prob) == len(P["keys"]) == 27 and set(prob) == set(P["keys"]))
    for k, v in prob.items():
        require(v.shape == (n,) and np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all(), k)
    report["C_saturated"] = int(((c == 0) | (c == 1)).sum())
    for k in ("Swap/Source32/01/R", "Swap/Source32/10/R", "R/Full"):
        error(prob[fuse_key(k)] - prob["Fuse/Source32"], (prob[k] - prob["R/Source32"]) / 2)
    return dict(
        **{k: v for k, v in row.items() if k != "margin"},
        margin={**row["margin"], "C": mc.tolist()},
        prob={k: v.tolist() for k, v in prob.items()},
        fusion=report,
        boundaries=mismatches
    )
