"""Summarize frozen probes, without treating reused source fits as new observations."""

from collections import defaultdict
import numpy as np
from stats11 import DIRECTIONS, INDEX, require


def avg(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def rank(x):
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    return (n.cumsum() - (n - 1) / 2)[inv]


def spearman(x, y, omit=None):
    pairs = [
        (a, b) for (s, _), a, b in zip(DIRECTIONS, x, y) if s != omit and a is not None and b is not None
    ]
    if len(pairs) < 2:
        return dict(n=len(pairs), rho=None, reason="insufficient")
    a, b = map(rank, zip(*pairs))
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return dict(n=len(pairs), rho=None, reason="constant")
    return dict(n=len(pairs), rho=float(np.corrcoef(a, b)[0, 1]), reason=None)


def continuous(v):
    return v["mean"] if isinstance(v, dict) else v


def summarize_samples(samples):
    result = {}
    for key in (
        "log_mean",
        "log_rms",
        "raw_mean",
        "raw_rms",
        "operator_strength",
        "alpha",
        "identity",
        "donors",
    ):
        result[key] = avg(continuous(x["gain"][key]) for x in samples)
    for key in ("eta", "eta_B", "negative", "hidden", "E0"):
        result[key] = avg(continuous(layer[key]) for x in samples for layer in x["layers"])
    for key in ("readout", "margin_delta", "margin_abs", "flip"):
        result[key] = avg(continuous(x[key]) for x in samples)
    for part in ("all", "encoder", "head"):
        for key in ("cosine", "difference", "native", "replay", "combined"):
            result[part + "_" + key] = avg(x["gradient"][part][key] for x in samples)
    for key in ("bce_native", "bce_replay", "identity", "batch"):
        result["gradient_" + key] = avg(x["gradient"].get(key) for x in samples)
    return result


def probe_features(samples):
    fields = (
        "eta_target",
        "eta_source",
        "difference",
        "cosine",
        "eta_mean",
        "eta_random",
        "target_minus_mean",
        "target_minus_random",
    )
    return {
        "same_" + key: avg(continuous(l.get(key)) for x in samples for l in x["layers"])
        for key in fields
    }


def clipping(records, key):
    counts = {
        k: sum(int(r[k]) for r in records)
        for k in (
            "clip_lower",
            "clip_upper",
            "clip_denominator",
            "clip_graphs",
            "eligible_graphs",
            "graphs",
        )
    }
    lo, hi, d, g, eligible, total = counts.values()
    require(min(counts.values()) >= 0 and lo + hi <= d and g <= eligible <= total, "clip denominator")
    require(key.endswith(("_K2", "_K4")) or lo + hi + g == 0, "default clipping")
    return dict(
        **counts,
        lower_rate=lo / d if d else None,
        upper_rate=hi / d if d else None,
        graph_rate=g / total if total else None,
        eligible_graph_rate=g / eligible if eligible else None,
    )


def diagnostic_summary(cfg, units, diagnostics, rows, metric):
    epochs = [1, 2] if diagnostics["smoke"] else [1, 20, 50, 100]
    refs = diagnostics.get("refs", {})

    def resolve(x):
        return refs[x] if isinstance(x, str) else x

    tracks = cfg["tracks"]
    domains = diagnostics.get("domains", [])
    init = {}
    for key in sorted(diagnostics.get("pretraining", [])):
        d = resolve(key)
        require(d["key"] == "Init", "pretraining key")
        init[key] = dict(
            initial=d["initial_sha256"],
            final=d["final_sha256"],
            steps=d["steps"],
            bce=[e["bce_native"] for e in d["epochs"]],
        )
    replay = sorted(diagnostics.get("replay", []), key=lambda r: (r["source"], r["target"], r["seed"]))
    if not diagnostics["smoke"]:
        require(
            len(domains) == 4 and len(init) == 12 and all(len(x["bce"]) == 200 for x in init.values()),
            "missing spectral or initial diagnostics",
        )
        if cfg["batch"] == "A":
            require(
                [(r["source"], r["target"], r["seed"]) for r in replay] == INDEX
                and all(0 <= r["max_abs"] < 1e-6 and 0 <= r["r0_max_abs"] < 1e-6 for r in replay),
                "historical replay evidence",
            )

    keys = [k for k in cfg["keys"] if "Wrong" not in k and not k.endswith("Init")]
    fits = defaultdict(dict)
    features = defaultdict(list)
    probes = defaultdict(list)
    for u, row in zip(units, rows):
        s, t, seed = [u[k] for k in ("source", "target", "seed")]
        arms = {k: resolve(u["arms"][k]) for k in keys}
        if len(tracks) == 2:
            for key in ("Native", "Source", "Target", "Mean", "Random"):

                def schedule(name):
                    return [(e["steps"], e["lr_first"], e["lr_last"]) for e in arms[name]["epochs"]]

                require(schedule(key) == schedule("Strong_" + key), "cross-track learning rate")
        for k, arm in arms.items():
            track = "Strong" if k.startswith("Strong_") else "Main"
            require(
                arm["track"] == track
                and arm["key"] == k
                and len(arm["epochs"]) == epochs[-1]
                and [x["epoch"] for x in arm["samples"]] == epochs,
                "arm diagnostics",
            )
            identity = (s, seed, None if "Source" in k or "Native" in k else t)
            if identity in fits[k]:
                require(fits[k][identity] == arm, "inconsistent reused fit")
            fits[k][identity] = arm
        for track in tracks:
            p = "" if track == "Main" else "Strong_"
            probe = resolve(u["probes"][track])
            ks = [1, 2, 4] if track == "Main" and cfg["batch"] == "A" else [1]
            require(
                probe["track"] == track
                and sorted((x["epoch"], x["kappa"]) for x in probe["samples"])
                == [(e, k) for e in epochs for k in ks],
                "probe coverage",
            )
            for x in probe["samples"]:
                probes[track, str(x["kappa"]), str(x["epoch"])].append(x)
            vals = summarize_samples(arms[p + "Target"]["samples"])
            vals.update(probe_features([x for x in probe["samples"] if x["kappa"] == 1]))
            for b in ("Mean", "Random"):
                other = summarize_samples(arms[p + b]["samples"])["eta"]
                vals["eta_minus_" + b] = None if None in (vals["eta"], other) else vals["eta"] - other
            m = row["metrics"]
            for q, b in (("Q1", "Native"), ("Q2", "Source")):
                vals[q] = (
                    None
                    if m[p + "Target"][metric] is None
                    else m[p + "Target"][metric] - m[p + b][metric]
                )
            features[track].append(vals)
    associations = {}
    for track, data in features.items():
        vectors = {k: [avg(r[k] for r in data[j : j + 3]) for j in range(0, 36, 3)] for k in data[0]}
        associations[track] = dict(
            directions={
                f"{s}->{t}": {k: v[i] for k, v in vectors.items()} for i, (s, t) in enumerate(DIRECTIONS)
            },
            correlations={
                k: {
                    q: dict(
                        full=spearman(x, vectors[q]),
                        omit_source=[spearman(x, vectors[q], s) for s in range(4)],
                    )
                    for q in ("Q1", "Q2")
                }
                for k, x in vectors.items()
                if k not in ("Q1", "Q2")
            },
        )
    summary = {}
    for k, group in fits.items():
        arms = list(group.values())
        windows = {"full": clipping([a["overall"] for a in arms], k)}
        samples = {}
        for i, e in enumerate(epochs):
            values = [a["samples"][i] for a in arms]
            samples[str(e)] = summarize_samples(values)
            windows[str(e)] = clipping([x["gain"] for x in values], k)
        trajectory = []
        for step in zip(*(a["epochs"] for a in arms), strict=True):
            trajectory.append(
                {
                    field: avg(r[field] for r in step)
                    for field in ("bce_native", "bce_replay", "lr_first", "lr_last", "steps")
                }
            )
        summary[k] = dict(
            fits=len(arms),
            samples=samples,
            clip=windows,
            trajectory=trajectory,
            total_steps=sum(a["steps"] for a in arms),
            drift=avg(continuous(a["drift"]) for a in arms),
        )
    return dict(
        arms=summary,
        associations=associations,
        domains=domains,
        pretraining=init,
        replay=replay,
        probes={"/".join(k): probe_features(v) for k, v in probes.items()},
        concurrency=diagnostics.get("concurrency"),
    )
