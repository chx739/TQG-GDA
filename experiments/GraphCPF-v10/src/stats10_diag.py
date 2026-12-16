"""Read only whitelisted summary fields from the blind diagnostics."""

from statistics import fmean, median
from math import isfinite


PROBES = (
    "LinearInit",
    "LinearS25",
    "LinearS50",
    "LinearS100",
    "LinearS",
    "LinearT25",
    "LinearT50",
    "LinearT",
    "LinearSS",
)


def get(record, *path):
    for key in path:
        if isinstance(record, dict):
            record = record.get(key)
        elif isinstance(record, list) and isinstance(key, int) and key < len(record):
            record = record[key]
        else:
            return None
    return record


def numbers(records, *path):
    return [v for r in records if isinstance(v := get(r, *path), (int, float)) and isfinite(v)]


def avg(records, *path):
    values = numbers(records, *path)
    return fmean(values) if values else None


def diagnostics(rows, names):
    def collect(section, key, *path):
        for r in rows:
            for side in ("diagnostic", "source_diagnostic"):
                value = get(r, side, section, key, *path)
                if value is not None:
                    yield value
                    break

    recovery = {}
    for probe in PROBES:
        recovery[probe] = {}
        for domain in ("source", "target"):
            records = list(collect("recovery", probe, domain))
            recovery[probe][domain] = dict(
                valid=len(numbers(records, "loss")),
                **{k: avg(records, k) for k in ("loss", "accuracy", "mse")},
            )

    alignment = {}
    for arm in ("Full", "DualSource", "t25", "t50", "t200", "m15", "m50"):
        layers = []
        for layer in range(4):
            records = list(collect("alignment", arm, layer))
            layers.append(
                dict(
                    valid=len(numbers(records, "rank")),
                    rank=avg(records, "rank"),
                    orth_error=max(numbers(records, "orth_error"), default=None),
                    objective_error=max(numbers(records, "objective_error"), default=None),
                    **{
                        f"{d}_{k}": avg(records, d, k)
                        for d in ("source", "target")
                        for k in ("before", "after")
                    },
                )
            )
        alignment[arm] = layers

    gradient = {}
    for arm in ("Full", "DualSource", "NoAlign"):
        epochs = {}
        for series in collect("gradient", arm):
            for event in series if isinstance(series, list) else ():
                epoch = get(event, "epoch")
                if isinstance(epoch, int):
                    epochs.setdefault(epoch, []).append(event)
        gradient[arm] = []
        for epoch, events in sorted(epochs.items()):
            groups = {}
            for level in ("all", "L1", "L2", "L3"):
                records = [get(e, "groups", level) for e in events]
                cos = numbers(records, "cosine")
                groups[level] = dict(
                    norms=[avg(records, "norms", i) for i in range(2)],
                    cosine_median=median(cos) if cos else None,
                    negative_pct=100 * sum(x < 0 for x in cos) / len(cos) if cos else None,
                    valid=len(cos),
                )
            gradient[arm].append(
                dict(
                    epoch=epoch,
                    groups=groups,
                    ce=[avg(events, "ce", i) for i in range(2)],
                    margin_gap=avg(events, "margin_gap"),
                    residual_ratio=[
                        [avg(events, "residual_ratio", i, j) for j in range(3)] for i in range(2)
                    ],
                )
            )
    fits = {}
    for arm in names:
        if arm in PROBES or arm == "PostTransfer":
            continue
        records = list(collect("fits", arm))
        fits[arm] = {
            k: avg(records, k) for k in ("steps", "parameters", "deployment_parameters", "loss")
        }
    return dict(recovery=recovery, alignment=alignment, gradient=gradient, fits=fits)
