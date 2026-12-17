"""Canonical job graph, including per-row Native reuse and donor routing."""

from runtime11 import C, D, I, KEYS, require
from itertools import product

STAGES = ("main_init", "source_continue", "blind_continue")


def track(k):
    return "Strong" if k.startswith("Strong_") else "Main"


def init(k):
    return "Strong_Init" if track(k) == "Strong" else "Init"


def arm(k):
    return k.removeprefix("Strong_").split("_")[0]


def stage(k):
    return {"Init": 0, "Native": 1, "Source": 1, "Target": 2, "Mean": 2, "Random": 2}[arm(k)]


def job(s, i, k, t=None):
    return f"fit-{s}-{i}-{k}" + ("" if t is None else f"-{t}")


def route(s, t, i, k):
    require(s != t and s in D and t in D and i in I and k in C["keys"])
    if arm(k) in ("Wrong1", "Wrong2"):
        donor = sorted(set(D) - {s, t})[int(k[-1]) - 1]
        return job(s, i, k[:-6] + "Target", donor)
    return job(s, i, k, t if stage(k) == 2 else None)


def tasks(s, n):
    keys = [k for k in C["keys"] if "Wrong" not in k and stage(k) == n]
    return [(s, i, k, t) for t, k, i in product([x for x in D if x != s] if n == 2 else [None], keys, I)]


def units():
    return [(s, t, i, h) for i, s, t in KEYS for h in C["tracks"]]


def outputs(s, t, i, h):
    return {k: route(s, t, i, k) for k in C["keys"] if track(k) == h}


def expected(source=False):
    names = {f"{prefix}-{s}" for prefix in ("graph", "src") for s in D}
    for s in D:
        for n in range(2 if source else 3):
            for args in tasks(s, n):
                name = job(*args)
                names.update([name, "diag-" + name])
    if not source:
        names.update(f"donor-{s}" for s in D)
        names.update(f"{p}-{s}-{t}-{i}-{h}" for s, t, i, h in units() for p in ("pred", "probe"))
    return names


def check_schedule(arms, probes):
    baseline = arms["Target"]["epochs"]

    def column(d, key):
        return [e[key + "_sha256"] for e in d["epochs"]]

    for k, d in arms.items():
        for field in ("order", "alpha"):
            require(
                column(d, field) == column(arms["Target"], field) and all(column(d, field)), k + field
            )
        if arm(k) != "Native":
            donor = "Source" if arm(k) == "Source" else "Target"
            require(column(d, "donor") == column(arms[donor], "donor") and all(column(d, "donor")), k)
        if arm(k) == "Random":
            require(column(d, "sign") == column(arms["Random"], "sign") and all(column(d, "sign")), k)
    for h, p in probes.items():
        require(p["track"] == h and p["samples"])
        for sample in p["samples"]:
            j = sample["epoch"] - 1
            require(0 <= j < len(baseline))
            for a, b, key in [
                ("order", "order", "Target"),
                ("alpha", "alpha", "Target"),
                ("source", "donor", "Source"),
                ("target", "donor", "Target"),
                ("sign", "sign", "Random"),
            ]:
                require(sample[a + "_sha256"] == column(arms[key], b)[j], a)
