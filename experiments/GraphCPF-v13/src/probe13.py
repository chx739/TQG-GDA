"""Deployment timings for resident CPU models. No diagnostic grid in timed calls."""

from time import perf_counter
import numpy as np
from policy13 import Probes, Replay, _run, _selected, _static, deploy, preload


_ARMS = ("E4", "Full", "Tuned", "E28", "E36")


def _times(run, repeats, reference, arm):
    """CPU operations are synchronous. Validate every pass outside its timed region."""
    elapsed = []
    for _ in range(repeats + 1):
        begin = perf_counter()
        actual = run()
        elapsed.append(perf_counter() - begin)
        if (
            actual.dtype != np.float64
            or reference.dtype != actual.dtype
            or reference.shape != actual.shape
            or reference.tobytes() != actual.tobytes()
        ):
            raise ArithmeticError("deployment differs from blind scores: " + arm)
    return elapsed[0], elapsed[1:]


def _hot(state, graphs, resident, selected, repeats, scores):
    """Secondary measurement with target features and member probabilities cached."""
    start = perf_counter()
    cache = Replay(
        state["cfg"], state["track"], resident[:4], graphs, extra=False, verify_zero=False
    )
    probes = Probes(cache)
    members = _static(state, graphs, resident, 36, cache.zero)
    hot = dict(build=perf_counter() - start)
    for arm in _ARMS:

        def run():
            if arm.startswith("E"):
                return members[:, : int(arm[1:])].copy().mean(1)
            key = _selected(selected) if arm == "Tuned" else arm
            return _run(probes, state["training"]["policies"], key)[0]

        _, hot[arm] = _times(run, repeats, scores[arm], arm)
    return hot


def benchmark(state, t, graphs, models, selected, repeats=5, *, scores, timing=None):
    """One cold-feature warmup and five uncached target passes per loaded arm.

    Model construction and loading from the verified in-memory checkpoints are
    separate from both the caller's file I/O and the deployment observations.
    """
    if repeats < 1:
        raise ValueError("missing deployment repetitions")
    loads, warmups, cold = {}, {}, {}
    for arm in _ARMS:
        begin = perf_counter()
        resident = preload(state, models, arm)
        loads[arm] = perf_counter() - begin

        def run():
            return deploy(state, t, graphs, resident, selected, arm)

        warmups[arm], cold[arm] = _times(run, repeats, scores[arm], arm)
        if arm == "E36":
            hot = _hot(state, graphs, resident, selected, repeats, scores)
        del resident
    if timing is not None:
        timing.update(deployment_load=loads, deployment_warmup=warmups, hot=hot)
    return cold


def window(cfg, plan, track, s, i, graphs, y, teachers, source4, *, nested=False, device="cpu"):
    from policy13 import prepare

    timing = {}
    state, candidate, _, _ = prepare(
        cfg,
        plan,
        track,
        s,
        i,
        graphs,
        y,
        teachers,
        source4,
        nested=nested,
        device=device,
        timing=timing,
    )
    if not state["available"]:
        raise ValueError("benchmark needs valid episodes")
    timing["numerics"] = state["training"]["numerics"]

    def run(steps=50, key="Full"):
        p = candidate(key, steps)
        return {k: p[k] for k in ("theta", "first", "last")}

    return run, timing
