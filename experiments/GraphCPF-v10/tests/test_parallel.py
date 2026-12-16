"""One card, identical graph order and seeds, independent worker processes."""

import pytest
from flow10 import *


def test_seed_concurrency_and_target_label_permutation(tmp_path, monkeypatch):
    lock = sha(encode(snapshot()))
    print(env(), lock)
    first = cards()[0]
    baseline = None
    for n in (3, 2, 1):
        f = Flow(create(tmp_path / f"jobs{n}") / "d", lock, True, True)
        f.prepare_all(perturb=1 if n == 1 else None)
        # All twelve real source computations must precede any target worker.
        monkeypatch.setenv("V10_JOBS", str(n))
        f.phase(True)
        for j in range(0, 3, n):
            f.batch([(i, 0, 1) for i in I[j : j + n]])
        for i in I:
            for t in (None, 1):
                assert f.times[prefix(i, 0, t)]["card"] == P["devices"][first][2]
        if baseline is None:
            baseline = f
            continue
        assert (f.prepared[1] != baseline.prepared[1]) == (n == 1)
        assert f.prepared[0] == baseline.prepared[0]
        for i in I:
            for k in (prefix(i, 0) + "/diag", prefix(i, 0, 1) + "/diag", prefix(i, 0, 1) + "/pred"):
                assert get(f.work / k) == get(baseline.work / k), k
        print("bitwise equal", n, 3, ID, "seeds=3 arms=38 target_flip", n == 1, flush=True)
