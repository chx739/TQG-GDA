"""Serial/parallel parity on the same device, with real training paths."""

import pytest
from bench12 import *
from functools import partial


def test_policy(monkeypatch):
    monkeypatch.delenv("V12_SHARED_GPUS", raising=False)
    assert select({1: 95, 2: 100}) == 1 and select({1: 94, 2: 100}) == 2
    assert safe(80, 100) and not safe(81, 100)
    with pytest.raises(ValueError):
        gpu_gate([], [])
    with pytest.raises(ValueError):
        gpu_gate([row + ["0", "24576", "0"] for row in P["devices"]], P["devices"][cards()[0]][2])


def test_shared_opt_in(monkeypatch):
    monkeypatch.setenv("V12_GPUS", "0,1,2,3")
    monkeypatch.delenv("V12_SHARED_GPUS", raising=False)
    rows = [r + ["1800", "24576", "47"] for r in P["devices"]]
    active = {rows[2][2]}
    with pytest.raises(ValueError, match="busy"):
        gpu_gate(rows, active)
    with pytest.raises(ResidualUtilization):
        gpu_gate([r + ["10", "24576", "1"] for r in P["devices"]], set())
    monkeypatch.setenv("V12_SHARED_GPUS", "1")
    assert gpu_gate(rows, active, expected_mib=8192) == [r[2] for r in rows]
    with pytest.raises(MemoryBudget):
        gpu_gate(rows, active, expected_mib=17861)
    assert gpu_gate(rows, active, expected_mib=17860)
    for cols in ("0", "0,1", "3,2,1,0"):
        monkeypatch.setenv("V12_GPUS", cols)
        with pytest.raises(ValueError, match="explicit"):
            gpu_gate(rows, active)
    monkeypatch.setenv("V12_GPUS", "0,1,2,3")
    monkeypatch.setenv("V12_SHARED_GPUS", "yes")
    with pytest.raises(ValueError, match="flag"):
        gpu_gate(rows, active)


def test_shared_query_fails_closed(monkeypatch):
    monkeypatch.setenv("V12_GPUS", "0,1,2,3")
    monkeypatch.setenv("V12_SHARED_GPUS", "1")
    for idx, val in [(1, "bad"), (2, "unknown"), (4, "N/A"), (5, "0"), (6, "101")]:
        rows = [r + ["1800", "24576", "47"] for r in P["devices"]]
        rows[3][idx] = val
        with pytest.raises(ValueError):
            gpu_gate(rows, set())
    uuid = P["devices"][0][2]
    for entry in [
        ["GPU-unknown", "88", "12"],
        [uuid, "?", "1"],
        [uuid, "1", "N/A"],
        [uuid, "0", "1"],
        [],
    ]:
        with pytest.raises(ValueError):
            process_rows([entry])


def test_shared_memory_estimate():
    # Entire-board memory already includes the other jobs.
    row = dict(
        cards=[dict(peak_mib=14000, job_worker_peak_mib=800, processes=[dict(reserved=128 * 2**20)])]
    )
    assert worker_mib(row) == 1056
    row["cards"][0]["peak_mib"] = 18000
    assert worker_mib(row) == 1056


def trial(tmp, device):
    import source12 as src
    import transfer12 as tr

    guard([], DENY, [tmp], device == "cuda")
    g = inp.fixture(C, 0)
    y = np.arange(32) % 2
    b = src.prepare(C, g, y, 0)
    a = src.labels(b, g)
    state = src.fit(C, g, y, 0, 0, device, epochs=2)
    p, x = src.predict(C, state, g)
    adjust = tr.benchmark(C, g, 0, 0, a - p[:, None], b["W"], src.vS(b, g), b["continuous"], device)
    adjust.step()
    adjust.step()
    frozen = adjust.finish()
    return fingerprint((state, p, x, b["B"], b["W"], b["w_star"], frozen))


def test_bitwise(tmp_path):
    import torch._dynamo
    import source12, transfer12

    setup()
    device = os.environ["GRAPHCPF_DEVICE"]
    # The real-size benchmark independently compares all six levels per ID and GPU.
    for n in (1, 2) if device == "cuda" else (1, 8):
        card = inventory(expected_mib=n * WORKER_MIB)[0] if device == "cuda" else None
        jobs = []
        for j in range(n):
            out = tmp_path / f"parallel-{n}-{j}"
            out.mkdir()
            jobs.append((str(j), card, partial(trial, out, device)))
        results = launch(jobs)
        if n == 1:
            reference = results[0]
        assert results == [reference] * n
