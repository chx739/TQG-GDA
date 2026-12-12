import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from calibration import probe, invariance, em
from report import render


def inputs():
    rng = np.random.default_rng(7)
    y = np.arange(200) % 2
    return rng.normal(y * 2 - 1), rng.normal(0.5, 1, 150), y, np.arange(100), 0.6


def test_invariance():
    invariance(inputs(), np.arange(150) % 2)


def test_em_stationary():
    assert em(np.zeros(50), 0.5) == 0.5


def test_fallback():
    _, x, y, n, r = inputs()
    out = probe(np.zeros(200), x, y, n, r)
    for k in ["H", "S", "NH", "NS"]:
        assert out[k] == (0.5, 0.0, 1.0)


def test_scales_and_ranks():
    args = inputs()
    out = probe(*args)
    for k in ["S", "NS", "Shift", "EM"]:
        assert out[k + "D"][1] == out[k][1] / 2
        assert out[k + "O"] == out[k]
        assert np.isclose(out[k + "Y"][1], 0.6 * out[k][1])
    for p, d, a in out.values():
        assert 0.0001 <= p <= 0.9999 and a > 0
        assert np.array_equal(np.argsort(args[1]), np.argsort(a * args[1] + d))


def test_snapshot():
    for name, content in render().items():
        assert (
            Path(__file__).resolve().parents[1] / "reports" / name
        ).read_text() == content
