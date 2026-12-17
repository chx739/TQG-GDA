from pathlib import Path
import sys, subprocess, os
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bench11 import select, safe, mix, ROOT


def test_levels():
    assert safe(80, 100) and not safe(81, 100)
    assert select({1: 100, 2: 105}, [1, 2]) == 2
    assert select({1: 100, 2: 104.999}, [1, 2]) == 1
    assert select({1: 100, 2: 100, 3: 100, 4: 102, 6: 115, 8: 115}, [1, 2, 3, 4, 6, 8]) == 6
    assert select({1: 100, 2: 100, 3: 100, 4: 102, 6: 115, 8: 115}, [1, 2, 3]) == 1
    with pytest.raises(ValueError):
        select({}, [1])
    for n in range(3):
        assert sum(mix(n).values()) >= 50


def test_refill_tail_and_failure(tmp_path):
    code = """
from runtime11 import *
def worker(i):
    sleep((4-i)*0.015)
    return i
assert launch([(str(i),"",lambda i=i:worker(i)) for i in range(5)],3)==list(range(5))
try: launch([("bad",None,lambda:os._exit(4))])
except ValueError as e: assert "bad" in str(e)
else: raise AssertionError()
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
