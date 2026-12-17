import os, sys, subprocess
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from runtime11 import *


def test_kernel_roles(tmp_path):
    for item in ("source", "other", "history", "graph", "label"):
        (tmp_path / item).write_bytes(b"sentinel")
    code = """
from runtime11 import *
base=Path.cwd()
def run():
    return guard([base/"source"],[base/x for x in ("other","history","graph","label")])
assert one("deny",run)["denied"]==4
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )


def test_publish(tmp_path):
    p = tmp_path / "payload"
    h = publish(p, b"bound")
    with pytest.raises(FileExistsError):
        publish(p, b"different")
    assert get(p, h) == b"bound"
    with pytest.raises(ValueError):
        get(p, sha(b"other"))
    link = tmp_path / "alias"
    link.symlink_to(p)
    with pytest.raises(ValueError):
        get(link, h)
