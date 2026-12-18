"""Check the public registration path and deferred history without reading scores."""
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_preblind_registration_never_opens_unit_metrics():
    # Exercise the real plans and unchanged public dispatcher in a child so the
    # audit hook cannot affect later tests. Fail before the attempted open.
    code = """
import os, runpy, sys
from pathlib import Path
root = Path.cwd()
def guard(event, args):
    if event == 'open' and not isinstance(args[0], int):
        if Path(os.fsdecode(args[0])).name == 'results_units.json':
            raise AssertionError('premature score read')
sys.addaudithook(guard)
entry = root.parents[1] / 'scripts/experiment.py'
sys.argv = [str(entry), root.name, 'check', '--all']
runpy.run_path(str(entry), run_name='__main__')
runpy.run_path('scripts/check_design.py', run_name='__main__')
from runtime13 import pins
import json
paths = sorted(root.glob('datasets/*/plan.json'))
assert len(paths) == 3
for p in paths:
    pins(json.loads(p.read_bytes()))
"""
    subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)


@pytest.mark.parametrize("name", ["NCI1", "PROTEINS", "Mutagenicity"])
def test_reject_misregistered_score_evidence(name):
    check = runpy.run_path(str(ROOT / "scripts/check_design.py"))["check_score_registration"]
    cfg = json.loads((ROOT / "datasets" / name / "plan.json").read_bytes())
    check(cfg)
    key = cfg["tracks"]["U"]["historical"]["score_only"]
    deferred = cfg["score_only_pins"]
    with pytest.raises(ValueError, match="roster"):
        check(dict(cfg, pins={**cfg["pins"], key: deferred[key]}))
    with pytest.raises(ValueError, match="roster"):
        check(dict(cfg, score_only_pins={key: deferred[key]}))
    with pytest.raises(ValueError, match="digest"):
        check(dict(cfg, score_only_pins={**deferred, key: "invalid"}))
    cfg["tracks"]["S"]["historical"]["score_only"] = key
    with pytest.raises(ValueError, match="identity"):
        check(cfg)
