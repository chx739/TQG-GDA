"""Exercise the unchanged public dispatcher with a synthetic-only Flow backend.

Only the test process substitutes the final command after public prepare has
validated the review. Production verify must never auto-detect synthetic mode.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def dispatch():
    sys.path.insert(0, str(ROOT.parents[1] / "scripts"))
    import experiment

    prepare = experiment.prepare

    def synthetic_command(root, plan, action, review):
        cmd = prepare(root, plan, action, review)
        assert root == ROOT and cmd[:3] == ["bash", str(ROOT / "scripts/pipeline.sh"), "verify"]
        return [sys.executable, "-B", __file__, *cmd[2:]]

    experiment.prepare = synthetic_command
    experiment.main()


def verify():
    sys.path.insert(0, str(ROOT / "src"))
    from flow import Flow, ID, read, setup

    parser = argparse.ArgumentParser()
    parser.add_argument("--digest-dir", type=Path, required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--blind-sha256", required=True)
    args = parser.parse_args(sys.argv[2:])
    setup()
    f = Flow(args.digest_dir, args.snapshot, synthetic=True, cuda=False)
    # The external directory holds only a copy of the synthetic receipts.
    # Locate the private test payload through its bound archive record.
    record = read(ROOT / "reports" / ID / "archive.json")
    f.repo = ROOT / record["reports"]
    assert f.repo.resolve() == f.repo and f.repo.is_relative_to(ROOT / "results")
    assert read(f.repo / "blind_manifest.json", args.blind_sha256)["run"]["synthetic"] is True
    f.work = f.repo.parent / "work"
    f.raw = f.repo.parent / "fixture.txt"
    f.verify(args.blind_sha256)


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify()
    else:
        dispatch()
