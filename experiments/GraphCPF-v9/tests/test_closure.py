import pytest
import flow
from flow import *


def reject_before_labels(f, blind, verify):
    def forbidden(*args):
        raise AssertionError("opened evaluation classes")

    def child():
        flow.records = forbidden
        try:
            f.score(blind, verify)
        except ValueError:
            return True
        raise AssertionError("accepted tampering")

    assert one("refusal", child)


def sample(f, base, source, target, perturb):
    # Replay one source serially with an unrelated or target class permutation.
    trial = Flow(base / "d", f.lock, True, f.cuda)
    trial.setup(perturb)
    trial.files.update(one("extract", lambda: trial.sanitize(source)))
    trial.prepared = [one("prep", lambda: trial.prepare(s)) for s in D]
    for t in (None, target, (target + 1) % 4):
        card = inventory()[source % len(cards())] if f.cuda else None
        (r,) = launch([("serial", card, lambda: trial.compute((source, t)))])
        trial.files.update(r["files"])
        for k, h in r["files"].items():
            assert f.files[k] == h, k


@pytest.mark.parametrize("cuda", [False, True], ids=["cpu", "cuda"])
def test_closure(tmp_path, cuda):
    lock = sha(encode(snapshot()))
    f = Flow(tmp_path / "d", lock, True, cuda)
    blind = f.run()
    assert len(f.payload()) == 36
    assert len(read(f.repo / "results_units.json")) == 36
    assert read(f.repo / "diagnostic_manifest.json")["predictions"] == 432
    if cuda:
        sample(f, create(tmp_path / "serial"), 0, 1, 1)
    else:
        for s in D:
            sample(f, create(tmp_path / f"serial{s}"), s, (s + 1) % 4, (s + 1) % 4)
    reject_before_labels(f, "0" * 64, False)
    for path in (
        f.receipt / "prepare",
        f.receipt / "score",
        f.work / "src0/0.state",
        f.work / "pair01/0.state",
        f.work / "merged" / (unit(0, 0, 1) + ".pred"),
        f.repo / "REPORT.md",
    ):
        before = get(path)
        try:
            path.write_bytes(before + b"!")
            reject_before_labels(f, blind, True)
        finally:
            path.write_bytes(before)
