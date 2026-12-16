import pytest
import runpy
import flow10
from flow10 import *


def reject_before_labels(f, blind):
    def forbidden(*args):
        raise AssertionError("read evaluation records before validation")

    def child():
        flow10.records = forbidden
        with pytest.raises(ValueError):
            f.score(blind, True)
        return True

    assert one("early refusal", child)


@pytest.mark.parametrize("cuda", [False, True], ids=["cpu", "cuda"])
def test_closure(tmp_path, cuda):
    lock = sha(encode(snapshot()))
    print(ID, env(), lock, "concurrency", concurrency() if cuda else 1, flush=True)
    f = Flow(tmp_path / "receipts", lock, True, cuda)
    log = tmp_path / "run.log"
    saved = os.dup(1)
    try:
        with log.open("xb") as target:
            os.dup2(target.fileno(), 1)
            blind = f.run()
            os.fsync(1)
    finally:
        os.dup2(saved, 1)
        os.close(saved)
        print(log.read_text(), end="", flush=True)
    f.archive(blind, log)
    # Reopen a private mirror through the unchanged public archive checker.
    for k in f.code:
        (tmp_path / k).parent.mkdir(exist_ok=True, parents=True)
        publish(tmp_path / k, get(ROOT / k))
    public = runpy.run_path(str(REPO / "scripts/experiment.py"))
    public["check_archive"](tmp_path, C, read(f.repo / "archive.json"))
    print("archive reopened", ID, cuda)
    agg = read(f.repo / "results_aggregate.json")
    assert len(agg["arms"]) == 38 and len(agg["pairs"]) == 45
    assert len(read(f.repo / "results_units.json")["units"]) == 36
    assert b"q_f64le_base64" not in get(f.repo / "diagnostic_summary.json")
    tasks = read(f.repo / "diagnostic_summary.json")["tasks"]
    assert len(tasks) == 48 and all(v["timings"] for v in tasks.values())
    assert read(f.repo / "diagnostic_summary.json")["probes"]["denied"] >= 5
    for path in (
        f.receipt / "prepare",
        f.receipt / "score",
        f.shard(2),
        f.graph(1),
        f.work / "src1-1/state",
        f.work / "pair12-2/pred",
        f.repo / "diagnostic_summary.json",
        f.repo / "blind_manifest.json",
        f.repo / "diagnostic_manifest.json",
        *(f.repo / k for k in SCORES),
    ):
        before = get(path)
        try:
            path.write_bytes(before + b"!")
            reject_before_labels(f, blind)
        finally:
            path.write_bytes(before)
    reject_before_labels(f, "0" * 64)
    print("fresh verification of reopened archive", ID, cuda)
    Flow(f.receipt, lock, True, cuda).verify(blind)
