import pytest
import contextlib
import runpy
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


@pytest.mark.parametrize("cuda", [False, True], ids=["cpu", "cuda"])
def test_closure(tmp_path, cuda, monkeypatch):
    lock = sha(encode(snapshot()))
    print(env(), lock)
    f = Flow(tmp_path / "d", lock, True, cuda)
    log = tmp_path / "run.log"
    with contextlib.redirect_stdout(io.StringIO()) as handle:
        blind = f.run()
    publish(log, handle.getvalue().encode())
    print(handle.getvalue(), end="")
    assert len(f.payload()) == len(read(f.repo / "results_units.json")) == 36
    assert read(f.repo / "diagnostic_manifest.json")["predictions"] == COUNT
    assert len(read(f.repo / "paired_units.json")) == 36
    assert all(f.shard(s).stat().st_mode & 0o777 == 0o600 for s in D)
    # Repeat a source trained on the second card on the first card alone.
    trial = Flow(create(tmp_path / "serial") / "d", lock, True, cuda)
    trial.setup(perturb=2)
    assert get(f.raw) != get(trial.raw)
    trial.files.update(one("extract", lambda: trial.sanitize(1)))
    trial.prepared = [one("prep", lambda: trial.prepare(s)) for s in D]
    assert trial.prepared[2] != f.prepared[2]
    monkeypatch.setenv("BACKBONE_GPUS", str(cards()[0]))
    (result,) = batches("serial", trial.compute, [(1, None)], cuda)
    trial.files.update(result["files"])
    for i in I:
        k = f"src1/{i}.state"
        assert trial.files[k] == f.files[k]
    # Use the audited, identical source states under the original barrier.
    trial.chain = {"source": f.chain["source"]}
    result = one("flip", lambda: trial.compute((1, 2)))
    for i in I:
        k = f"pair12/{i}.pred"
        assert result["files"][k] == f.files[k]
    print("serial and target flip bitwise equal", ID, COUNT)
    reject_before_labels(f, "0" * 64, False)
    for path in [
        f.receipt / "prepare",
        f.receipt / "score",
        f.work / "src0/0.state",
        f.work / "pair01/0.pred",
        f.repo / "REPORT.md",
        f.repo / "blind_manifest.json",
        f.graph(2),
    ]:
        before = get(path)
        try:
            path.write_bytes(before + b"!")
            reject_before_labels(f, blind, True)
        finally:
            path.write_bytes(before)
    for ids in (list(reversed(f.ids[1])), f.ids[2]):
        original = f.ids[1]
        f.ids[1] = ids
        reject_before_labels(f, blind, False)
        f.ids[1] = original
    f.archive(blind, log)
    public_archive(f, blind, log)
    Flow(tmp_path / "d", lock, True, cuda).verify(blind)


def public_archive(f, blind, log):
    api = runpy.run_path(str(ENTRY))
    record = read(f.repo / "archive.json")
    api["check_archive"](ROOT, C, record)
    # Reproduce the old out-of-tree snapshot failure even when its digest matches.
    bad = create(log.parent / "bad_snapshot")
    doc = read(f.repo / "blind_manifest.json", blind)
    code = doc["run"]["snapshot"]
    code["../../scripts/experiment.py"] = PUBLIC[ENTRY]
    wrong = publish(bad / "blind_manifest.json", encode(doc))
    shutil.copyfile(f.repo / "diagnostic_manifest.json", bad / "diagnostic_manifest.json")
    invalid = dict(
        record, reports=str(bad.relative_to(ROOT)), blind_sha256=wrong, snapshot=sha(encode(code))
    )
    with pytest.raises(ValueError, match="invalid path: ../../scripts/experiment.py"):
        api["check_archive"](ROOT, C, invalid)

    # Only the synthetic archive pointer is mounted over reports. All paths
    # referenced by the record still resolve inside this test's private results.
    with tempfile.TemporaryDirectory(dir="/tmp") as temp:
        out = Path(temp)
        pointer = out / "reports" / ID
        pointer.mkdir(parents=True)
        shutil.copyfile(f.repo / "archive.json", pointer / "archive.json")
        receipt = out / "receipts"
        shutil.copytree(f.receipt, receipt)
        review = out / "review.json"
        lock = dict(digest_dir=str(receipt), snapshot=f.lock, blind_sha256=blind)
        publish(review, encode({ID: lock}))
        prefix = [
            "bwrap",
            "--dev-bind",
            "/",
            "/",
            "--ro-bind",
            str(pointer.parent),
            str(ROOT / "reports"),
        ]
        select = ["--dataset", ID]
        check = ["bash", "scripts/run.sh", "check", *select]
        verify = ["verify", *select, "--review", str(review)]
        fixture = [sys.executable, "-B", "tests/archive_fixture.py", ROOT.name, *verify]

        def run(cmd, error=None):
            result = subprocess.run(prefix + cmd, cwd=ROOT, capture_output=True, text=True)
            assert f"{ID} Edge Shift sealed" in result.stdout, result.stderr
            if error is None:
                assert result.returncode == 0, result.stderr
                print(result.stdout, end="")
            else:
                assert result.returncode != 0 and error in result.stderr, result.stderr
                assert "rescored=True" not in result.stdout

        run(check)
        run(fixture)
        review.write_bytes(encode({ID: dict(lock, blind_sha256="0" * 64)}))
        run(["bash", "scripts/run.sh", *verify], "wrong blind digest or snapshot")
        review.write_bytes(encode({ID: lock}))
        (receipt / "score").write_bytes(b"invalid")
        run(fixture, "ValueError: invalid input")
        # Preserve the original synthetic log. A second record with a matching
        # log digest must still fail on duplicate public milestones.
        bad = log.with_name("duplicate.log")
        rel = str(bad.relative_to(ROOT))
        h = publish(bad, get(log) + f"BLIND FREEZE {blind}\n".encode())
        changed = dict(record, log=rel, files={**record["files"], rel: h})
        (pointer / "archive.json").write_bytes(encode(changed))
        run(check, "duplicate milestones")
        run(["bash", "scripts/run.sh", *verify], "duplicate milestones")
        print("PUBLIC ARCHIVE check and synthetic verify PASS", ID, COUNT)
