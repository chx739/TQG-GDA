"""Private fixture repository exercises the unchanged public check and verify."""

import os
from pathlib import Path
import shutil
import subprocess
import pytest
from runtime13 import ROOT, REPO, read, digest, publish, encode, get, snapshot

DATASETS = read(ROOT / "configs/plan.json")["dataset_order"]


def fixture_repo(tmp, d):
    repo = tmp / "repository"
    root = repo / "experiments" / ROOT.name
    for k in snapshot(d):
        path = root / k
        path.parent.mkdir(parents=True, exist_ok=True)
        if k != f"datasets/{d}/plan.json":
            shutil.copyfile(ROOT / k, path)
    (repo / "scripts").mkdir()
    shutil.copyfile(REPO / "scripts/experiment.py", repo / "scripts/experiment.py")
    cfg = read(ROOT / f"datasets/{d}/plan.json")
    cfg.update(
        synthetic_fixture=True,
        status="ready",
        pins={"scripts/experiment.py": cfg["pins"]["scripts/experiment.py"]},
    )
    publish(root / f"datasets/{d}/plan.json", encode(cfg))
    return root


def closure(tmp, d, device, slots):
    root = fixture_repo(tmp, d)
    env = dict(os.environ, GRAPHCPF_DATASET=d)
    env.pop("GRAPHCPF_PLAN", None)

    def call(*args):
        return subprocess.check_output(["bash", *map(str, args)], cwd=root, env=env, text=True)

    lock = call("scripts/pipeline.sh", "lock").split()[1]
    receipt = tmp / "receipt"
    options = ["--snapshot", lock, "--digest-dir", receipt]
    call("scripts/pipeline.sh", "synthetic", *options, "--device", device, "--slots", *slots)
    reports = root / "reports" / d
    logs = root / "logs" / d
    h = digest(reports / "blind_manifest.json")
    review = tmp / "review.json"
    publish(review, encode({d: dict(blind_sha256=h, snapshot=lock, digest_dir=str(receipt))}))
    for k in ("unit_tests", "preflight", "benchmark"):
        publish(logs / (k + ".log"), b"synthetic archive fixture")
    publish(reports / "ANALYSIS.md", b"synthetic archive fixture")
    call("scripts/pipeline.sh", "archive", *options, "--blind-sha256", h)
    call("scripts/run.sh", "check", "--dataset", d)
    assert f"INDEPENDENT VERIFY {h} units=36 predictions=2520 rescored=True" in call(
        "scripts/run.sh", "verify", "--dataset", d, "--review", review
    )
    record = read(reports / "run_record.json")
    print(d, device, h, record["score"], record["verify"], record["total"])
    return root


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_closure(tmp_path, dataset, device):
    slots = tuple(map(int, os.environ.get("V13_SLOTS", "8,3,3").split(",")))
    root = closure(tmp_path, dataset, device, slots)
    reports = root / "reports" / dataset
    records = read(reports / "run_record.json")["records"]
    from receipts13 import expected

    for phase, source in (("source", True), ("blind", False)):
        evidence = records[f"coordinator_{phase}_phase"]
        assert evidence["allowed"] == 1 and evidence["denied_after"] == 1 + len(expected(source))
    for name, row in records.items():
        if not name.startswith("coordinator_"):
            assert row["isolated"] and row["landlock"]["denied"] > 0
            assert row["landlock"]["allowed"] == len(row["landlock"]["inputs"]) + 1
    for r in "U":

        def inputs(name):
            return set(records[name]["landlock"]["inputs"])

        assert inputs(f"blind{r}010") == {
            f"graphs{r}/1",
            f"controlfinal{r}00/inference",
            f"history{r}00/models",
            f"splitfinal{r}0/rules",
            f"lock{r}0/choice",
        }
        assert inputs(f"wrong{r}010") == {
            f"graphs{r}/1",
            f"controlfinal{r}00/wrong",
            f"history{r}00/first4",
            f"blind{r}020/g",
            f"blind{r}030/g",
        }
        assert inputs(f"trainfinal{r}00") == {f"splitfinal{r}0/graphs0", f"splitfinal{r}0/0"}
    with pytest.raises(FileExistsError):
        publish(reports / "REPORT.md", b"x")
    assert read(reports / "diagnostic_manifest.json")["predictions"] == 2520
    # Exercise the same pre-decode audit in an isolated process. A poisoned
    # class payload must never be deserialized for these failures.
    import sys

    code = """
import sys,os
from pathlib import Path
from flow13 import Broker
import receipts13 as rec
from runtime13 import digest
dataset=sys.argv[1]
reports=Path.cwd()/"reports"/dataset
b=Broker(dataset,Path.cwd()/"results"/dataset/"receipt",True)
h=digest(reports/"blind_manifest.json")
def fail_if_reached(*args,**kwargs):
    os._exit(91)
rec.assemble=rec.load=fail_if_reached
# Count even a positive O_RDONLY probe as an early read. O_PATH grants no data.
protected={str(b.work/k) for k in rec.expected(False) if rec.label_order(k)}
owner=os.getpid()
def watch(event,args):
    if event=="open" and owner!=os.getpid() and str(args[0]) in protected:
        if not args[2] & os.O_PATH and args[2] & os.O_ACCMODE != os.O_WRONLY and str(p) not in protected:
            os._exit(92)
sys.addaudithook(watch)
for p in [b.work/"graphsU/2",b.work/"lockU0/search_lock.json",b.work/"prepare1/labels",
          b.work/"splitinnerU0/low",b.work/"unitU012/unit",reports/"REPORT.md",Path(sys.argv[2])/"scored.json"]:
    before=p.read_bytes()
    try:
        p.write_bytes(before+b"x")
        verify=p.name in ("REPORT.md","scored.json")
        try: rec.rescore(b,reports,Path(sys.argv[2]),h,verify,True)
        except ValueError as e: assert str(e)=="[('integrity', 1)]",e
        else: raise AssertionError(p)
    finally: p.write_bytes(before)
rec.audit(b,reports,Path(sys.argv[2]),h,True)
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code, dataset, tmp_path / "receipt"],
        cwd=root,
        env=dict(os.environ, PYTHONPATH=str(root / "src")),
        check=True,
    )


def test_landlock_write_boundary_and_wrong_roster(tmp_path):
    from runtime13 import one, guard

    allowed = tmp_path / "allowed"
    forbidden = tmp_path / "forbidden"
    out = tmp_path / "own"
    out.mkdir()
    publish(allowed, b"sample")
    publish(forbidden, b"secret")

    def worker():
        guard([allowed], [forbidden], [out])
        assert get(allowed) == b"sample"
        for path in (allowed, forbidden, tmp_path / "sibling"):
            with pytest.raises(PermissionError):
                path.write_bytes(b"unexpected")
        publish(out / "ok", b"ok")
        return True

    assert one("isolation", worker)
    assert get(out / "ok") == b"ok" and get(forbidden) == b"secret"
    from jobs13 import labels

    with pytest.raises(ValueError, match="label order"):
        labels(([2, 1], [0, 1]), [dict(id=1), dict(id=2)])


def test_inventory_rejects_compute_and_foreign_uuid(monkeypatch):
    import runtime13 as rt

    def rows():
        return "\n".join(", ".join(row + ["10", "24576", "0"]) for row in rt.P["devices"])

    monkeypatch.setattr(
        rt.subprocess,
        "check_output",
        lambda cmd, **kw: rows() if "--query-gpu=" in cmd[1] else "GPU-a, 12, 400",
    )
    with pytest.raises(ValueError, match="GPU busy"):
        rt.inventory()
    monkeypatch.setattr(
        rt.subprocess, "check_output", lambda cmd, **kw: rows().replace("GPU-", "OTHER-")
    )
    with pytest.raises(ValueError, match="identity"):
        rt.inventory()


def test_refit_with_perturbed_shards(tmp_path):
    """Resplit and retrain from scratch. Only the selector may observe V labels."""
    from flow13 import Broker, jobs
    from runtime13 import np, environment
    import search13

    environment()

    def synthetic(j, s, change):
        gs = j.load(f"graphsU/{s}")
        y = np.arange(len(gs)) % 2
        if change == "V" and s == 0:
            _, low, high = search13.holdout(gs)
            y[np.r_[low, high]] ^= 1
        if change == "other" and s == 1:
            y ^= 1
        j.save("labels", (jobs.ids(gs), y))

    class Slice(Broker):
        def job(self, name, fn, args=(), deps=(), extra=(), s=0, gpu=False):
            if s == 0 or fn is synthetic:
                super().job(name, fn, args, deps, extra, s, gpu)

    def fit(b):
        b.fit("U", "inner")

    def run(change):
        b = Slice("NCI1", tmp_path / change, True, slots=(4, 3, 1))
        b.start()
        try:
            b.views()
            for s in (0, 1):
                b.job(f"prepare{s}", synthetic, (s, change), [f"graphsU/{s}"], s=s)
            b.stage("synthetic", 1)
            b.coordinated(fit)
        finally:
            b.close()

        def inputs(name):
            row = b.records[name]
            evidence = row["landlock"]
            assert row["isolated"] and evidence["denied"] >= 20
            return set(evidence["inputs"])

        for e in range(8):
            assert inputs(f"traininnerU0{e}") == {f"splitinnerU0/{e}", f"splitinnerU0/graphs{e}"}
        for i in range(3):
            assert inputs(f"traininnerU08{i}") == {"splitinnerU0/8", "splitinnerU0/graphs8"}
            assert inputs(f"controlinnerU0{i}") == {
                "splitinnerU0/8",
                "splitinnerU0/graphs8",
                f"traininnerU08{i}/{i}",
                *(f"traininnerU0{e}/{i}" for e in range(8)),
            }
            assert inputs(f"validateU0{i}") == {
                "splitinnerU0/graphslow",
                "splitinnerU0/graphshigh",
                f"traininnerU08{i}/{i}",
                f"controlinnerU0{i}/inference",
            }
        return b.files

    baseline = run("base")
    for change in ("V", "other"):
        changed = run(change)
        assert changed.keys() == baseline.keys()
        differences = {
            k
            for k in baseline
            if baseline[k] != changed[k] and (change == "other" or not k.startswith("lock"))
        }
        assert differences == (
            {"prepare0/labels", "splitinnerU0/low", "splitinnerU0/high"}
            if change == "V"
            else {"prepare1/labels"}
        )
