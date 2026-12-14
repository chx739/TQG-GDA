"""Local CLI regression checks with a temporary repository and a synthetic runner."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BLIND = hashlib.sha256(b"{}").hexdigest()
STUB = """set -eu
id=$GRAPHCPF_DATASET
test -f "$GRAPHCPF_PLAN"
echo "$1 $id" >> calls
case $1 in
    preflight) exit 0 ;;
    automatic)
        mkdir "$5"
        mkdir -p "logs/$id" "reports/$id"
        printf '{}' > "reports/$id/blind_manifest.json"
        echo 'SOURCE READY abc
BLIND FREEZE DIGEST
SCORED DIGEST units=36 predictions=36
INDEPENDENT VERIFY DIGEST units=36 predictions=36 rescored=True' > "logs/$id/run.log" ;;
    verify) echo "INDEPENDENT VERIFY $7 units=36 predictions=36 rescored=True" ;;
    *) exit 1 ;;
esac
""".replace("DIGEST", BLIND)


class Selection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        repo = base / "repo"
        scripts = repo / "scripts"
        scripts.mkdir(parents=True)
        shutil.copy(ROOT / "scripts/experiment.py", scripts)
        self.root = repo / "experiments/Demo"
        shutil.copytree(ROOT / "experiments/_template", self.root)
        self.stub = self.root / "scripts/pipeline.sh"
        self.stub.write_text(STUB)
        self.review = base / "review.json"
        self.calls = self.root / "calls"
        pins = {"experiments/Demo/scripts/pipeline.sh": hashlib.sha256(self.stub.read_bytes()).hexdigest()}
        locks = {}
        for name in ("A", "B"):
            plan = json.loads((self.root / "datasets/plan.example.json").read_bytes())
            plan.update(dataset=name, status="ready", pins=pins)
            folder = self.root / "datasets" / name
            folder.mkdir()
            (folder / "plan.json").write_text(json.dumps(plan))
            locks[name] = dict(snapshot="a" * 64, blind_sha256=BLIND, digest_dir=str(base / name))
        self.review.write_text(json.dumps(locks))

    def invoke(self, *args, fail=False):
        cmd = ["bash", "scripts/run.sh", *args]
        if args[0] == "formal":
            cmd = ["bash", "scripts/formal.sh", *args[1:]]
        if args[0] in ("verify", "formal"):
            cmd.extend(["--review", str(self.review)])
        result = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode != 0, fail, result.stdout + result.stderr)
        return result.stdout

    def test_order_and_replay(self):
        self.invoke("preflight", "--dataset", "A")
        self.invoke("formal", "--datasets", "B,A")
        self.invoke("verify", "--all")
        self.assertEqual(self.calls.read_text().splitlines(),
                         ["preflight A", "automatic B", "automatic A", "verify A", "verify B"])
        self.invoke("formal", "--dataset", "A", fail=True)

    def test_no_partial_launch(self):
        for names in ("A,A", "A,C", "../A"):
            self.invoke("formal", "--datasets", names, fail=True)
        path = self.root / "datasets/B/plan.json"
        path.write_text(json.dumps(dict(json.loads(path.read_bytes()), status="planned")))
        self.invoke("formal", "--all", fail=True)
        self.assertFalse(self.calls.exists())

    def test_receipt_separation(self):
        lock = json.loads(self.review.read_bytes())
        for path in (lock["A"]["digest_dir"], str(self.root / "receipts")):
            lock["B"]["digest_dir"] = path
            self.review.write_text(json.dumps(lock))
            self.invoke("formal", "--all", fail=True)
        self.assertFalse(self.calls.exists())

    def test_pin_drift(self):
        self.stub.write_text(STUB + "\n")
        self.invoke("check", "--all", fail=True)
        self.assertFalse(self.calls.exists())

    def test_archive_and_report_integrity(self):
        self.invoke("formal", "--dataset", "A")
        reports = self.root / "reports/A"
        scores = {"REPORT.md": BLIND, "results_aggregate.json": BLIND}
        for f in scores:
            (reports / f).write_text("{}")
        manifest = json.dumps(dict(blind_sha256=BLIND, units=36, predictions=36, files=scores))
        (reports / "diagnostic_manifest.json").write_text(manifest)
        record = dict(reports="reports/A", log="logs/A/run.log", blind_sha256=BLIND, files={},
                      snapshot="a" * 64, diagnostic_sha256=hashlib.sha256(manifest.encode()).hexdigest())
        (reports / "archive.json").write_text(json.dumps(record))
        self.invoke("formal", "--dataset", "A", fail=True)
        self.invoke("formal", "--all")
        self.assertEqual(self.calls.read_text().splitlines(), ["automatic A", "automatic B"])
        (reports / "REPORT.md").write_text("changed")
        self.invoke("check", "--dataset", "A", fail=True)


if __name__ == "__main__":
    unittest.main()
