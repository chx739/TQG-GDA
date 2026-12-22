"""Synthetic report handoff. No real classes, approvals, models, or historical results."""
import csv
import importlib.util
import json
from pathlib import Path
import runpy
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "src"), str(HERE / "tests")]
import v221_archive as ar
import v221_evidence as ev
import test_v221_adapt as fixture


def put(path, obj):
    ar._put(path, ar._encode(obj))


def build(base):
    root = base / "repo/experiments/GraphCPF-v22-1"
    entry = root.parents[1] / "scripts/experiment.py"
    ar._put(entry, (HERE.parents[1] / "scripts/experiment.py").read_bytes())
    ar._put(root / "src/v221_archive.py", (HERE / "src/v221_archive.py").read_bytes())
    plan = json.loads((HERE / "configs/plan.json").read_bytes())
    plan["seeds"] = [3405]
    plan["datasets"] = [f"mock{i}" for i in range(6)]
    plan["epoch_diagnostic"]["units"] = []
    plan["grid"] = {k: [v] for k, v in plan["defaults"].items()}
    put(root / "configs/plan.json", plan)
    for d in plan["datasets"]:
        put(root / "datasets" / d / "plan.json", dict(
            dataset=d, status="planned", task="synthetic", domains=4, K=0, units=12,
            seeds=plan["seeds"], primary_key=plan["primary_key"], outputs_per_unit=10,
            pins={}, evaluation={"grid_family": {"expected_prediction_vectors": 24}}))
    # Opaque placeholder and mocked credential reader only. Never issue an approval.
    placeholder = base / "placeholder"
    put(placeholder, {"synthetic": True})
    binding = dict(host="mock", snapshot=ar._snapshot(root, plan), approval_id="synthetic",
                   approval_sha256=ar._sha(placeholder), run_id="mock", coordinator_signoff="mock")
    blind, out = base / "freeze/blind", base / "score/out"
    rows = fixture.run(fixture.Stub(), core=True)
    assert rows["G"][1]["beta"] > 0
    for name, matched in ev.expected_grid(plan).items():
        rows[name] = rows["A" if name == matched else "C"]
    index, seals = {}, {}
    for d in plan["datasets"]:
        index[d] = {t: list(range(t*4, t*4+4)) for t in plan["domains"]}
        folder = base / "exports" / d
        ar._put(folder / "source_curves.csv", b"source,epoch\n0,90\n")
        stages = {k: dict(completed=n, failed=0, open=0, counts={})
                  for k, n in (("fit", 4), ("fold", 16), ("H", 4))}
        put(folder / "costs.json", dict(stages=stages, counter_units={"wall_seconds": "s"},
            h_fits=4, ledger_sha256="c"*64, first_default={"seconds": 2}))
        fits, blocks = {}, {}
        pins = [((s, 3405), ar._digest(str(s).encode())) for s in plan["domains"]]
        for (s, seed), pin in pins:
            weights = {"0": {"90": pin}}
            fits[f"{s}-{seed}"] = dict(sha256=pin, weights=weights, h_checkpoint=pin,
                h_sha256=pin, cost_sha256=pin, selected=None, audit={"abi": 1})
            for t in plan["domains"]:
                if t == s:
                    continue
                stream = [(k, z, diag) for k, (z, diag) in rows.items()]
                h = ev.write_block(blind, d, s, t, seed, index[d][t], stream)
                blocks[f"{s}-{t}-{seed}.bin"] = dict(block=h, fit_sha256=pin,
                    weights_sha256=ar._digest(ar._encode(weights)), selected=None,
                    receipt_sha256=h, cost_sha256=h, audit={"abi": 1})
        put(folder / "unit.json", dict(dataset=d, host="mock", audit={"abi": 1}, workers=1,
            card={"synthetic": True}, binding=binding, blocks=blocks, fits=fits,
            costs=ar._sha(folder / "costs.json"), source_curves=ar._sha(folder / "source_curves.csv"),
            source_ready=ar._digest(ar._encode(pins))))
        seals[d] = ar._sha(folder / "unit.json")
    evidence = dict(binding, units=seals)
    with patch.object(ev, "_registered", lambda _: None):
        pin = ev.freeze(blind, plan, index, evidence)
        release = {k: binding[k] for k in ("run_id", "snapshot", "approval_sha256", "coordinator_signoff")}
        release.update(freezes=seals, global_sha256=pin)
        for phase in ("score", "verify"):
            result = getattr(ev, phase)(blind, out, plan, index, evidence, pin, lambda *args: [0, 1, 0, 1])
            put(base / phase / "receipt", dict(result=result, audit={"abi": 1},
                release_sha256=ar._digest(ar._encode(release))))
        for rel, row in result["families"].items():
            put(base / "verify" / rel, row)
    ar.project(root, base, d, binding, release, placeholder)
    return root, d, entry


class Archive(unittest.TestCase):
    def test_full_catalog(self):
        plan = fixture.PLAN
        for d in plan["datasets"]:
            catalog = ar._catalogs(plan, d)
            self.assertEqual(catalog["core"], ev.expected_core(plan, d))
            self.assertEqual(catalog["grid"], ev.expected_grid(plan))
            self.assertEqual(len(catalog["grid"])*60, 555840)

    @patch.object(ar, "_approval", lambda path, binding, plan: None)
    def test_public_handoff_and_normal_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, d, entry = build(Path(tmp))
            folder = root / "reports" / d
            with (folder / "adapt_curves.csv").open() as f:
                rows = [json.loads(r["diagnostics_json"]) for r in csv.DictReader(f) if r["arm"] == "G"]
            self.assertEqual(len(rows), 12)
            for row in rows:
                self.assertGreater(row["beta"], 0)
                self.assertNotIn("trials", json.dumps(row))
                self.assertNotIn("groups", row)
                self.assertEqual(row["singleton_summary"]["n"], len(fixture.S))
                self.assertGreater(row["singleton_summary"]["nonzero"], 0)
            self.assertFalse((folder / "archive.json").exists())
            with self.assertRaises(FileNotFoundError):
                ar.create(root, d)
            ar._put(folder / "ANALYSIS.md", b"synthetic fixture\n")
            record = ar.create(root, d)
            with self.assertRaises(FileExistsError):
                ar.create(root, d)
            spec = importlib.util.spec_from_file_location("common", entry)
            common = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(common)
            load = runpy.run_path

            def mocked_loader(path):
                # Use the same credential stub in the archive module loaded by common.main.
                module = load(path)
                module["check_archive"].__globals__["_approval"] = ar._approval
                return module

            with patch.object(runpy, "run_path", mocked_loader), patch.object(
                    sys, "argv", [str(entry), root.name, "check", "--dataset", d]):
                common.main()

                def reject_cli(expected):
                    # No mocks in this interpreter. Check the precise failure before the
                    # intentionally absent production credential could affect the result.
                    result = subprocess.run([sys.executable, "-B", *sys.argv], text=True,
                                            capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(expected, result.stderr)
                    self.assertNotIn("sealed", result.stdout)

                cases = [
                    ("grid/blind_manifest.json", None),
                    ("grid/verify_receipt.json", None),
                    ("verify_receipt.json", {"rescored": False}),
                    ("grid/verify_receipt.json", {"predictions": 23}),
                    ("grid/verify_receipt.json", {"score_sha256": "4"*64}),
                    ("approval.json", {"stale": True}),
                    ("archive.json", {"snapshot": "f"*64}),
                    ("archive.json", {"approval_sha256": "a"*64}),
                    ("archive.json", {"files": {}}),
                    ("unit.json", {"fits": {}}),
                    ("costs.json", {"h_fits": 12}),
                    ("diagnostic_manifest.json", {"files": {}}),
                ]
                for name, edits in cases:
                    with self.subTest(name=name, edits=edits):
                        path = folder / name
                        raw = path.read_bytes()
                        path.unlink()
                        if edits is not None:
                            put(path, dict(json.loads(raw), **edits))
                        with self.assertRaises((OSError, ValueError, KeyError)):
                            common.main()
                        if name == "grid/blind_manifest.json":
                            reject_cli("missing or linked")
                        if name == "grid/verify_receipt.json" and edits:
                            reject_cli("independent receipt grid")
                        if name == "approval.json":
                            reject_cli("approval digest")
                        path.write_bytes(raw)
                code = root / "src/v221_archive.py"
                code.write_bytes(code.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "snapshot"):
                    common.main()
                reject_cli("stale Linux snapshot")
                self.assertNotEqual(record["unit_seal"], record["source_ready"])


if __name__ == "__main__":
    unittest.main()
