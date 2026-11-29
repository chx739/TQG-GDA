import importlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cela.artifacts import digest, read_json, write_json


package = "experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts"
runner = importlib.import_module(f"{package}.runner")
inputs = importlib.import_module(f"{package}.inputs")
scoring = importlib.import_module(f"{package}.scoring")
protocol = runner.protocol


class RunnerTests(unittest.TestCase):
    def test_shell_entry_preparation_and_worker_lock(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "fixture"
            env = dict(os.environ, S2_PYTHON=sys.executable)
            shell = protocol.EXPERIMENT / "run.sh"
            result = subprocess.run([shell, "fixture", "--run", fixture], cwd=root, env=env,
                                    check=True, text=True, capture_output=True)
            data = Path(result.stdout.strip())
            self.assertEqual(data, fixture / "data.json")
            run = root / "run"
            args = ["--run", str(run), "--smoke-data", str(data)]
            runner.main(["--phase", "prepare", *args])
            receipt = run / "inputs/inputs.json"
            original = digest(receipt), digest(run / "protocol.json")
            runner.main(["prepare", *args])
            self.assertEqual((digest(receipt), digest(run / "protocol.json")), original)
            self.assertEqual(read_json(run / "config.json")["seeds"], [3405])
            with protocol.lock(run / "launch.lock") as held:
                with self.assertRaises(BlockingIOError):
                    runner.main(["train", *args])
                (run / "logs").mkdir(exist_ok=True)
                options = SimpleNamespace(run=run, smoke_data=data, workers=1)
                with self.assertRaisesRegex(RuntimeError, "exited"):
                    runner._launch(options, held.fileno(), "train", "invalid", 3405)
            log = (run / "logs/train-invalid-P1-seed3405.log").read_text()
            self.assertIn("Unregistered source unit", log)
            self.assertIn("END exit=1", log)
            with self.assertRaisesRegex(PermissionError, "global prediction freeze"):
                runner.main(["score", *args])
            self.assertFalse((run / "FINAL.json").exists())

    def test_stage_barriers_and_resume_after_global_freeze(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(run=root, smoke_data=root / "fixture/data.json", workers=1, jobs=2)
            plan = dict(settings=["s1", "s2"], seeds=[1, 2], targets=[0, 2, 3])
            completed = []

            def child(options, lock_fd, stage, setting=None, seed=None, target=None, freeze_sha=None):
                if stage == "score":
                    self.assertEqual(freeze_sha, digest(root / "FROZEN.json"))
                    write_json(root / "FINAL.json", dict(freeze_sha256=freeze_sha))
                completed.append((stage, setting, seed, target))
                return stage

            def freeze(path, config):
                self.assertEqual([c[0] for c in completed], ["train"] * 4 + ["deploy"] * 12)
                write_json(path / "FROZEN.json", dict(kind="synthetic-test"))

            with (patch.object(protocol, "registration", return_value=plan),
                  patch.object(inputs, "prepare"), patch.object(inputs, "verify"),
                  patch.object(scoring, "freeze", side_effect=freeze),
                  patch.object(scoring, "verify") as verify, patch.object(runner, "_launch", side_effect=child)):
                with protocol.lock(root / "launch.lock") as lock:
                    runner._coordinate(args, "all", lock.fileno())
                    self.assertEqual(len(set(completed)), 17)
                    completed.clear()
                    runner._coordinate(args, "all", lock.fileno())
                    self.assertEqual(completed, [])
                    (root / "FINAL.json").unlink()
                    runner._coordinate(args, "all", lock.fileno())
                    self.assertEqual(completed, [("score", None, None, None)])
                    with self.assertRaisesRegex(ValueError, "frozen"):
                        runner._coordinate(args, "deploy", lock.fileno())
            self.assertEqual(verify.call_count, 3)

    def test_private_worker_needs_lock_and_synthetic_paths_are_explicit(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(PermissionError, "coordinator's run lock"):
                runner.main(["_worker", "--stage", "train", "--run", tmp])
        with self.assertRaises(SystemExit):
            runner.main(["prepare", "--smoke-data", "fixture.json"])
        with self.assertRaises(SystemExit):
            runner.main(["fixture", "--run", str(protocol.FORMAL)])
