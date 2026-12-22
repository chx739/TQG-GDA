"""CPU-only synthetic scheduling and private attempt accounting."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v221_cost as cost
import v221_run as run
import v221_source as src


def graphs(offset):
    return [dict(gid=i+offset, nodes=[i%2, 5, i%3], attr=[float(i), 1., None],
                 node_ids=[1, 2, 3], edges=[(0, 1), (1, 2)]) for i in range(11)]


def attempt(folder, name, target=None, prior=None):
    return dict(ledger_dir=folder, attempt_id=name, prior_attempt=prior,
                run_id="synthetic", dataset="fixture", source=0, target=target, seed=3405)


class Costs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = json.loads((ROOT / "configs/plan.json").read_text())
        self.plan["defaults"].update(epoch=2, batch_size=5)
        for key in self.plan["grid"]:
            self.plan["grid"][key] = [self.plan["defaults"][key]]
        self.plan["grid"]["learning_rate"] = [.001, .0005, .0007]
        self.plan["epoch_diagnostic"].update(epochs=[2], units=["fixture"])
        self.y = (np.arange(11) % 2).tolist()

    def execute(self, phases):
        folder = self.root / str(len(phases))
        folder.mkdir()
        summaries, outputs = [], {}
        for phase, indices in enumerate(phases):
            meta = attempt(folder, f"fit-{phase}")
            with cost.stage(meta, "job"):
                fitted = run.fit(self.plan, "fixture", graphs(0), self.y, 3405, "cpu",
                                 folder, recipe_indices=indices, attempt=meta)
            summaries.append(cost.summary(meta))
            self.assertEqual(fitted["cv"] is not None, phase == 0)
            if phase == 0:
                self.assertEqual(len(fitted["cv"]["folds"]), 4)
                for fold in fitted["cv"]["folds"]:
                    self.assertEqual(fold["counts"]["validation_batches"], 2)
            if indices:
                self.assertEqual([r["recipe"] for r in fitted["fits"]],
                                 [list(run.recipes(self.plan))[i] for i in indices])
            meta = attempt(folder, f"prediction-{phase}", 1)
            with cost.stage(meta, "job"), cost.stage(meta, "write"):
                for name, z, diag in run.predictions(
                        self.plan, graphs(0), self.y, graphs(100), 3405, "cpu", folder,
                        fitted["fits"], recipe_indices=indices, attempt=meta):
                    self.assertNotIn(name, outputs)
                    outputs[name] = z.tobytes()
            summaries.append(cost.summary(meta))
        report = cost.aggregate(summaries, {"seconds": 1.})
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["h_fits"], 1)
        stages = report["stages"]
        for stage, n in dict(fit=3, fold=4, checkpoint=3, family=3, H=1).items():
            self.assertEqual(stages[stage]["completed"], n)
            self.assertIsNone(stages[stage]["gpu_stream_ms"])
        self.assertEqual(stages["family"]["counts"]["logical_rows"], 18)
        self.assertEqual(stages["family"]["counts"]["h_hits"], 1)
        self.assertEqual(outputs["A"], outputs["A_cv"])
        self.assertEqual(outputs["C"], outputs["C_cv"])
        return outputs, {k: v["counts"] for k, v in stages.items()}

    @patch.object(src, "CANDIDATES", (2,))
    def test_split_equivalence(self):
        self.assertEqual(self.execute([None]), self.execute([[0], [2, 1]]))

    def test_interruption_and_consumer_time(self):
        meta = attempt(self.root, "partial")
        with patch.object(cost.time, "monotonic", side_effect=[1., 2., 5., 7.]):
            with cost.stage(meta, "write"):
                with cost.stage(meta, "family") as counts:
                    self.assertEqual(cost.summary(meta)["stages"]["family"]["open"], 1)
                    counts["logical_rows"] += 1
        summary = cost.summary(meta)
        self.assertEqual(summary["stages"]["write"]["wall_seconds"], 3.)
        self.assertEqual(summary["stages"]["family"]["wall_seconds"], 3.)
        with self.assertRaises(ValueError):
            cost.aggregate([summary, summary], {})

    def test_failure_and_retry(self):
        meta = attempt(self.root, "first")
        original = src._loss
        with patch.object(src, "_loss", side_effect=RuntimeError("synthetic")):
            with self.assertRaises(RuntimeError):
                run.fit(self.plan, "fixture", graphs(0), self.y, 3405, "cpu", self.root,
                        recipe_indices=[1], attempt=meta)
        self.assertIs(src._loss, original)
        failure = cost.summary(meta)
        self.assertEqual(failure["stages"]["fit"]["failed"], 1)
        self.assertEqual(failure["stages"]["fit"]["counts"]["training_batches"], 1)
        retry = attempt(self.root, "retry", prior="first")
        run.fit(self.plan, "fixture", graphs(0), self.y, 3405, "cpu", self.root,
                recipe_indices=[1], attempt=retry)
        success = cost.summary(retry)
        self.assertEqual(success["prior_attempt"], "first")
        self.assertEqual(failure, cost.summary(meta))
        records = [json.loads((self.root / (key+".jsonl")).read_text().splitlines()[0])
                   for key in ("first", "retry")]
        self.assertEqual(records[0]["work_id"], records[1]["work_id"])
        with self.assertRaises(FileExistsError), cost.stage(attempt(self.root, "first"), "job"):
            self.fail("attempt reused")
        with self.assertRaises(ValueError):
            run._selected(self.plan, [0, 0])


if __name__ == "__main__":
    unittest.main()
