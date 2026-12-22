"""CPU-only synthetic evidence tests, no dataset or class-file access."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import v221_evidence as ev


def registered():
    return json.loads((HERE / "configs/plan.json").read_bytes())


def small():
    plan = registered()
    plan["datasets"] = ["synthetic", "extra"]
    plan["epoch_diagnostic"]["units"] = ["extra"]
    plan["domains"] = list(range(3))
    plan["seeds"] = [1, 2]
    plan["grid"] = {k: [v] for k, v in plan["defaults"].items()}
    plan["grid"]["source_loss"].append("natural")
    plan["grid"]["epoch"].append(60)
    return plan


def synthetic(plan, dataset, seed):
    for name in ev.expected_core(plan, dataset) + list(ev.expected_grid(plan)):
        if name.startswith("{"):
            cfg = json.loads(name)
            adapt = "rank_cap" in cfg
            natural = cfg["source_loss"] == "natural"
        else:
            natural = False
            adapt = name in ("C", "C_cv", "I", "J")
        values = [-1, 1, 1] if adapt or natural else [1, 1, 1]
        if seed == 2 and adapt and not natural:
            values = [1, 1, 1]
        yield name, values, {"beta": float(adapt), "rank": 2}


class TestEvidence(unittest.TestCase):
    def test_preregistration(self):
        plan = registered()
        ev._registered(plan)
        pairs = ev.expected_grid(plan)
        self.assertEqual(len(pairs), 9264)
        self.assertEqual(len(set(pairs.values())), 48)
        self.assertEqual(sum(k != v for k, v in pairs.items()), 9216)
        self.assertEqual(len(list(ev._directions(plan))) * len(plan["seeds"]), 60)
        self.assertEqual([len(ev.expected_core(plan, d)) for d in plan["datasets"]], [10]*4 + [12]*2)
        for k, v in pairs.items():
            self.assertEqual(ev._source(json.loads(k)), v)
        plan["seeds"].pop()
        with self.assertRaises(ValueError):
            ev._registered(plan)

    def test_metric_units_and_ties(self):
        m = ev.metrics([0, 1, 0, 1], [0, 0, -1000, 1000], [1, -1, 1, 1])
        self.assertEqual(m["ACC"], 75)
        self.assertEqual(m["AUROC"], 87.5)
        self.assertEqual(m["Bal-ACC"], 75)
        self.assertEqual(m["ECE"], 0)
        self.assertEqual(m["pred_pos_rate"], .75)
        self.assertEqual(m["extreme_fraction"], .5)
        self.assertEqual(m["wrong_to_right"], .5)
        self.assertAlmostEqual(m["NLL"], math.log(2)/2)
        self.assertIsNone(ev.metrics([1], [-1000])["AUROC"])
        self.assertEqual(ev.metrics([1], [-1000])["NLL"], 1000)
        self.assertEqual(ev.metrics([0, 1], [999, 1000])["AUROC"], 100)
        with self.assertRaises(ValueError):
            ev.metrics([2], [1])

    def test_g_diagnostics_and_units(self):
        summary = dict(n=4, nonzero=3, angle_p10=-.2, angle_p50=.1, angle_p90=.3,
                       failures=dict(no_descent=1, missing_class=0, scalar_solver=0))
        diag = dict(beta=.1, singleton_summary=summary)
        self.assertEqual(ev._public("G", dict(diag, unknown=[1, 2, 3])), diag)
        with tempfile.TemporaryDirectory() as tmp:
            for bad in (dict(diag, groups=[{"trials": [{"angle": .1}]}]),
                        dict(diag, singleton_summary=dict(summary, n=1)),
                        dict(diag, singleton_summary=dict(summary, trials=[.1])),
                        dict(beta=.1)):
                with self.assertRaises(ValueError):
                    ev.write_block(tmp, "mock", 0, 1, 1, [1], [("G", [1], bad)])
        self.assertEqual(ev.COUNTER_UNITS["prediction_batches"], "minibatch forward")
        self.assertEqual(ev.COUNTER_UNITS["h_hits"], "cache hit")

    def test_bad_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = ("A", [1, 2], {})
            for rows in [[row, row], [("A", [1, np.inf], {})], [("A", [0], {})]]:
                with self.assertRaises(ValueError):
                    ev.write_block(tmp, "unit", 0, 1, 0, [1, 2], rows)
            with self.assertRaises(ValueError):
                ev.write_block(tmp, "unit", 0, 1, 0, [2, 1], [row])

    def test_full_grid_block(self):
        p = registered()
        unit = ("PROTEINS_node", 0, 1, 3405)
        gids = [1, 4, 8]
        with tempfile.TemporaryDirectory() as tmp:
            digest = ev.write_block(tmp, *unit, gids, synthetic(p, unit[0], 1), selected_epoch=90)
            _, epoch, rows, z = ev._read(tmp, unit, gids, digest)
            self.assertEqual(len(z), 2)
            core = ev.expected_core(p, unit[0])
            pairs = ev.expected_grid(p)
            def check():
                ev._coverage(p, unit[0], core, pairs, epoch, rows, z)
            check()
            rows["C_cv"][0] = rows["A"][0]
            with self.assertRaisesRegex(ValueError, "alias"):
                check()
            rows.pop(next(iter(pairs)))
            with self.assertRaisesRegex(ValueError, "coverage"):
                check()

    def test_matched_control_and_graph_order(self):
        plan = small()
        unit = ("synthetic", 0, 1, 1)
        gids = [1, 4, 8]
        with tempfile.TemporaryDirectory() as tmp:
            ev.write_block(tmp, *unit, gids, synthetic(plan, unit[0], 1))
            with self.assertRaisesRegex(ValueError, "graph order"):
                ev._read(tmp, unit, [1, 4, 9])
            _, epoch, rows, z = ev._read(tmp, unit, gids)
            pairs = ev.expected_grid(plan)
            cfg = dict(plan["defaults"], source_loss="natural")
            rows[ev.key(cfg)] = [rows["A"][0], {"beta": 0}]
            with self.assertRaisesRegex(ValueError, "unmatched"):
                ev._coverage(plan, unit[0], ev.expected_core(plan, unit[0]), pairs, epoch, rows, z)

    @patch.object(ev, "_registered", lambda plan: None)
    def test_cv_choice_must_be_source_only(self):
        plan = small()
        plan["datasets"] = ["extra"]
        index = {"extra": {d: list(range(3*d, 3*d+3)) for d in plan["domains"]}}
        with tempfile.TemporaryDirectory() as tmp:
            for t in (1, 2):
                for seed in plan["seeds"]:
                    ev.write_block(tmp, "extra", 0, t, seed, index["extra"][t],
                                   synthetic(plan, "extra", seed), selected_epoch=60 if t == 1 else 90)
            with self.assertRaisesRegex(ValueError, "CV changed"):
                ev.freeze(tmp, plan, index, {"approval": "test"})

    @patch.object(ev, "_registered", lambda plan: None)
    def test_chain(self):
        p = small()
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp)/"blind", Path(tmp)/"score"
            index = {d: {t: list(range(3*t, 3*t+3)) for t in p["domains"]} for d in p["datasets"]}
            binding = {"approval": "synthetic"}
            for d in p["datasets"]:
                for s, t in ev._directions(p):
                    for seed in p["seeds"]:
                        ev.write_block(root, d, s, t, seed, index[d][t], synthetic(p, d, seed),
                                       selected_epoch=90 if d == "extra" else None)
            digest = ev.freeze(root, p, index, binding)
            calls = []
            def labels(d, s, t, gids):
                calls.append((d, s, t))
                self.assertEqual(gids, index[d][t])
                return [0, 1, 1]
            args = root, out, p, index, binding, digest, labels
            with self.assertRaises(ValueError):
                ev.score(root, out, p, index, binding, "0"*64, labels)
            with self.assertRaises(ValueError):
                ev.score(root, out, p, index, {"approval": "other"}, digest, labels)
            last = ev.block_path(root, d, s, t, seed)
            original = last.read_bytes()
            last.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with self.assertRaises(ValueError):
                ev.score(*args)
            self.assertFalse(calls)
            last.write_bytes(original)
            self.assertFalse(ev.score(*args)["rescored"])
            receipt = ev.verify(*args)
            self.assertTrue(receipt["rescored"])
            self.assertEqual(len(receipt["families"]), 4)
            self.assertEqual(len(calls), 24)
            path = out/"extra/core/paired_summary.csv"
            with path.open() as f:
                rows = {r["contrast"]: r for r in csv.DictReader(f)}
            self.assertEqual(rows["C-A"]["wins"], "6")
            self.assertAlmostEqual(float(rows["C-A"]["ACC"]), 100/6)
            self.assertEqual(rows["CV_interaction"]["ties"], "6")
            # An independent interpreter must be able to regenerate identical bytes.
            script = """
from test_v221_evidence import ev, small, patch
import json
import sys
p = small()
index = {d: {t: list(range(3*t, 3*t+3)) for t in p["domains"]} for d in p["datasets"]}
with patch.object(ev, "_registered", lambda plan: None):
    receipt = ev.verify(sys.argv[1], sys.argv[2], p, index, {"approval": "synthetic"},
                        sys.argv[3], lambda *args: [0, 1, 1])
print(json.dumps(receipt))
"""
            raw_receipt = subprocess.check_output(
                [sys.executable, "-B", "-c", script, str(root), str(out), digest], cwd=HERE/"tests")
            self.assertEqual(json.loads(raw_receipt), receipt)
            with self.assertRaises(FileExistsError):
                ev.score(*args)
            raw = path.read_bytes()
            path.write_bytes(b"!" + raw[1:])
            with self.assertRaisesRegex(ValueError, "byte mismatch"):
                ev.verify(*args)
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "extra bytes"):
                ev.verify(*args)


if __name__ == "__main__":
    unittest.main()
