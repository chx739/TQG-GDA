"""Synthetic post-freeze scoring fixtures. No graph data or trained models."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from v251_design import CFG, GRID, keys
from v251_metrics import _average, _calibration, binary, changes, paired, report


DIRECTIONS = [(s, t) for s in CFG["domains"] for t in CFG["domains"] if s != t]


def cases():
    catalog = {g["grid_id"]: g for g in GRID}
    for s, t in DIRECTIONS:
        for index, seed in enumerate(CFG["seeds"]):
            # Unequal target sizes expose accidental pooling across directions.
            repeats = t + 1
            y = np.array([1, 0, 1, 0] * repeats)
            base = [-3., 3., 1., -1.] * repeats
            good = [1., -1., 1., -1.] * repeats
            bad = [-1., 1., -1., 1.] * repeats
            pred, diag = {}, {}
            for k in keys(CFG, GRID):
                g = catalog.get(k, {})
                ref = float(g.get("ref", .003))
                pred[k] = good if float(g.get("eta", 0)) >= .25 and ref >= .003 else base
                diag[k] = dict(ref=ref, source_B=.25 if k == "S01" else 0., degenerate=0,
                               before_p10=-3., after_p10=-1., rel_body_movement=0.,
                               temperature=2. if k == "S16" else None)
            pred["S01"] = bad if (s, t) == (0, 3) else good
            pred["S16"] = [v / 2 for v in base]
            pred["O25_S00"] = pred["O25_S01"] = good
            a, b = [str(i) for i in CFG["domains"] if i not in (s, t)]
            # Perfect strong scores vs reversed weak scores. Averaging logits
            # would give 100% accuracy instead of the registered 50%.
            wrong = {a: {k: [10 * v for v in good] for k in CFG["wrong"]},
                     b: {k: bad for k in CFG["wrong"]}}
            curves = [dict(role="online", epoch=e, train_loss=float(index), val_acc=None)
                      for e in (1, 25, 50, 75)]
            yield s, t, seed, y, dict(pred=pred, diagnostics=diag, wrong=wrong, curves=curves,
                                      source_cost=dict(steps=100), cost=dict(physical_predictions=165))


def read(path, name):
    with (path / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class MetricTests(unittest.TestCase):
    def test_ties_and_single_class(self):
        y = np.array([0, 1, 0, 1])
        row = binary(y, [-1000., 0., 0., 1000.])
        self.assertEqual(row["ACC"], 75.)
        self.assertEqual(row["AUROC"], 87.5)
        self.assertEqual(row["Bal_ACC"], 75.)
        self.assertAlmostEqual(row["NLL"], np.log(2) / 2)
        self.assertEqual(row["extreme_fraction"], .5)
        self.assertEqual(row["pred_pos_rate"], .75)
        self.assertEqual(row["ECE"], 0.)
        one = binary(np.ones(4), np.zeros(4))
        self.assertEqual(one["ECE"], .5)
        self.assertIsNone(one["Bal_ACC"])
        self.assertIsNone(_average([one, row])["AUROC"])
        for z in ([0., np.nan, 0., 1.], [0., 0.], [[0., 0., 0., 1.]]):
            with self.assertRaises(ValueError):
                binary(y, z)
        with self.assertRaises(ValueError):
            binary([0., 2.], [0., 1.])

    def test_hc_and_risk_identity(self):
        y = np.array([1, 0, 1, 0])
        base = np.log(9.) * np.array([-1., 1., 1., -1.])
        z = np.array([0., -.5, -.2, -2.])
        row = changes(y, base, z, .25)
        self.assertEqual(row["hc_wrong_before"], 2)
        self.assertEqual(row["hc_corrected"], 2)
        self.assertEqual(row["hc_damaged"], 1)
        self.assertEqual(row["net_flip_pp"], 25.)
        self.assertEqual(row["hc_net_pp"], 25.)
        self.assertAlmostEqual(row["B_T"], (np.array([.9, -.9, .1, -.1]) @ (z - base)) / 4)
        self.assertAlmostEqual(row["B_S_minus_B_T"], .25 - row["B_T"])
        self.assertAlmostEqual(row["C_T"] - row["B_T"], binary(y, z)["BCE"] - binary(y, base)["BCE"])
        self.assertIsNone(changes(y, z, z, None)["hc_wrong_B_T"])

    def test_degenerate_keeps_original_scores(self):
        pred = dict(S00=np.zeros(2), S16=np.zeros(2))
        diag = dict(S16=dict(degenerate=1, temperature=None))
        scores = {k: binary([0, 1], v) for k, v in pred.items()}
        rows = []

        def emit(name, **data):
            rows.append(data)

        _calibration(pred, diag, scores, emit)
        self.assertEqual(rows[0]["dNLL"], 0.)
        self.assertIsNone(rows[0]["temperature"])
        pred["S16"][0] = .2
        with self.assertRaises(ValueError):
            _calibration(pred, diag, scores, emit)

    def test_stability_limits(self):
        matrix = np.ones((12, 5))
        matrix[8:11] = 0.
        matrix[11] = -2.
        result = paired(matrix, DIRECTIONS, CFG["seeds"])
        self.assertEqual(result["dACC_pp"], .50)
        self.assertEqual((result["wins"], result["ties"], result["losses"]), (8, 3, 1))
        self.assertTrue(result["stable_gain"])
        matrix[11] = -2.01
        self.assertFalse(paired(matrix, DIRECTIONS, CFG["seeds"])["floor_ok"])
        matrix[:] = [1., 1., 1., 1e-7, -1e-7]
        result = paired(matrix, DIRECTIONS, CFG["seeds"])
        self.assertEqual(result["winning_seeds"], 3)
        self.assertFalse(result["stable_gain"])
        with self.assertRaises(ValueError):
            paired(matrix[1:], DIRECTIONS, CFG["seeds"])

    def test_reports_and_byte_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            for path in (a, b):
                path.mkdir()
                report(path, cases(), CFG, GRID)
            self.assertEqual(sorted(p.name for p in a.iterdir()), sorted(p.name for p in b.iterdir()))
            for f in a.iterdir():
                data = f.read_bytes()
                self.assertNotIn(b"\r", data)
                self.assertEqual(data, (b / f.name).read_bytes())
            self.assertEqual(len(read(a, "source_cost")), 20)
            self.assertEqual(len(read(a, "source_curves")), 16)
            self.assertEqual(read(a, "source_curves")[0]["train_loss"], "2")
            self.assertEqual(read(a, "source_curves")[0]["val_acc"], "NA")
            self.assertEqual(len(read(a, "adapt_curves")), 165 * 12 * 2)
            self.assertEqual(len(read(a, "directions")), 34 * 12)
            self.assertEqual(len(read(a, "per_seed")), 34 * 60)
            self.assertEqual(len(read(a, "wrong_per_seed")), 4 * 60)
            self.assertEqual(len(read(a, "grid_per_seed")), 135 * 60)
            self.assertEqual(len(read(a, "grid_directions")), 135 * 12)
            self.assertEqual(len(read(a, "grid_neighbors")), 8)
            summary = {r["method"]: r for r in read(a, "summary")}
            main = summary["S01"]
            self.assertAlmostEqual(float(main["ACC"]), 1100 / 12)
            self.assertEqual((main["worst_source"], main["worst_target"]), ("0", "3"))
            self.assertEqual(main["stable_gain"], "0")
            self.assertEqual(summary["WRONG_S01"]["ACC"], "50")
            self.assertEqual(summary["WRONG_S01"]["AUROC"], "50")
            self.assertEqual(summary["O25_S01"]["net_flip_pp"], "0")
            self.assertEqual(summary["O25_S01"]["dS00_pp"], "50")
            self.assertEqual(read(a, "calibration")[0]["rank_preserved"], "1")
            grid = {r["method"]: r for r in read(a, "grid_summary")}
            self.assertEqual(len(grid), 135)
            self.assertEqual(grid["G067"]["ACC"], main["ACC"])
            self.assertEqual(grid["G049"]["ACC"], summary["S03"]["ACC"])
            self.assertEqual(grid["G000"]["B_T"], "NA")
            effects = read(a, "grid_effects")
            first = next(r for r in effects if r["source"] == "NA" and r["axis"] == "eta"
                         and r["other_axis"] == "ref" and float(r["low"]) == 0
                         and float(r["other_low"]) == .001)
            self.assertEqual(first["mean_pp"], "50")
            pairs = {(r["method"], r["comparator"]): r for r in read(a, "mechanisms")}
            self.assertEqual(pairs["S01", "S00"]["primary"], "1")
            self.assertEqual(pairs["S01", "WRONG_S01"]["mechanism_win"], "1")
            self.assertEqual(pairs["O25_S01", "O25_S00"]["dACC_pp"], "0")

    def test_missing_tampered_and_inconsistent(self):
        def reject(stream, grid=GRID):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    report(Path(tmp), stream, CFG, grid)
                self.assertFalse((Path(tmp) / "summary.csv").exists())

        reject([next(cases())])
        reject(cases(), GRID[:-1])
        reject(cases(), [dict(GRID[0], alias="S01")] + GRID[1:])
        first = next(cases())
        reject([first, first])
        first[-1]["wrong"].pop("2")
        reject([first])
        first = next(cases())
        first[-1]["pred"]["S16"][0] = 0.
        reject([first])
        first = next(cases())
        first[-1]["pred"]["G000"][0] = np.inf
        reject([first])
        stream = cases()
        rows = [next(stream) for _ in range(6)]
        rows[-1][-1]["curves"][0]["train_loss"] = -1.
        reject(rows)


if __name__ == "__main__":
    unittest.main()
