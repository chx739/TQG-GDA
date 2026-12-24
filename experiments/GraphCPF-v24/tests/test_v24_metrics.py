"""A8. Synthetic scoring only. No data files or real labels."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from v24_diagnostics import changes, diagnose, transfer
from v24_metrics import binary, bootstrap, paired, report
from v24_policy import PolicyEngine


EVALUATION = dict(tie_tolerance_pp=1e-7, action_tie_tolerance=1e-12,
                  positive_rule=dict(min_gain_pp=.5, min_winning_directions=8,
                                     min_winning_seed_means=4, worst_direction_floor_pp=-2.),
                  mechanism_student_rule=dict(min_gain_pp=.1, min_winning_directions=7))


def read(path, name):
    with (path / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fold(zero, action):
    # Five distinct source graphs all offer the same favorable 0->1 event.
    # Absolute response coordinates coincide on every target flip, including
    # reverse flips. No fitting is performed.
    source = np.full((5, 7), -1.)
    source[:, 1] = 1.
    target = np.repeat(np.array(zero, dtype=float)[:, None], 7, axis=1)
    target[:, 1] = action
    return dict(fs={.25: source}, ft={.25: target}, ys=np.ones(5),
                hs=np.zeros((5, 384)), ht=np.zeros((len(zero), 384)))


def fixture():
    probes = [fold([-1, -1, -1, 1], [1, 1, -1, -1]), fold([-1, 1, -1, 1], [1, -1, -1, 1])]
    y = np.array([1, 0, 1, 0])
    engine = PolicyEngine(probes, 1)
    core = [f"S{i:02}" for i in range(29)]
    teachers = [k for k in core if k not in ("S00", "S02", "S03", "S04", "S05", "S06",
                                             "S10", "S25", "S26", "S28")]
    axes = {"r": [.25], "epsilon": [.05], "rho": [.15], "c_empty": [.5], "lambda": [.05, .15]}
    defaults = {k: v[-1] for k, v in axes.items()}
    plan = dict(axes=axes, order=list(axes), size=2, policy_count=1, student_aliases={"G001": "S01"},
                policy_aliases={"P000": "S01"})
    cfg = dict(arms=core, teacher_policies=teachers, grid=plan, defaults=defaults,
               calibration=["C00", "C01"], seeds=[1], domains=[0, 1], evaluation=EVALUATION)
    grid = [dict(grid_id=f"G00{i}", policy_id="P000", student_alias="S01" if i else "",
                 **{k: str(v[i] if k == "lambda" else v[0]) for k, v in axes.items()}) for i in range(2)]
    policies = {k: engine.evaluate(k) for k in teachers}
    students = core + ["G000"]
    raw = np.array([-2., -2., 1., 1.])
    pred = {k: raw.copy() for k in students}
    pred["S01"] = np.array([1., -2., 1., -1.])
    pred.update(C00=raw / 2, C01=pred["S01"] / 2, T00=np.array([-1., 0., -1., 1.]))
    pred.update({"T01:" + k: policy["teacher"] for k, policy in policies.items()})
    w, t = np.array([1., 0., 0., .5]), np.array([1., 0., 0., -1.])
    rng = np.random.default_rng([1, 24, 6, 0])
    perm = rng.permutation(4)
    while (perm == np.arange(4)).any():
        perm = rng.permutation(4)
    aux = dict(S04=dict(w=w, t=-t), S05=dict(w=np.ones(4), t=pred["T00"]),
               S06=dict(w=w[perm], t=t[perm]), S10=dict(w=w, t=t))
    cost = {k: dict(fit_id=k, reused_from="", seconds=.1, fit_epochs=1) for k in students}
    curves = {k: [dict(epoch=i, role=k, fold=0, target_body_grad_norm=0.) for i in (25, 50, 75)]
              for k in students}
    source = [dict(epoch=1, role="probe", fold=i, val_acc=20 * i, val_loss=None) for i in (1, 2)]
    return cfg, grid, y, dict(pred=pred, policies=policies, aux=aux, cost=cost, curves=curves,
                              source_curves=source, temperature=2., feature_cost={},
                              prepare_cost=dict(seconds=.01), source_cost=dict(seconds=.2))


class ScoreTests(unittest.TestCase):
    def test_binary(self):
        y = np.array([0, 1, 0, 1])
        row = binary(y, [-1000., 0., 0., 1000.])
        self.assertEqual(row["ACC"], 75.)
        self.assertEqual(row["AUROC"], 87.5)
        self.assertEqual(row["Bal_ACC"], 75.)
        self.assertAlmostEqual(row["NLL"], np.log(2) / 2)
        self.assertEqual(row["extreme_fraction"], .5)
        self.assertEqual(row["pred_pos_rate"], .75)
        self.assertEqual(row["ECE"], 0.)
        missing = binary(np.ones(4), np.zeros(4))
        self.assertIsNone(missing["AUROC"])
        self.assertIsNone(missing["Bal_ACC"])
        self.assertEqual(missing["ECE"], .5)
        with self.assertRaises(ValueError):
            binary(y, [0., np.nan, 0., 1.])

    def test_paired_units(self):
        directions = [(s, t) for s in range(4) for t in range(4) if s != t]
        values = np.repeat([[1., 1., 1., 1., 0.]], 12, axis=0)
        row, deleted = paired(values, directions, range(5), EVALUATION)
        self.assertEqual(row["wins"], 12)
        self.assertEqual(row["bootstrap_sequences"], 3125)
        self.assertEqual(row["winning_seeds"], 4)
        self.assertTrue(row["stable_gain"])
        self.assertEqual(len(deleted), 8)
        self.assertTrue(all(r["remaining"] == 9 for r in deleted))
        self.assertAlmostEqual(row["bootstrap_low_pp"], .4)
        self.assertAlmostEqual(row["bootstrap_high_pp"], 1.)
        np.testing.assert_allclose(bootstrap([2., 2., 2., 2., 2.]), (2., 2.))
        values[0] = -3.
        values[1] = 1e-8
        row, _ = paired(values, directions, range(5), EVALUATION)
        self.assertEqual((row["ties"], row["losses"]), (1, 1))
        self.assertTrue(row["risk"])
        self.assertFalse(row["stable_gain"])
        self.assertAlmostEqual(row["dS00_pp"], (8. - 3. + 1e-8) / 12)
        with self.assertRaises(ValueError):
            paired(values[:, :-1], directions, range(5), EVALUATION)

    def test_empty_and_fallback(self):
        y, z = np.array([0, 1]), np.array([-1., 1.])
        m = changes(y, z >= 0, z < 0, np.zeros(2, bool))
        self.assertEqual(m["contribution"], 0.)
        self.assertIsNone(m["within"])
        aux = dict(w=np.zeros(2), t=np.zeros(2))
        self.assertIsNone(transfer(y, z, z, aux)["student_mse"])
        with self.assertRaises(ValueError):
            transfer(y, z, z * 2, aux)
        held = fold([-1, 1], [-1, 1])
        main = PolicyEngine([held, held], 1).evaluate("S01")
        rows = []
        diag = diagnose(y, 1, {"S00": z, "S01": z, "T01:S01": z, "T00": z},
                        {"S01": main}, {}, 1e-12, lambda name, **row: rows.append((name, row)))
        self.assertTrue(diag["S01"]["zero_weight"])
        self.assertEqual(diag["S01"]["no_flip_groups"], 1)
        self.assertEqual(diag["S01"]["V_star"], 0)

    def test_reports_and_replay(self):
        cfg, grid, y, block = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            for path in (a, b):
                report(path, ((s, 1 - s, 1, y, block) for s in (0, 1)), cfg, grid)
            self.assertEqual({f.name: f.read_bytes() for f in a.iterdir()},
                             {f.name: f.read_bytes() for f in b.iterdir()})
            self.assertEqual(len(read(a, "grid_per_seed")), 4)
            self.assertEqual(len(read(a, "grid_summary")), 2)
            self.assertEqual(len(read(a, "policy_summary")), 1)
            self.assertEqual(float(read(a, "source_curves")[0]["val_acc"]), 30.)
            row = next(r for r in read(a, "teacher_policy") if r["policy"] == "S01")
            self.assertEqual([int(row[k]) for k in ("none", "single", "agreed", "conflicts")], [1] * 4)
            self.assertEqual(float(row["V_bar"]), 3 / 8)
            self.assertEqual(float(row["V_star"]), 3 / 8)
            self.assertEqual(float(row["V_cover"]), .5)
            self.assertEqual(float(row["T_gain"]), .25)
            self.assertFalse(any(k.startswith(("cover_NLL", "cover_AUROC")) for k in row))
            student = next(r for r in read(a, "transfer") if r["method"] == "S01")
            self.assertEqual(float(student["selected_contribution"]), .5)
            self.assertEqual(float(student["outside_contribution"]), 0.)
            self.assertEqual(float(read(a, "grid_summary")[1]["dS00_pp"]), 50.)

    def test_missing_and_tampered(self):
        cfg, grid, y, block = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(ValueError):
                report(out / "short", [(0, 1, 1, y, block)], cfg, grid)
            self.assertFalse((out / "short" / "summary.csv").exists())
            with self.assertRaises(ValueError):
                report(out / "grid", [], cfg, [grid[0], grid[0]])
            with self.assertRaises(ValueError):
                report(out / "alias", [], cfg, [grid[0], dict(grid[1], student_alias="S20")])
            block["pred"]["T01:S01"] = -block["pred"]["T01:S01"]
            with self.assertRaises(ValueError):
                report(out / "tamper", [(0, 1, 1, y, block)], cfg, grid)


if __name__ == "__main__":
    unittest.main()
