"""Synthetic V27 codec, candidate, metric and report tests. Remote Linux only."""

import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import v27_metrics as metrics
import v27_risk as risk
import v27_score as score


def toy(key=score.DEFAULT):
    z = np.array([-.5, -.5, -.4, .2, -.1, .3, .3, .4])
    raw = {c: .6 for c in (48, 96, 192)}
    features = dict(p=z, j=z[::-1], m=np.roll(z, 2), g=4*z, a=5*z,
                    o=np.linspace(0., 1., len(z)), r_S=-.25, r_raw=raw,
                    bf2=raw.copy(), events={c: 3 for c in raw})
    beta = np.array([1., .1, .2, .25, -.1])
    if key != score.DEFAULT:
        return risk.select(features, {"R0": dict(full=False, mix=beta, point=None)}, key)
    bundle = dict(full=True, mix=beta, point=beta, pure=beta, diagonal=beta, nocover=beta,
                  wide=beta, structured=None, logistic=beta, loo=np.stack([beta*j for j in range(4)]),
                  grid=np.tile(beta, (648, 1)), valid=np.ones(648, bool), head=(1, -.1, 0))
    return risk.select(features, {r: bundle for r in score.REPEATS})


Y = np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=bool)


class EvidenceTests(unittest.TestCase):
    def test_byte_planes_preserve_all_bits(self):
        raw = np.random.default_rng(7).bytes(8192)
        raw += np.array([0., -0., np.nextafter(0., 1.), np.finfo(float).max], "<f8").tobytes()
        self.assertEqual(score._planes(score._planes(raw), undo=True), raw)
        with self.assertRaises(ValueError):
            score.decode_block(score.encode_block(toy("S000"))[6:], "S000")

    @classmethod
    def setUpClass(cls):
        cls.block = toy()

    def test_complete_registry_and_round_trip(self):
        self.assertEqual(len(score.ALL_KEYS), 53777)
        self.assertEqual(len(score.ALIASES), 24)
        indexes = np.concatenate([score._layout(k)[4] for k in score.SOURCES])
        np.testing.assert_array_equal(np.sort(indexes), np.arange(53777))
        for block in (self.block, toy("S002")):
            raw = score.encode_block(block)
            decoded = score.decode_block(raw, block["source_key"])
            self.assertEqual(raw, score.encode_block(decoded))
            for k in ("scores", "o", *score.FIELDS):
                np.testing.assert_array_equal(block[k], decoded[k])
                self.assertEqual(block[k].tobytes(), decoded[k].tobytes())
            measured = score.score_block(decoded, Y)
            # Exhaustively decode all logical rows, including ties and aliases.
            z = block["scores"][block["rank_ref"]] - block["threshold"][:, None]
            d = z >= 0
            np.testing.assert_array_equal(measured["ACC"], 100*(d == Y).mean(axis=1))
            np.testing.assert_allclose(measured["NLL"], np.logaddexp(0, np.where(Y, -z, z)).mean(1))
            a, b = z[:, Y, None], z[:, None, ~Y]
            expected = 100*((a > b) + .5*(a == b)).mean(axis=(1, 2))
            np.testing.assert_array_equal(measured["AUROC"], expected)
            self.assertTrue((measured["C"] + measured["H"] == (d != d[0]).sum(axis=1)).all())
            self.assertTrue((measured["G_pp"] == measured["ACC"]-measured["ACC"][0]).all())
            self.assertTrue(np.isnan(score.score_block(block, np.ones(len(Y)))["BACC"]).all())
            for alias, canonical in block["aliases"].items():
                ia, ib = block["keys"].index(alias), block["keys"].index(canonical)
                np.testing.assert_array_equal(z[ia], z[ib])
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"evidence"
                score.save_block(path, block)
                with self.assertRaises(FileExistsError):
                    score.save_block(path, block)
                archive = Path(tmp)/"pack"
                archive.write_bytes(b"abcd"+raw+b"tail")
                restored = score.load_block((archive, 4, len(raw)), block["source_key"])
                np.testing.assert_array_equal(restored["threshold"], block["threshold"])

    def test_bounds_and_tamper(self):
        b = self.block
        for name, value, index in (("threshold", np.inf, 3), ("k", 500, 0), ("rank_ref", -1, 2),
                                   ("fallback", 3, 1), ("Ghat", -.5, b["keys"].index("F121"))):
            damaged = b[name].copy()
            damaged[index] = value
            with self.assertRaises(ValueError):
                score.encode_block({**b, name: damaged})
        for change in (dict(aliases={}), dict(keys=b["keys"][1:]), dict(diag={}), dict(labels=Y)):
            with self.assertRaises(ValueError):
                score.encode_block({**b, **change})
        raw = score.encode_block(toy("S000"))
        for blob, key in ((raw+b"!", "S000"), (raw[:-1], "S000"), (raw, "S001")):
            with self.assertRaises(ValueError):
                score.decode_block(blob, key)
        with self.assertRaises(ValueError):
            score.score_unit([], {}, None)
        with self.assertRaises(ValueError):
            score.score_unit([(0, 1, 3405, "S000", None)]*2, {}, None)

    def test_candidates_and_fallback(self):
        b = self.block
        values = score.score_block(b, Y)
        rows = metrics._diagnostics(b, Y, np.column_stack(list(values.values())), {})
        self.assertEqual(len(rows), 74)
        for row in rows:
            if row["key"].endswith("A18"):
                self.assertEqual(row["fallback"], 2)
                self.assertTrue(np.isnan(row["U_pp"]))
                self.assertEqual(row["G_pp"], 0)
            if not row["estimated"]:
                self.assertTrue(np.isnan(row["regret_pp"]))
                continue
            self.assertGreaterEqual(row["regret_pp"], 0)
            d = b["diag"][row["key"]]
            best = [0.]
            for ref in d["refs"]:
                z = b["scores"][ref]
                for threshold in np.unique(z):
                    action = z >= threshold
                    if action.all() or (d["lock"] and action.sum() != row["k0"]):
                        continue
                    best.append(100*(action == Y).mean()-values["ACC"][0])
            self.assertEqual(row["oracle_gain_pp"], max(best))
            if row["same_k_valid"]:
                self.assertAlmostEqual(row["G_pp"], row["threshold_pp"]+row["rerank_pp"])


class MetricTests(unittest.TestCase):
    def test_ties_extremes_and_missing_class(self):
        z = np.array([[0., 0., 0., 0.], [-1000., 1000., 1000., 1000.]])
        y = np.array([0, 0, 1, 1], bool)
        obs, _ = score._metrics(z, y, z[0] >= 0, 50.)
        metric = dict(zip(score.METRICS, obs.T))
        np.testing.assert_array_equal(metric["AUROC"], [50., 75.])
        np.testing.assert_array_equal(metric["ECE"], [0., .25])
        np.testing.assert_allclose(metric["NLL"], [np.log(2), 250.])
        np.testing.assert_array_equal(metric["extreme_fraction"], [1., 0.])
        self.assertTrue(np.isnan(score._auc(z, np.ones(4, bool))).all())
        self.assertTrue(np.isnan(metrics._same_k(z[0], y, 2, 0.)).all())
        self.assertEqual(metrics._same_k(z[0], y, 4, 0.), (0., 0.))
        z = np.where(np.arange(100)[None, :] < np.array([5, 6, 94, 95])[:, None], 1., -1.)
        obs, _ = score._metrics(z, np.arange(100) % 2 == 0, z[0] >= 0, 50.)
        np.testing.assert_array_equal(obs[:, 10], [1., 0., 0., 1.])

    def test_pairing_grid_and_repetitions(self):
        paired = np.ones((12, 10))
        paired[0], paired[1], paired[2] = -2., 0., -1e-8
        stats = metrics._paired(paired)
        self.assertEqual((stats["wins"], stats["ties"], stats["losses"]), (9, 2, 1))
        self.assertEqual(stats["drop_source_max_pp"], 1.)
        self.assertTrue(metrics._stable(stats, stats, stats))
        self.assertFalse(metrics._stable(stats, {**stats, "delta_pp": -1}, stats))
        np.testing.assert_array_equal(metrics._ranks(np.array([1., 1.+1e-8, 0.])), [1, 1, 3])
        match = metrics._match_fixed()
        self.assertEqual(match[13486], 121)
        self.assertEqual(match[13485], 120)
        np.testing.assert_array_equal(np.bincount(match), np.full(243, 72))
        axes = dict(alpha=[.5, .9], **{"lambda": [.002, .02]})
        effects, interactions, neighbours = [], [], []
        ix = metrics._effects("G", "ACC", axes, np.array([2., 5., 8., 9.]), effects,
                              interactions, neighbours, list("abcd"))
        self.assertEqual(ix, 2)
        self.assertEqual(interactions[0]["interaction_pp"], -2.)
        self.assertEqual(len(neighbours), 2)

    def test_reference_order_and_compression(self):
        reference = dict(table=21, rows=["DisRFM-E", "DisRFM-S", "DisRFM-H"], H_avg=74.73)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            metrics._external(out, reference, np.zeros((74, 20)), np.zeros((74, 12, 20)))
            with (out/"disrfm.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[1]["DisRFM-H"], "71.7")
            self.assertEqual(rows[-1]["DisRFM-H"], "74.73")
            for name in ("a.gz", "b.gz"):
                metrics.table(out/name, rows)
            self.assertEqual((out/"a.gz").read_bytes(), (out/"b.gz").read_bytes())


def synthetic_report(root):
    base = Path(root).parent
    blocks = ((s, t, seed, sk, base/sk) for s, t in score.DIRECTIONS
              for seed in score.SEEDS for sk in score.SOURCES)
    score.score_unit(blocks, {i: Y for i in range(4)}, root)


@unittest.skipUnless(os.environ.get("V27_TEST_FULL_SCORE") == "1", "opt-in full synthetic rescore")
class FullSyntheticTests(unittest.TestCase):
    def test_independent_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sk in score.SOURCES:
                score.save_block(root/sk, toy(sk))
            for run in ("one", "two"):
                subprocess.run([sys.executable, "-B", __file__, "--synthetic", str(root/run)], check=True)

            def digests(path):
                return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in path.iterdir()}

            first = digests(root/"one")
            self.assertIn("grid.csv.gz", first)
            self.assertIn("primary.csv", first)
            self.assertEqual(first, digests(root/"two"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--synthetic"]:
        synthetic_report(sys.argv[2])
    else:
        unittest.main()
