"""Remote synthetic checks of every V28 scoring family and paired verdicts."""

import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import v28_metrics as metrics
import v28_protocol as protocol
import v28_risk as risk
import v28_score as score


Y = np.array([0, 1, 1, 0, 1, 0, 0, 0], dtype=bool)


def toy(key=score.DEFAULT, constant=False):
    z = np.array([-.5, -.5, -.4, .2, -.1, .3, .3, .4])
    if constant:
        z.fill(.25)
    features = dict(p=z, j=z[::-1], m=np.roll(z, 2), g=4*z, o=np.linspace(0., 1., len(z)),
                    r_S=-.25, r_raw={48: -.1, 96: .6, 192: .5})
    beta = np.array([1., .1, .2, .25, -.1])
    full = key == score.DEFAULT
    rows = 216 if full else 1
    bundle = dict(full=full, beta=np.tile(beta, (rows, 1)), valid=np.ones(rows, bool), bridge=beta)
    return risk.select(features, {r: bundle for r in (score.REPEATS if full else ["R0"])},
                       key, strong=z if full else None)


def fixtures(root):
    default, small = toy(), toy("S000")
    for key in score.SOURCES:
        score.save_block(root/key, default if key == score.DEFAULT else {**small, "source_key": key})


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.block = toy()

    def test_round_trip_and_dense(self):
        self.assertEqual(score.TOTAL, 1170325)
        for b in (self.block, toy("S007"), toy(constant=True)):
            raw = score.encode_block(b)
            key = b["source_key"]
            decoded, rows, lookup = score._decode(raw, key)
            self.assertEqual(raw, score.encode_block(decoded))
            for field in ("scores", "rank_ref", "threshold", "k", "fallback"):
                self.assertEqual(decoded[field].tobytes(), b[field].tobytes())
            unique = score.compact_metrics(decoded, rows, Y)
            self.assertLessEqual(len(unique), len(b["scores"])*(len(Y)+1)+len(b["scores"]))
            # Compare all rows in chunks to direct dense predictions, including
            # ties and aliases. AUROC must be computed before subtracting tau.
            for start in range(0, len(lookup), 20000):
                i = slice(start, start+20000)
                values = unique[lookup[i]]
                head = b["scores"][b["rank_ref"][i]]
                z = head-b["threshold"][i, None]
                np.testing.assert_array_equal(values[:, 0], 100*((z >= 0) == Y).mean(1))
                np.testing.assert_allclose(values[:, 3], np.logaddexp(0, np.where(Y, -z, z)).mean(1))
                a, c = head[:, Y, None], head[:, None, ~Y]
                np.testing.assert_allclose(values[:, 2], 100*((a > c) + .5*(a == c)).mean((1, 2)))
            if key == score.DEFAULT:
                np.testing.assert_array_equal(lookup[[3, 4, score.F+1417]], lookup[[-1, -2, -3]])
                if (b["scores"] == .25).all():
                    self.assertTrue((b["fallback"][3:10] == 1).all())

    def test_reject_tamper_and_incomplete_sets(self):
        b = self.block
        for field, i, value in (("rank_ref", 0, 2), ("k", 3, 900), ("threshold", 2, np.inf),
                                ("fallback", 1, 3), ("k", -1, int(b["k"][-1])+1),
                                ("threshold", score.G, .1234), ("rank_ref", 7, 2)):
            damaged = b[field].copy()
            damaged[i] = value
            with self.assertRaises(ValueError):
                score.encode_block({**b, field: damaged})
        for change in (dict(labels=Y), dict(scores=b["scores"][1:]), dict(k=b["k"][:-1])):
            with self.assertRaises(ValueError):
                score.encode_block({**b, **change})
        small = toy("S000")
        raw = score.encode_block(small)
        for blob, key in ((raw+b"!", "S000"), (raw[:-1], "S000"), (raw, "S001")):
            with self.assertRaises(ValueError):
                score.decode_block(blob, key)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"archive"
            path.write_bytes(b"begin"+raw+b"end")
            block = score.load_block((path, 5, len(raw)), "S000")
            np.testing.assert_array_equal(block["threshold"], small["threshold"])
            with self.assertRaises(FileExistsError):
                score.save_block(path, small)
        for entries in ([], [(0, 1, 3405, "S000", None)]*2):
            with self.assertRaises(ValueError):
                score.score_unit(entries, {}, None)
        with self.assertRaises(ValueError):
            score.score_block(small, [1, 2])
        with self.assertRaises(ValueError):
            score.score_block(small, Y[:-1])

    def test_metric_lookup_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures(root)
            paths = {(0, 1, 3405, sk): root/sk for sk in score.SOURCES}
            units, events = [], []
            acc, values, flags, info = metrics._records(root, paths, 0, 1, 3405, Y, units, events)
            self.assertEqual((info["logical"], info["missing"], len(units), len(events)), (1170325, 0, 10, 4))
            self.assertTrue((np.isfinite(acc)).all())
            idx = [0, 3, score.G+102088, score.D+102088, score.S+5*121+2, score.TOTAL-1]
            decoded = metrics.read_grid(root/"records_0_1_3405.npz", {sk: root/sk for sk in score.SOURCES}, idx)
            np.testing.assert_array_equal(decoded[:, 0], acc[idx])
            np.testing.assert_array_equal(decoded[:4], values[[0, 3, 3, 4]])
            np.testing.assert_array_equal(flags, self.block["fallback"][:10])
            self.assertEqual(acc[-1], score.score_block(toy("S242"), Y)["ACC"][-1])


class PairedTests(unittest.TestCase):
    def test_metrics_and_ties(self):
        z = np.array([[0., 0., 0., 0.], [-1000., 1000., 1000., 1000.]])
        y = np.array([0, 0, 1, 1], dtype=bool)
        data = score._metrics(z, y, score._auc(z, y))
        obs = dict(zip(score.METRICS, data.T))
        np.testing.assert_array_equal(obs["AUROC"], [50., 75.])
        np.testing.assert_array_equal(obs["ECE"], [0., .25])
        np.testing.assert_allclose(obs["NLL"], [np.log(2), 250.])
        self.assertTrue(np.isnan(obs["minority_recall"]).all())
        empty = score.score_block(toy("S005"), np.ones(len(Y)))
        for key in ("BACC", "recall_0", "AUROC", "minority_recall"):
            self.assertTrue(np.isnan(empty[key]).all())
        z = np.where(np.arange(100)[None, :] < np.array([5, 6, 94, 95])[:, None], 1., -1.)
        data = score._metrics(z, np.arange(100) % 2 == 0, np.zeros(4))
        np.testing.assert_array_equal(data[:, -1], [1., 0., 0., 1.])
        # Subtraction rounds distinct source scores to ties. The two actual
        # heads are identical, so their AUROCs still agree.
        raw = np.array([0., 1., 2., 3., 1e20])
        b = dict(source_key="S004", scores=np.stack([raw, raw]),
                 rank_ref=np.array([0, 1, 1, 1, 1], dtype="u1"),
                 threshold=np.array([0., 0., 5e19, 2.5, .5]),
                 k=np.array([5, 5, 1, 2, 4], dtype="i4"), fallback=np.zeros(5, dtype="u1"))
        result = score.score_block(b, [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(result["AUROC"], np.full(5, 100.))

    def test_fixed_count_identity_and_coverage(self):
        y = np.array([0, 1, 1, 0], bool)
        f = np.array([.8, .6, -.2, -.4])
        w = np.array([-.25, .75, .5, -.75])
        ref = np.array([0, 1, 2, 1, 1, 1, 0, 0, 2, 2], dtype="u1")
        tau = np.zeros(10)
        tau[4] = .625
        b = dict(scores=np.stack([f, w, f]), rank_ref=ref, threshold=tau,
                 k=np.array([2, 2, 2, 2, 1, 2, 2, 2, 2, 2]), fallback=np.zeros(10, "u1"))
        values = score.compact_metrics(b, np.arange(10), y)
        rows = list(metrics._events(b, y, values, {}))
        self.assertEqual((rows[0]["corrected"], rows[0]["harmed"], rows[0]["delta_pp"]), (1, 0, 25.))
        self.assertEqual((rows[1]["swapped_in"], rows[1]["TP_out"], rows[1]["delta_TP"]), (1, 0, 1))
        self.assertEqual((rows[1]["delta_pp"], rows[2]["delta_pp"]), (50., -50.))
        broken = values.copy()
        broken[3, 0] -= 1
        with self.assertRaises(ValueError):
            list(metrics._events(b, y, broken, {}))
        events = []
        for s, t in score.DIRECTIONS:
            for i, seed in enumerate(score.SEEDS):
                b["fallback"][8] = int(i < 2)
                b["fallback"][6] = int(i < 1)
                events.extend(metrics._events(b, y, values, dict(source=s, target=t, seed=seed)))
        with tempfile.TemporaryDirectory() as tmp:
            strict = metrics._mechanisms(Path(tmp), events)
            self.assertEqual(strict[3, 6]["sufficient"], 1)
            self.assertEqual(strict[8, 3]["sufficient"], 0)
            self.assertEqual(strict[3, 6]["strict_pp"], 50.)

    def test_paired_stats_and_controls(self):
        delta = np.ones((12, 10))
        delta[0], delta[1], delta[2] = -2., 0., -1e-8
        stats = metrics._paired(delta)
        self.assertEqual((stats["wins"], stats["ties"], stats["losses"]), (9, 2, 1))
        self.assertEqual(stats["drop_source_max_pp"], 1.)
        self.assertTrue(metrics._stable(.2, 8, 7, -2., .3, .4))
        self.assertFalse(metrics._stable(.2, 8, 7, -2., -.3, .4))
        self.assertFalse(metrics._stable(.2, 8, 6, -2., .3, .4))
        self.assertTrue(metrics._net(.1, 7))
        self.assertFalse(metrics._net(.1, 6))
        match = metrics._match_fixed()
        self.assertEqual(match[102088], 1417)
        np.testing.assert_array_equal(np.bincount(match), np.full(2700, 72))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            reference = protocol.REG["Mutagenicity_node"]["reference"]
            metrics._external(out, reference, np.zeros((10, 11)), np.zeros((10, 12, 11)))
            with (out/"disrfm.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[1]["DisRFM-H"], "71.7")
            self.assertEqual(rows[-1]["DisRFM-H"], "74.73")


@unittest.skipUnless(os.environ.get("V28_TEST_FULL_SCORE") == "1", "opt-in full synthetic rescore")
class SyntheticReport(unittest.TestCase):
    def test_independent_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures(root)
            for run in ("one", "two"):
                subprocess.run([sys.executable, "-B", __file__, "--synthetic", str(root/run)], check=True)

            def digests(path):
                return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()}

            first = digests(root/"one")
            self.assertIn("primary.csv", first)
            self.assertEqual(120, sum(k.startswith("records_") for k in first))
            self.assertEqual(first, digests(root/"two"))
            with np.load(root/"one"/"candidates.npz", allow_pickle=False) as f:
                self.assertEqual(f["ACC"].shape, (194642, 2, 13))
                np.testing.assert_allclose(f["ACC"][:, :, 0], f["ACC"][:, :, 1:].mean(2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--synthetic"]:
        out = Path(sys.argv[2])
        blocks = ((s, t, seed, sk, out.parent/sk) for s, t in score.DIRECTIONS
                  for seed in score.SEEDS for sk in score.SOURCES)
        score.score_unit(blocks, {i: Y for i in range(4)}, out)
    else:
        unittest.main()
