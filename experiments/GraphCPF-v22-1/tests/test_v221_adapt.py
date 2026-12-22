"""CPU-only synthetic adapter checks, no fitting of a neural model."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v221_adapt as ad

PLAN = json.loads((ROOT / "configs/plan.json").read_text())
CFG, NUM = PLAN["defaults"], PLAN["numeric"]


def graph(i, phi):
    return dict(gid=i, node_ids=[2*i, 2*i+1], nodes=[0, 1],
                attr=[phi, -phi], edges=[(0, 1)])


S = [graph(i, p) for i, p in enumerate([-30, -30, 0, 0, 30, 30]*2)]
Y = np.arange(len(S)) % 2
T = [graph(i, 35) for i in range(20, 24)]


class Stub:
    def __init__(self, rank=3, constant=False):
        self.rank, self.constant = rank, constant
        self.views = []
        self.calls = 0
        self.forward_counts = dict(feature_batches=0, prediction_batches=0)

    def features(self, graphs, edge_sets=None):
        self.views.append(edge_sets)
        self.forward_counts["feature_batches"] += (len(graphs)+4)//5
        out = []
        for g in graphs:
            i = g["gid"]
            x = np.zeros((2, 128))
            x[:, 0] = 2*(i%2)-1
            if self.rank > 1:
                x[:, 1] = (i//2)%3-1
            if self.rank > 2:
                x[:, 2] = (i//6)%2
            angle = np.deg2rad(g["attr"][0])
            x[:, :2] += np.outer([1, -1], [np.cos(angle), np.sin(angle)])
            ref = np.zeros((2, 3))
            if not self.constant:
                ref[:, :2] = np.eye(2)
            out.append(dict(u2=x, ref=ref))
        return out

    def predict(self, graphs, P=None, mu=None, Q=None):
        self.calls += 1
        self.forward_counts["prediction_batches"] += (len(graphs)+4)//5
        change = 0 if Q is None else np.arctan2(Q[1, 0], Q[0, 0])
        z = np.array([(2*(g["gid"]%2)-1)*np.cos(np.deg2rad(g["attr"][0])+change)
                      for g in graphs], np.float32)
        return z, np.column_stack((z, np.ones(len(z))))


def run(engine, source=S, target=T, **flags):
    rows = list(ad.evaluate_checkpoint(engine, source, Y, target, 3405, PLAN, **flags))
    json.dumps([d for _, _, d in rows], allow_nan=False)
    assert len(rows) == len(set(k for k, _, _ in rows))
    return {k: (z, d) for k, z, d in rows}


class Adapter(unittest.TestCase):
    def test_regularized_sign_and_second_moment(self):
        c = np.array([[.6, -.6], [0., 0.]])
        for phi in (35, -35):
            t = ad._rotation(np.array([np.deg2rad(phi)])) @ c
            f = ad._problem(np.stack([c, c]), np.arange(2), t[None], False, 1e-12)
            v, d = ad._solve(f, 2, CFG, NUM)
            self.assertAlmostEqual(np.rad2deg(v[0]), -np.sign(phi)*33.33, places=2)
            self.assertTrue(d["feasible"])
            u, _ = ad._solve(f, 2, dict(CFG, angle_cap_deg=30), NUM)
            self.assertAlmostEqual(abs(np.rad2deg(u[0])), 30, places=4)
            a, _ = ad._angle(f, np.array([1.]), .05, NUM)
            self.assertAlmostEqual(a, v[0], places=5)
        eye = np.eye(2)
        for x, y, t, second in [(eye, eye, eye, True), (c, eye, .3*c+.7*eye, False)]:
            f = ad._problem(np.stack([x, y]), np.arange(2), t[None], second, 1e-12)
            self.assertIsNone(ad._solve(f, 2, CFG, NUM)[0])
        self.assertEqual(ad._angle(None, np.ones(1), .05, NUM)[0], 0)

    def test_core_grid_cv_cache(self):
        e = Stub()
        rows = run(e, core=True, grid=True, cv=True)
        self.assertEqual(len(rows), 205)
        keys = [k for k in rows if k.startswith("{")]
        self.assertEqual(len(keys)*48, 9216)
        for k in keys:
            self.assertEqual(set(json.loads(k)), set(ad.AXES))
            self.assertEqual(ad.grid_key(json.loads(k)), k)
        for a, b in [("A", "source"), ("A", "A_cv"), ("C", "C_cv"), ("C", ad.grid_key(CFG))]:
            self.assertIs(rows[a][0], rows[b][0])
        costs = Counter()
        for z, d in rows.values():
            costs.update(d["incremental_cost"])
            if not d["updated"]:
                self.assertIs(z, rows["A"][0])
        self.assertEqual(costs["direction_solves"], 12+4+1)
        self.assertEqual(e.calls, costs["source_prediction_calls"]+costs["target_prediction_calls"])
        self.assertEqual(len(e.views), 10)
        self.assertTrue(all(not any(view) for view in e.views[1:5:2]))
        c = rows["C"][1]
        self.assertGreater(c["beta"], 0.)
        self.assertEqual(rows["I"][1]["beta"], -c["beta"])
        self.assertAlmostEqual(rows["J"][1]["beta"], c["beta"])
        self.assertEqual(rows["F"][1]["alpha"], 1)
        self.assertEqual(rows["G"][1]["singleton_summary"]["n"], len(S))
        self.assertTrue(rows["G"][1]["updated"])
        for name, count in e.forward_counts.items():
            self.assertEqual(costs[name], count)
        self.assertEqual(costs["feature_batches"], 20)
        self.assertEqual(costs["single_solves"], len(S))
        self.assertEqual(costs["masked_feature_calls"], 8)
        for key in ("source", "A_cv", "C_cv", ad.grid_key(CFG)):
            self.assertEqual(rows[key][1]["incremental_cost"], {})
            self.assertGreater(rows[key][1]["incremental_reuse"]["prediction_hits"], 0)
        self.assertEqual(rows["C_cv"][1]["incremental_reuse"]["simulation_hits"], 1)
        v = np.array(c["direction"]["v"])
        w = ad._random_plane(v, np.random.default_rng(7))
        self.assertAlmostEqual(v @ w, 0)
        self.assertAlmostEqual(np.linalg.norm(v), np.linalg.norm(w))
        self.assertLess(rows["C"][1]["strengths"][-1]["loss"], c["strengths"][0]["loss"])

    def test_controls(self):
        e = Stub(2)
        rows = run(e, core=True)
        self.assertEqual(rows["J"][1]["duplicate"], "I")
        self.assertIs(rows["I"][0], rows["J"][0])
        other = run(e, target=[graph(45, -32)], core=True)
        fresh = run(Stub(2), target=[graph(46, 18)], core=True)
        for k in ("direction", "alpha", "beta"):
            self.assertEqual(rows["H"][1][k], other["H"][1][k])
            self.assertEqual(rows["H"][1][k], fresh["H"][1][k])
        self.assertNotIn("direction_solves", other["H"][1]["incremental_cost"])

    def test_identity(self):
        for e, target in [(Stub(1), T), (Stub(constant=True), T),
                          (Stub(), [dict(g, edges=[]) for g in T])]:
            rows = run(e, target=target, core=True)
            for key in "CEFGIJ":
                self.assertEqual(rows[key][0].tobytes(), rows["A"][0].tobytes())
                self.assertTrue(rows[key][1]["reason"])
        self.assertEqual(ad._groups(np.ones((4, 2, 2)), np.ones((3, 2, 2)), 3, 1)[1],
                         "equal_projection")

    def test_mask_and_raw_moments(self):
        g = dict(node_ids=[12, 6, 8, 10], gid=1,
                 edges=[(0, 2), (2, 0), (3, 3), (1, 0), (2, 3)])
        def stable(graph):
            return [[tuple(graph["node_ids"][i] for i in edge) for edge in fold]
                    for fold in ad._mask(graph, 3405, 0)]
        m = stable(g)
        self.assertEqual(list(map(len, m)), [2, 1])
        self.assertEqual(set(sum(m, [])), {(8, 12), (6, 12), (8, 10)})
        self.assertEqual(m, stable(dict(g, node_ids=g["node_ids"][::-1],
                                         edges=[(3-j, 3-i) for i, j in reversed(g["edges"])])))
        data = ad._Scope(Stub(), S, Y, T, 3405, PLAN, True)
        x = np.array([np.cos(np.deg2rad(35)), np.sin(np.deg2rad(35)), 0])
        c = np.outer(x, [-.5, .5, 0])
        for rep in range(2):
            np.testing.assert_allclose(data.T["C"][rep][0], c, atol=1e-12)
            np.testing.assert_allclose(data.T["B"][rep][0], 4*np.outer(x, x), atol=1e-12)
            np.testing.assert_allclose(abs(data.T["E"][rep][0]), abs(c), atol=1e-12)

    def test_shared_h_checkpoint_binding(self):
        cache = {}
        for pin, count in [("a", 1), ("a", 1), ("b", 2)]:
            run(Stub(), core=True, h_cache=cache, checkpoint_id=pin)
            self.assertEqual(len(cache), count)

    def test_frozen_gin_invariance(self):
        import torch
        import v221_source as source

        def make(i):
            return dict(gid=i, nodes=[i%3, 1, 2, 0], node_ids=[4*i+j for j in range(4)],
                        attr=[None, i*.1, (-1.)**i, float(i%5)],
                        edges=[(0, 1), (1, 3), (2, 0), (2, 3), (1, 2)])
        def relabel(g):
            return dict(g, nodes=[10**6-3*j for j in reversed(g["nodes"])],
                        attr=g["attr"][::-1], node_ids=g["node_ids"][::-1],
                        edges=[(3-b, 3-a) for a, b in reversed(g["edges"])])
        def frozen(graphs):
            encoder = source._encoder(graphs)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(5)
                state = source._GIN(len(encoder["vocab"])).state_dict()
            return source.Inference(dict(encoder=encoder, state=state, batch_size=6), "cpu")
        domains = [[make(i) for i in block] for block in (range(12), range(14, 20), range(21, 23))]
        s, t = domains[:2]
        engine = frozen(s)
        first = run(engine, s, t, core=True)
        totals = sum((Counter(d["incremental_cost"]) for _, d in first.values()), Counter())
        for k in ("feature_batches", "prediction_batches"):
            self.assertEqual(totals[k], engine.forward_counts[k])
        self.assertEqual(totals["feature_batches"], 15)
        domains[2][0]["nodes"][0] = 10**9
        del domains[2]
        sr, tr = [[relabel(g) for g in domain] for domain in domains]
        second = run(frozen(sr), sr, tr, core=True)
        self.assertGreaterEqual(first["C"][1]["rank"], 2)
        for key in first:
            self.assertEqual(first[key][0].tobytes(), second[key][0].tobytes())
            self.assertEqual(first[key][1], second[key][1])
        unknown = [dict(g, nodes=[10**9]*4, attr=None) for g in t]
        row = run(frozen(s), s, unknown, cv=True)["C_cv"][1]
        self.assertEqual(row["basis"]["target"]["oov_rate"], 1.)
        self.assertEqual(row["basis"]["target"]["missing_rate"], 1.)
        self.assertFalse(row["updated"])

    def test_source_only_h(self):
        cache, cost = ad.fit_source_control(Stub(), S, Y, 3405, PLAN, "weight_digest")
        self.assertNotIn("target_prediction_calls", cost)
        self.assertEqual(cost["direction_solves"], 1)
        self.assertEqual(cost["feature_batches"], 15)
        self.assertGreater(cost["prediction_batches"], 0)
        cache = json.loads(json.dumps(cache, allow_nan=False))
        z, diag = run(Stub(), core=True, h_cache=cache, checkpoint_id="weight_digest")["H"]
        reference, other = run(Stub(), core=True)["H"]
        self.assertNotIn("direction_solves", diag["incremental_cost"])
        self.assertEqual(diag["incremental_reuse"]["h_hits"], 1)
        self.assertEqual(z.tobytes(), reference.tobytes())
        self.assertEqual(diag["direction"], other["direction"])

    def test_g_summary_bounded_across_population_sizes(self):
        def shape(value):
            if isinstance(value, list):
                self.assertLessEqual(len(value), 7)
                return [shape(v) for v in value]
            if isinstance(value, dict):
                self.assertTrue({"gid", "gids", "node_ids", "trials", "groups"}.isdisjoint(value))
                return {k: shape(v) for k, v in value.items()}
            return type(value)

        shapes = []
        for copies in (1, 10):
            graphs = [graph(i, S[i % len(S)]["attr"][0]) for i in range(len(S)*copies)]
            rows = {k: d for k, _, d in ad.evaluate_checkpoint(
                Stub(), graphs, np.tile(Y, copies), [graph(1000, 35)], 3405, PLAN, core=True)}
            d = rows["G"]
            self.assertGreater(d["beta"], 0.)
            self.assertLess(len(json.dumps(d, allow_nan=False)), 5000)
            shapes.append(shape(d))
            summary = d["singleton_summary"]
            self.assertEqual(summary["n"], len(graphs))
            self.assertEqual(summary["nonzero"], 8*copies)
            self.assertEqual(summary["failures"], dict(
                missing_class=0, scalar_solver=0, no_descent=4*copies))
            self.assertLess(summary["angle_p10"], 0)
            self.assertEqual(summary["angle_p50"], 0)
            self.assertGreater(summary["angle_p90"], 0)
            self.assertNotIn("trials", json.dumps(rows))
            for group in rows["C"]["groups"]:
                self.assertEqual(group["size"], 4*copies)
                self.assertIn("angle", group)
        self.assertEqual(*shapes)

    def test_counter_scope_and_alias_parity(self):
        e = Stub()
        e.forward_counts.update(feature_batches=77, prediction_batches=48)
        for _ in range(2):
            start = Counter(e.forward_counts)
            rows = run(e, core=True, cv=True)
            totals = sum((Counter(d["incremental_cost"]) for _, d in rows.values()), Counter())
            for k, v in e.forward_counts.items():
                self.assertEqual(totals[k], v - start[k])
            self.assertEqual(rows["I"][1]["beta"], -rows["C"][1]["beta"])
            self.assertAlmostEqual(rows["J"][1]["beta"], rows["C"][1]["beta"])
            for key in ("F", "G", "I", "J", "A_cv", "C_cv"):
                self.assertNotIn("direction_solves", rows[key][1]["incremental_cost"])
            self.assertEqual(rows["G"][1]["incremental_reuse"]["direction_hits"], 1)
            self.assertEqual(rows["G"][1]["incremental_cost"]["single_solves"], len(S))

    def test_interleaved_consumer(self):
        e = Stub()
        rows = ad.evaluate_checkpoint(e, S, Y, T, 3405, PLAN, core=True)
        _, _, first = next(rows)
        e.predict(S)
        e.features(T)
        total = Counter(first["incremental_cost"])
        for _, _, diag in rows:
            total.update(diag["incremental_cost"])
        self.assertEqual(total["prediction_batches"], e.forward_counts["prediction_batches"]-3)
        self.assertEqual(total["feature_batches"], e.forward_counts["feature_batches"]-1)
