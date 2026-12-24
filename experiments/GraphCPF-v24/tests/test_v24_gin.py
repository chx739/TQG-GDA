"""Synthetic CPU fixtures for the remote V24 acceptance suite."""
import copy
import io
import itertools
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import v24_gin as gin


SEED = 3405
TINY = (4, 1)


def graphs(n, offset=0):
    rows = []
    for i in range(n):
        k = 2 + (i + offset) % 6
        rows.append(dict(gid=offset + n - i,
                         nodes=[(i + j + offset) % 7 for j in range(k)],
                         attr=[None if j % 2 else float(j - i) for j in range(k)],
                         edges=[] if i == 0 else [(j, j + 1) for j in range(k - 1)]))
    return rows


def equal_state(test, a, b):
    if isinstance(a, dict):
        test.assertEqual(set(a), set(b))
        for key in a:
            equal_state(test, a[key], b[key])
    elif isinstance(a, (tuple, list)):
        for va, vb in zip(a, b, strict=True):
            equal_state(test, va, vb)
    elif torch.is_tensor(a):
        test.assertEqual(a.device.type, "cpu")
        test.assertEqual(a.numpy().tobytes(), b.numpy().tobytes())
    else:
        test.assertEqual(a, b)


def v23_reference_loss(model, gs, ix, query, ref, iso):
    """Independent rendition of the archived r0 loss, including its solve order."""
    model.eval()
    ai, bi, _ = np.array_split(ix, 3)
    a, b = gs.pack(ai), gs.pack(bi)

    def jac(block):
        gain = torch.zeros(len(block[4]), 12, requires_grad=True)
        z = model(block, gain, fixed=True)
        return torch.autograd.grad(z.sum(), gain)[0].double().numpy()

    ja, jt = jac(a), jac(query)
    w = gs.w[ai].double().numpy()
    jt -= jt.mean(0)
    ga, gt = (ja.T * w) @ ja / w.sum(), jt.T @ jt / len(jt)
    inv = np.linalg.solve(np.linalg.cholesky(.25 * np.eye(12) + ga), np.eye(12))
    mat = inv @ gt @ inv.T
    val, vec = np.linalg.eigh((mat + mat.T) / 2)
    d = .25 * inv.T @ vec[:, -1]
    if iso:
        d = np.linalg.norm(d) * np.linalg.eigh((gt + gt.T) / 2)[1][:, -1]
    d = torch.tensor(d if val[-1] > 1e-12 else np.zeros(12), dtype=torch.float32)

    def ce(z):
        return (F.binary_cross_entropy_with_logits(z, gs.y[bi], reduction="none")
                * gs.w[bi]).mean()

    with torch.no_grad():
        zero, p, m = model(b), model(b, d), model(b, -d)
        debt = (torch.maximum(ce(p), ce(m)) - ce(zero)).clamp_min(0)
        trust = .0625 / (.0625 + 2 * debt)
        db = .5 * ((p - zero).square().mean() + (m - zero).square().mean())
    zero = model(query, fixed=True)
    p, m = model(query, d, True), model(query, -d, True)
    dt = .5 * ((p - zero).var(unbiased=False) + (m - zero).var(unbiased=False))
    risk = trust * torch.log1p(dt / (.0625 + db))
    guard = F.relu(.7 - (zero.var(unbiased=False) + 1e-6).sqrt()
                   / (ref.var(unbiased=False) + 1e-6).sqrt()).square()
    return risk, guard


class GinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.src, cls.tgt = graphs(18), graphs(9, 100)
        cls.y = (np.arange(len(cls.src)) % 3 == 0).astype(np.int64)
        # Each graph also carries one private type, OOV in its held-out probe.
        for i, g in enumerate(cls.src):
            g["nodes"][0] = 1000 + i
        ck = gin.fit_source(cls.src, cls.y, SEED, schedule=TINY)
        buf = io.BytesIO()
        torch.save(ck, buf)
        buf.seek(0)
        cls.ck = torch.load(buf, map_location="cpu", weights_only=True)
        cls.ctx = gin.prepare(cls.ck, cls.src, cls.y, cls.tgt)

    def test_u1_noncurrent_domains_and_metadata(self):
        def trial(domains):
            ck = gin.fit_source(domains[0], self.y, SEED, schedule=TINY)
            ctx = gin.prepare(ck, domains[0], self.y, domains[1])
            packed = ctx.source.blocks
            aux = dict(w=np.ones(len(self.tgt)), t=np.ones(len(self.tgt)))
            return ck, packed, ctx.student("S01", aux)[0].tobytes()

        domains = {0: copy.deepcopy(self.src), 1: copy.deepcopy(self.tgt), 2: graphs(4, 200)}
        base, packed, z = trial(domains)
        for g in domains[0] + domains[1]:
            g.update(path="/unrelated", family="changed", edge_labels=[-500])
        domains[2][0]["nodes"][0] = 10 ** 8
        for _ in range(2):
            ck, x, now = trial(domains)
            for key in ("stat", "warm", "probes", "S00", "S28", "curves"):
                equal_state(self, base[key], ck[key])
            equal_state(self, packed, x)
            self.assertEqual(z, now)
            domains.pop(2, None)
        old = copy.deepcopy(base)
        gin.prepare(base, self.src, self.y, graphs(13, 900))
        equal_state(self, old, base)

    def test_u2_encoding_edges_and_boundaries(self):
        rows = gin._raw(self.src)
        stat = gin._encoder(rows)
        rng = np.random.default_rng(68)
        rename = dict(zip(stat[0], rng.permutation(list(stat[0]))))
        changed = copy.deepcopy(self.src)
        for g in changed:
            g["nodes"] = [rename[t] for t in g["nodes"]]
            g["edges"] += [(j, i) for i, j in g["edges"]] + [(0, 0)]
            g["edge_labels"] = rng.permutation(len(g["edges"]))
        plain = gin._Graphs(rows, stat, "cpu")
        new = gin._raw(changed)
        newstat = gin._encoder(new)
        mapped = gin._Graphs(new, newstat, "cpu")
        model = gin.Model(len(stat[0])).eval()
        remap = copy.deepcopy(model)
        with torch.no_grad():
            for t, i in stat[0].items():
                remap.token.weight[newstat[0][rename[t]]].copy_(model.token.weight[i])
        self.assertTrue(torch.equal(gin._predict(model, plain)[0], gin._predict(remap, mapped)[0]))
        for n in (1, 2, 32, 33, 1500):
            g = dict(nodes=list(range(5000, 5000 + n)), edges=[], attr=[None] * n)
            raw = gin._raw([g])
            own = gin._encoder(raw)
            self.assertEqual(own[1:], (0., 1.))
            x = gin._Graphs(raw, stat, "cpu").blocks[0]
            self.assertEqual(x[1].shape, (n, 2))
            self.assertTrue(torch.all(x[0] == 0) and torch.all(x[1][:, 1] == 1))
            g["attr"][0] = 1e20
            x = gin._Graphs(gin._raw([g]), stat, "cpu").blocks[0]
            self.assertEqual(x[1][0].tolist(), [4., 0.])
            self.assertTrue(torch.isfinite(model(x)).all())
            info = gin._model_info(gin.Model(len(own[0])))
            self.assertEqual(info["params"], 100612 + 128 * (n + 1))
            self.assertEqual(info["active_params"], 100612 + 128 * n)

    def test_u3_profiles_and_trajectories(self):
        curves = self.ck["curves"]
        json.dumps([curves, self.ck["cost"], self.ctx.cost], allow_nan=False)
        self.assertEqual(len(curves), 2 * TINY[0] + TINY[1] + 2 * (TINY[0] - TINY[1]))
        for row in curves:
            self.assertEqual((row["depth"], row["width"], row["views"]), (3, 128, 1))
            self.assertEqual(row["val_loss"] is None, row["fold"] == 0)
            self.assertEqual(row["eff_rank"] is None, row["fold"] == 0)
        self.assertEqual(self.ctx.cost["target_probe_views"], 38)
        for key in ("S00", "S02", "S03", "S28"):
            z, logs, cost = self.ctx.student(key)
            self.assertTrue(np.isfinite(z).all())
            json.dumps([logs, cost], allow_nan=False)
            self.assertEqual([row["epoch"] for row in logs], [1, 2, 4])
            self.assertEqual(logs[0]["rel_body_movement"], 0.)
            self.assertGreater(logs[-1]["rel_body_movement"], 0.)
            self.assertEqual(cost["steps"] == 0, key in gin.SOURCE_ARMS)
            for row in logs:
                self.assertEqual(row["target_body_grad_norm"] is None, key in gin.SOURCE_ARMS)
                self.assertEqual(row["proxy_body_grad_norm"] is not None, key == "S28")
                self.assertEqual(row["risk"] is None, key == "S00")

    def test_a1_id_split_held_out_independence(self):
        ids = self.ck["ids"]
        first, second = self.ck["probes"]
        self.assertEqual(sorted(first["held_ids"] + second["held_ids"]), sorted(ids))
        self.assertTrue(set(first["held_ids"]).isdisjoint(second["held_ids"]))
        self.assertEqual(first["held_ids"], [i for i in ids if i in first["held_ids"]])
        source_ids = np.asarray(ids)
        rng = np.random.default_rng(SEED)
        for _ in range(self.ck["attempts"]):
            subset = rng.permutation(sorted(ids))[:len(ids) // 2]
        self.assertEqual(set(first["held_ids"]), set(subset))
        valid = np.isin(source_ids, first["held_ids"])
        for i in np.flatnonzero(valid):
            self.assertNotIn(1000 + i, first["stat"][0])
        other = self.y.copy()
        other[valid] = 1 - other[valid]
        # Explicitly fix the original split to isolate held-out labels.
        splits = gin._split(ids, self.y, SEED)
        with patch.object(gin, "_split", return_value=splits):
            check = gin.fit_source(self.src, other, SEED, schedule=TINY)
        equal_state(self, first, check["probes"][0])
        with self.assertRaises(ValueError):
            gin.prepare(self.ck, self.src[::-1], self.y, self.tgt)
        with self.assertRaises(ValueError):
            gin.prepare(self.ck, self.src, self.y, self.src[:2])
        with self.assertRaises(ValueError):
            gin.prepare(self.ck, self.src, self.y, self.tgt + self.tgt[:1])
        with self.assertRaises(ValueError):
            gin.fit_source(self.src, np.zeros(len(ids)), SEED, schedule=TINY)

    def test_a2_exact_multilayer_actions(self):
        probe = self.ck["probes"][0]
        model = gin.Model(len(probe["stat"][0])).eval()
        model.load_state_dict(probe["ema"])
        batch = gin._Graphs(gin._raw(self.tgt), probe["stat"], "cpu").blocks[0]
        token, attr, src, degree, sizes, _ = batch
        expected = self.ctx.folds[0]["ft"]
        self.assertTrue(torch.equal(model(batch), model(batch, torch.zeros(12))))
        for r in gin.RADII:
            self.assertEqual(expected[r].shape, (len(self.tgt), 7))
            for k in range(7):
                d = torch.zeros(3)
                if k:
                    d[(k - 1) // 2] = r if k % 2 else -r
                z = model(batch, d.repeat_interleave(4))
                self.assertTrue(torch.equal(z, torch.from_numpy(expected[r][:, k])))
                h, states = model.token(token) + model.attr(attr), []
                for l, layer in enumerate(model.layers):
                    own = (1 + model.eps[l]) * h
                    nbr = torch.stack([part.sum(0) for part in h[src].split(degree.tolist())])
                    u = layer((1 - d[l]) * own + (1 + d[l]) * nbr)
                    h = F.relu(u if l == 0 else u + .5 * h)
                    states.append(h)
                pooled = torch.stack([p.sum(0) / math.sqrt(len(p))
                                      for p in torch.cat(states, 1).split(sizes.tolist())])
                torch.testing.assert_close(z, model.head(pooled).flatten(), rtol=1e-5, atol=1e-5)

    def test_a6_stopped_gradients_and_full_denominator(self):
        pool = self.ctx.target
        n = pool.n
        model = gin.Model(len(self.ck["stat"][0])).eval()
        b = pool.blocks[0]
        f, h = model(b, features=True)
        weights = torch.zeros(n)
        weights[:2] = torch.tensor([1., .5])
        for key in ("S01", "S25", "S26"):
            data = {"w": weights.clone().requires_grad_()}
            if key == "S01":
                data["t"] = (f.detach() - 2.).requires_grad_()
            else:
                data.update(h=(h.detach() - 1.).requires_grad_(), scale=torch.tensor(3.))
                if key == "S25":
                    data["y"] = torch.full((n,), .6, requires_grad=True)
            aux = gin._targets(key, data, pool)
            model.zero_grad(set_to_none=True)
            parts = gin._student_loss(model, b, torch.arange(n), aux)
            if key == "S01":
                self.assertAlmostEqual(float(parts["step_loss"].detach()), 3. / n, places=6)
            else:
                self.assertAlmostEqual(float(parts["feature_loss"].detach()), 96. / n, places=5)
                self.assertEqual("label_loss" in parts, key == "S25")
            sum(parts.values()).backward()
            self.assertTrue(all(v.grad is None for v in data.values()))
            self.assertTrue(all(p.grad is None for p in model.head.parameters()))
            self.assertGreater(float(sum(p.grad.abs().sum() for p in model.body())), 0.)
            z, rows, _ = self.ctx.student(key, data)
            self.assertTrue(np.isfinite(z).all())
            self.assertGreater(rows[0]["target_body_grad_norm"], 0.)

    def test_a7_zero_equivalence_restore_and_order(self):
        n = len(self.tgt)
        before = copy.deepcopy(self.ck["warm"])
        z, _, _ = self.ctx.student("S00")
        zeros = dict(w=np.zeros(n), t=np.zeros(n))
        active = dict(w=np.ones(n), t=np.full(n, 2.))
        # Exercise actual auxiliary training first, without the S00 shortcut.
        for values, lam in ((zeros, .15), (active, 0.)):
            aux = gin._targets("S01", values, self.ctx.target)
            score, logs, cost = self.ctx._continue("S01", aux, lam)
            self.assertEqual(z.tobytes(), score.tobytes())
            self.assertGreater(cost["steps"], 0)
            self.assertTrue(all(r["target_body_grad_norm"] == 0 for r in logs))
        score, logs, cost = self.ctx.student("G000", zeros, .05)
        self.assertEqual(cost["alias"], "S00")
        self.assertEqual(z.tobytes(), score.tobytes())
        self.assertTrue(all(row["step_loss"] == 0 for row in logs))
        z1, curves, _ = self.ctx.student("S01", active)
        self.assertNotEqual(z.tobytes(), z1.tobytes())
        self.ctx.student("S03")
        fresh = gin.prepare(self.ck, self.src, self.y, self.tgt)
        z2, again, _ = fresh.student("G166", active)
        self.assertEqual(z1.tobytes(), z2.tobytes())
        self.assertEqual(curves, [dict(row, role="S01") for row in again])
        equal_state(self, before, self.ck["warm"])
        temp = self.ctx.temperature
        self.assertGreater(temp, 0.)
        self.assertTrue(np.array_equal(z >= 0, z / temp >= 0))
        self.assertTrue(np.array_equal(np.argsort(z), np.argsort(z / temp)))
        self.assertEqual(gin._temperature(np.zeros(len(self.y)), self.y), 1.)

    def test_a7_v23_reference_and_replay(self):
        ctx = self.ctx
        source = ctx.source
        for epoch in range(75):
            expected = .0005 * min(1., (epoch + 1) / 3) * (
                .55 + .45 * math.cos(math.pi * epoch / 74))
            self.assertEqual(gin._lr(epoch, 75), expected)
        for key in ("S00", "S02", "S03", "S28"):
            torch.manual_seed(SEED)
            model = gin.Model(len(self.ck["stat"][0]))
            ema = copy.deepcopy(model).requires_grad_(False)
            opt = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.0001, foreach=False)
            pool = source if key == "S28" else ctx.target
            rng = np.random.default_rng([SEED, 371])
            stream = itertools.chain.from_iterable(rng.permutation(pool.n) for _ in range(10))
            total, warm = TINY
            for epoch in range(total):
                if epoch == warm:
                    equal_state(self, model.state_dict(), self.ck["warm"]["model"])
                    equal_state(self, opt.state_dict(), self.ck["warm"]["optimizer"])
                    equal_state(self, ema.state_dict(), self.ck["warm"]["ema"])
                    torch.manual_seed(SEED + 73001)
                    ref = gin._predict(model, pool)[0]
                opt.param_groups[0]["lr"] = gin._lr(epoch, total)
                model.train()
                ix = np.random.default_rng([SEED, epoch, 175]).permutation(source.n)
                opt.zero_grad(set_to_none=True)
                z = model(source.pack(ix))
                loss = (F.binary_cross_entropy_with_logits(
                    z, source.y[ix], reduction="none") * source.w[ix]).mean()
                if epoch >= warm and key != "S00":
                    u = np.array_split(ix, 3)[2]
                    if key != "S28":
                        u = np.array(list(itertools.islice(stream, len(u))))
                    batch = pool.pack(u)
                    risk, guard = v23_reference_loss(model, source, ix, batch, ref[u], key == "S03")
                    observed = gin._v23_loss(model, source, ix, batch, ref[u], key == "S03")
                    self.assertTrue(torch.equal(risk, observed["risk"]))
                    self.assertTrue(torch.equal(guard, observed["guard"]))
                    loss = loss + .15 * (risk + guard)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    for a, p in zip(ema.parameters(), model.parameters()):
                        a.lerp_(p, .04)
            want = gin._predict(ema, ctx.target)[0].numpy()
            self.assertEqual(want.tobytes(), ctx.student(key)[0].tobytes())


if __name__ == "__main__":
    unittest.main()
