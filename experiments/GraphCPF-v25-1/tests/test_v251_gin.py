"""Synthetic fixtures only. Run on the remote acceptance host."""
import copy
import io
import json
import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F

import v251_gin as gin


SEED = 3405


def graphs(n, offset=0):
    rows = []
    for i in range(n):
        k = i % 6 + 1
        rows.append(dict(gid=offset+i, nodes=[(i+j) % 7 for j in range(k)],
                         attr=[None if j % 2 else float(j-i) for j in range(k)],
                         edges=[(j, j+1) for j in range(k-1)], edge_labels=list(range(k-1))))
    return rows


def same(test, a, b):
    if isinstance(a, dict):
        test.assertEqual(set(a), set(b))
        for k, v in a.items():
            same(test, v, b[k])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            same(test, x, y)
    elif torch.is_tensor(a):
        test.assertEqual(a.shape, b.shape)
        test.assertEqual(a.dtype, b.dtype)
        test.assertEqual(a.numpy().tobytes(), b.numpy().tobytes())
    else:
        test.assertEqual(a, b)


class GinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.src, cls.tgt = graphs(13), graphs(7, 100)
        cls.y = (np.arange(len(cls.src)) % 4 == 0).astype(np.int64)
        buf = io.BytesIO()
        torch.save(gin.fit_source(cls.src, cls.y, SEED), buf)
        buf.seek(0)
        cls.ck = torch.load(buf, map_location="cpu", weights_only=True)
        cls.stat = cls.ck["stat"]
        cls.data = gin.make_graphs(cls.src, cls.stat)

    def test_noncurrent_domains_and_renaming(self):
        domains = {0: copy.deepcopy(self.src), 1: copy.deepcopy(self.tgt), 2: graphs(5, 200)}
        domains[2][0]["nodes"][0] = 10**10
        names = dict(zip(range(7), np.random.default_rng(17).permutation(7) + 1000))
        for g in domains[0] + domains[1]:
            g.update(path="/elsewhere", name="renamed", gid=g["gid"] + 500)
            g["nodes"] = [names[t] for t in g["nodes"]]
            g["edges"] += [(v, u) for u, v in g["edges"]] + [(0, 0)]
            g["edge_labels"] = [10000 - j for j in range(len(g["edges"]))]
        base = gin.load_model(self.ck, "A75")
        target = gin.make_graphs(self.tgt, self.stat)
        dirs = gin.directions(base, self.data, self.y)
        for _ in range(2):
            ck = gin.fit_source(domains[0], self.y, SEED)
            stat = ck["stat"]
            self.assertEqual(stat[0], {names[t]: i for t, i in self.stat[0].items()})
            self.assertEqual(stat[1:], self.stat[1:])
            same(self, self.ck["states"], ck["states"])
            same(self, self.ck["curves"], ck["curves"])
            src = gin.make_graphs(domains[0], stat)
            tgt = gin.make_graphs(domains[1], stat)
            same(self, self.data.blocks, src.blocks)
            same(self, target.blocks, tgt.blocks)
            model = gin.load_model(ck, "A75")
            d = gin.directions(model, src, self.y)
            same(self, dirs, d)
            np.testing.assert_array_equal(gin.jvp(base, target, dirs), gin.jvp(model, tgt, d))
            domains.pop(2, None)

    def test_encoding_capacity_and_fixed_backbone(self):
        rows = [dict(nodes=[13, 13, -2], attr=[1., 3., None], edges=[])]
        stat = gin.fit_stat(rows)
        self.assertEqual(stat, ({13: 1, -2: 2}, 2., 1.))
        model = gin.Model(2).eval()
        self.assertTrue(torch.all(model.token.weight[0] == 0))
        self.assertEqual([layer.residual for layer in model.layers], [0., .5, .5])
        for layer in model.layers:
            self.assertEqual((layer.eps.item(), layer.drop.p), (0., .15))
        for n in (1, 2, 32, 33, 96, 97, 1500):
            row = dict(nodes=list(range(5000, 5000+n)), attr=[None]*n, edges=[])
            own = gin.fit_stat([row])
            self.assertEqual(own[1:], (0., 1.))
            info = gin._model_info(gin.Model(len(own[0])))
            self.assertEqual(info["params"], 100612 + 128 * (n + 1))
            self.assertEqual(info["active_params"], 100612 + 128 * n)
            x = gin.make_graphs([row], stat).blocks[0]
            self.assertTrue(torch.all(x[0] == 0))
            self.assertEqual(x[1].shape, (n, 2))
            self.assertTrue(torch.all(x[1][:, 0] == 0) and torch.all(x[1][:, 1] == 1))
            row["attr"] = [1e8 if i % 2 == 0 else -1e8 for i in range(n)]
            b = gin.make_graphs([row], stat).blocks[0]
            self.assertEqual(b[1][0].tolist(), [4., 0.])
            if n >= 2:
                self.assertEqual(b[1][1].tolist(), [-4., 0.])
            self.assertTrue(torch.isfinite(model(b)).all())
        self.assertEqual(stat, ({13: 1, -2: 2}, 2., 1.))

    def test_forward_and_curve_contract(self):
        ck = self.ck
        self.assertEqual(set(ck), {"seed", "schedule", "stat", "states", "curves", "cost"})
        self.assertEqual(ck["schedule"], (75, 25))
        self.assertEqual(set(ck["states"]), {"A75", "O75", "A25", "O25"})
        self.assertEqual([r["epoch"] for r in ck["curves"]], [1, 25, 50, 75])
        json.dumps([ck["cost"], ck["curves"]], allow_nan=False)
        self.assertEqual(ck["cost"]["steps"], 75)
        for row in ck["curves"]:
            self.assertEqual((row["depth"], row["width"], row["views"]), (3, 128, 1))
            self.assertEqual(row["role"], "online")
            self.assertTrue(all(v is None for k, v in row.items() if k.startswith("val_")))
            self.assertGreater(row["eff_rank"], 0)
            self.assertTrue(-1 <= row["mean_cosine"] <= 1)
        model = gin.load_model(ck, "A75").double()
        typ, val, src, degree, sizes, _ = self.data.blocks[0]
        h = model.token(typ) + model.attr(val.double())
        states = []
        for layer, gamma in zip(model.layers, (0., .5, .5), strict=True):
            nbr = torch.stack([part.sum(0) for part in h[src].split(degree.tolist())])
            u = (1 + layer.eps) * h + nbr
            h = F.relu(layer.ln(layer.b(F.relu(layer.a(u)))) + gamma * h)
            states.append(h)
        expected = torch.stack([p.sum(0) / math.sqrt(len(p))
                                for p in torch.cat(states, 1).split(sizes.tolist())])
        z, f = gin.evaluate(model, self.data)
        self.assertEqual((z.shape, f.shape), ((len(self.y), 384), (len(self.y),)))
        np.testing.assert_allclose(z, expected.detach().numpy(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(f, model.head(expected).detach().flatten().numpy(),
                                   rtol=1e-10, atol=1e-10)

    def test_shuffle_balance_online_and_ema_replay(self):
        for n in (3, 96, 97, 192, 193):
            batches = gin._order(n, SEED, 1)
            self.assertEqual(len(batches), math.ceil(n / 96))
            self.assertLessEqual(np.ptp([len(b) for b in batches]), 1)
            np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(n))
        torch.manual_seed(SEED)
        model = gin.Model(len(self.stat[0]))
        avg = copy.deepcopy(model).requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.0001, foreach=False)
        y = torch.from_numpy(self.y).float()
        weights = torch.tensor([len(y) / (2 * int((y == v).sum())) for v in y])
        for e in range(1, 76):
            opt.param_groups[0]["lr"] = .0005 * min(1., e/3) * (
                .55 + .45 * math.cos(math.pi * (e-1) / 74))
            ix = np.random.default_rng([SEED, e-1, 175]).permutation(len(y))
            opt.zero_grad(set_to_none=True)
            f = model(self.data.pack(ix))
            loss = F.binary_cross_entropy_with_logits(f, y[ix], weight=weights[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for p, q in zip(avg.parameters(), model.parameters(), strict=True):
                    p.lerp_(q, .04)
            if e in (25, 75):
                same(self, model.state_dict(), self.ck["states"][f"O{e}"])
                same(self, avg.state_dict(), self.ck["states"][f"A{e}"])
                _, logits = gin.evaluate(model, self.data)
                losses = np.logaddexp(0., logits * (1 - 2 * self.y))
                balanced = .5 * sum(losses[self.y == c].mean() for c in (0, 1))
                row = next(r for r in self.ck["curves"] if r["epoch"] == e)
                self.assertAlmostEqual(row["train_loss"], balanced)
                model.train()

    def test_equal_graph_gradient_and_raw_jvp(self):
        model = gin.load_model(self.ck, "A75").double()
        src = gin.make_graphs(graphs(99), self.stat)
        y = (np.arange(src.n) % 5 == 0).astype(np.float64)
        dirs = gin.directions(model, src, y)
        f = torch.cat([model(b) for b in src.blocks])
        loss = F.binary_cross_entropy_with_logits(f, torch.from_numpy(y))
        grads = torch.autograd.grad(loss, list(model.layers.parameters()))
        for d, grad in zip((v for r in dirs for v in r.values()), grads, strict=True):
            torch.testing.assert_close(d, -grad, rtol=1e-10, atol=1e-10)
        j = gin.jvp(model, src, dirs)
        self.assertEqual((j.shape, j.dtype), ((src.n, 3), np.float64))
        norm2 = [sum(float(v.square().sum()) for v in r.values()) for r in dirs]
        np.testing.assert_allclose((y - f.sigmoid().detach().numpy()) @ j / src.n, norm2,
                                   rtol=1e-10, atol=1e-10)
        tgt = gin.make_graphs(self.tgt, self.stat)
        jt = gin.jvp(model, tgt, dirs)
        scores = model(tgt.blocks[0])
        for i, score in enumerate(scores):
            for l, (layer, r) in enumerate(zip(model.layers, dirs, strict=True)):
                grad = torch.autograd.grad(score, list(layer.parameters()), retain_graph=True)
                want = sum(float((g*d).sum()) for g, d in zip(grad, r.values(), strict=True))
                self.assertAlmostEqual(jt[i, l], want, places=9)
        for l in range(3):
            step = 1e-7 / max(1., math.sqrt(norm2[l]))
            z = []
            for sign in (-1, 1):
                trial = copy.deepcopy(model)
                gin.move(trial, dirs, sign * step * np.eye(3)[l])
                for name in ("token", "attr", "head"):
                    same(self, getattr(trial, name).state_dict(), getattr(model, name).state_dict())
                z.append(gin.evaluate(trial, tgt)[1])
            np.testing.assert_allclose((z[1] - z[0]) / (2*step), jt[:, l],
                                       rtol=2e-6, atol=2e-7)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_reject_invalid_input_and_nonfinite_state(self):
        for y in (self.y[:-1], np.zeros(len(self.y)), self.y + 1):
            with self.assertRaises(ValueError):
                gin.fit_source(self.src, y, SEED)
        for bad in (dict(attr=[np.inf]), dict(attr=[]), dict(edges=[(0, 1)])):
            with self.assertRaises(ValueError):
                gin.make_graphs([dict(self.src[0], **bad)], self.stat)
        model = gin.load_model(self.ck, "A25")
        with torch.no_grad():
            model.head.bias.fill_(float("nan"))
        with self.assertRaises(ValueError):
            gin.evaluate(model, self.data)


if __name__ == "__main__":
    unittest.main()
