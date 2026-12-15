"""K=0 fork boundary. The launcher receives identifiers and commitments only."""

from checks import *
from ledger import validate, render, SCORES

COUNT = C["predictions"]


def batches(name, fn, items, cuda=True):
    width = len(cards()) if cuda else 2
    results = []
    for start in range(0, len(items), width):
        selected = inventory() if cuda else [None] * width
        jobs = [
            (name + str(k), card, lambda k=k: fn(k))
            for k, card in zip(items[start : start + width], selected)
        ]
        results.extend(launch(jobs))
    return results


def private_dir(p):
    require(
        p.is_absolute()
        and p.resolve() == p
        and p.is_dir()
        and stat.S_IMODE(p.stat().st_mode) == 0o700
        and p.owner() == Path.home().owner(),
        str(p),
    )


def create(p):
    require(p.is_absolute() and p.resolve() == p)
    p.mkdir(mode=0o700)
    private_dir(p)
    return p


def records(path, ids, n):
    require(len(set(ids)) == len(ids) and all(type(j) == int and 0 <= j < n for j in ids))
    with regular(path).open("rb", buffering=0) as f:
        require(os.fstat(f.fileno()).st_size == 2 * n, "record length")
        rows = [os.pread(f.fileno(), 2, 2 * j) for j in ids]
    codes = {f"{c}\n".encode(): i for i, c in enumerate(C["graph_classes"])}
    require(all(x in codes for x in rows), "record encoding")
    return bytes(codes[x] for x in rows)


def synthetic_ids(s):
    return [8 * s + j for j in (3, 1, 0, 2, 5, 7, 4, 6)]


class Flow:
    def __init__(self, receipt, lock, synthetic=False, cuda=True):
        self.lock = lock
        self.code = snapshot()
        require(sha(encode(self.code)) == lock, "review mismatch")
        self.receipt = receipt
        self.synthetic = synthetic
        self.cuda = cuda
        self.device = "cuda" if cuda else "cpu"
        require(
            receipt.is_absolute()
            and receipt.resolve() == receipt
            and (
                (synthetic and receipt.is_relative_to(ROOT / "results")) or not receipt.is_relative_to(REPO)
            )
            and not receipt.is_relative_to(RAWROOT)
        )
        self.repo = receipt.parent / "reports" if synthetic else ROOT / "reports" / ID
        require(receipt.name not in ("", ".", ".."))
        self.work = receipt.parent / "work" if synthetic else ROOT / "results" / ID / receipt.name
        self.raw = receipt.parent / "fixture.txt" if synthetic else RAW
        self.steps = 2 if synthetic else 200
        self.ids = [synthetic_ids(s) if synthetic else roster(s) for s in D]
        self.n = sum(map(len, self.ids))
        coverage(self.ids, self.n)
        self.files = {}
        self.chain = {}

    def shard(self, s):
        return self.work / f"labels{s}/private"

    def graph(self, s):
        return graph_files(self.work / "graphs", s)

    def setup(self, perturb=None):
        create(self.receipt)
        for p in (self.repo, self.work):
            require(p.parent.resolve() == p.parent)
            p.parent.mkdir(parents=True, exist_ok=True)
            create(p)
        if self.synthetic:
            publish(
                self.raw,
                b"".join(f"{C['graph_classes'][(j%2)^int(j//8==perturb)]}\n".encode() for j in range(32)),
            )
        out = create(self.work / "graphs")
        hashes = one("prepare-graphs", lambda: prepare_graphs(out, self.ids, self.synthetic, self.raw))
        self.files.update({f"graphs/{s}.pt": hashes[str(s)] for s in D})
        for s in D:
            for name in ("labels", "weights", "src"):
                create(self.work / f"{name}{s}")
        for s, t in DIRS:
            create(self.work / f"pair{s}{t}")
        create(self.work / "score")

    def protect(self, allowed, out=(), cuda=False, late=()):
        protected = [self.raw, RAW, *OLD, *PRIVATE, *INPUT]
        for s in D:
            protected.extend(
                [
                    self.graph(s),
                    self.shard(s),
                    self.work / f"src{s}/0.state",
                    self.work / f"weights{s}/0.pt",
                ]
            )
        denied = [
            p
            for p in protected
            if p.exists() and p not in late and not any(p.is_relative_to(d) for d in out)
        ]
        return guard(allowed, denied, out, cuda, late)

    def commit(self, stage, data):
        require(snapshot() == self.code)
        for k, h in self.chain.items():
            get(self.receipt / k, h)
        self.chain[stage] = publish(
            self.receipt / stage,
            encode(dict(dataset=ID, snapshot=self.lock, previous=self.chain, stage=stage, data=data)),
        )
        print("receipt", stage, self.chain[stage], flush=True)

    def prepare(self, s):
        out = self.shard(s).parent
        self.protect([self.raw] + ([] if self.synthetic else [index(s)]), [out])
        ids = synthetic_ids(s) if self.synthetic else roster(s)
        require(ids == self.ids[s])
        private_dir(out)
        h = publish(self.shard(s), records(self.raw, ids, self.n))
        return dict(source=s, ids=sha(encode(ids)), digest=h)

    def sanitize(self, s):
        out = self.work / f"weights{s}"
        self.protect([] if self.synthetic else [weight(a, i, s) for a in HIST for i in I], [out])
        result = {}
        for i in I:
            w = {
                a: (
                    Model(a, i, fixture(self.ids[s])).state_dict()
                    if self.synthetic
                    else extract(a, i, s, self.ids[s])
                )
                for a in HIST
            }
            result[f"weights{s}/{i}.pt"] = publish(out / f"{i}.pt", blob(w))
        return result

    def compute(self, task):
        s, t = task
        source = t is None
        prefix = f"src{s}" if source else f"pair{s}{t}"
        out = self.work / prefix
        if source:
            allowed = [self.shard(s), self.graph(s), *(self.work / f"weights{s}/{i}.pt" for i in I)]
        else:
            require("source" in self.chain and (s, t) in DIRS)
            allowed = [self.graph(t), *(self.work / f"src{s}/{i}.state" for i in I)]
        # Only this source's preparation commitment is needed during fitting.
        self.prepared = {s: self.prepared[s]} if source else {}
        self.chain = {}
        self.files = {k: v for k, v in self.files.items() if self.work / k in allowed}
        probes = self.protect(allowed, [out], source and self.cuda)
        private_dir(out)
        d = s if source else t
        rows = domain(self.graph(d), self.files[f"graphs/{d}.pt"], self.ids[d])
        if source:
            private_dir(self.shard(s).parent)
            require(stat.S_IMODE(self.shard(s).stat().st_mode) == 0o600)
            prep = self.prepared[s]
            require(prep["source"] == s and prep["ids"] == sha(encode(self.ids[s])))
            y = np.array(list(get(self.shard(s), prep["digest"])), dtype=float)
            require(len(y) == len(rows) and set(y) == {0, 1})
        hashes = {}
        for i in I:
            k = f"weights{s}/{i}.pt" if source else f"src{s}/{i}.state"
            weights = load(self.work / k, self.files[k])
            diagnostics = {}
            states = {}
            margin = {}
            for a in C["arms"]:
                start = monotonic()
                net = Model(a, i, rows if source else None)
                if source:
                    order = schedule(i, s, len(rows), self.steps)
                    diag = dict(
                        parameters=sum(p.numel() for p in net.parameters()),
                        initial=sha(blob(net.state_dict())),
                        batch_order=sha(order.tobytes()),
                        reconstructed=a in HIST,
                    )
                    if a in HIST:
                        net.load_state_dict(weights[a])
                    else:
                        diag.update(train(net, rows, y, order, self.device))
                    b, r0, diag["message"] = forward(net.freeze(), rows)
                    linear, diag["linear"] = fit(b, y)
                    states[a] = dict(model=net.state_dict(), linear=linear)
                else:
                    net.load_state_dict(weights[a]["model"])
                    b, r0, _ = forward(net.freeze(), rows)
                    z = predict(b, r0, weights[a]["linear"])
                    margin.update({a + "." + key: v for key, v in z.items()})
                    diag = dict(
                        quantiles={
                            key: np.quantile(v, [0, 0.1, 0.5, 0.9, 1]).tolist() for key, v in z.items()
                        }
                    )
                diag["elapsed"] = monotonic() - start
                diagnostics[a] = diag
            if source:
                hashes[f"{prefix}/{i}.state"] = publish(out / f"{i}.state", blob(states))
            else:
                row = dict(
                    unit=unit(i, s, t),
                    ids=self.ids[t],
                    source_ids=self.ids[s],
                    edges=[edge_count(r) for r in rows],
                    margin=margin,
                )
                validate(row, (i, s, t), self.ids)
                hashes[f"{prefix}/{i}.pred"] = publish(out / f"{i}.pred", encode(row))
            hashes[f"{prefix}/{i}.diag"] = publish(out / f"{i}.diag", encode(diagnostics))
        return dict(files=hashes, probes=probes)

    def audit_states(self, s):
        # A source-local audit returns only the number of checked commitments.
        own = [
            k
            for k in self.files
            if k.startswith((f"graphs/{s}.pt", f"weights{s}/", f"src{s}/", f"pair{s}"))
        ]
        self.protect([self.shard(s), *[self.work / k for k in own]])
        get(self.shard(s), self.prepared[s]["digest"])
        for k in own:
            get(self.work / k, self.files[k])
        return len(own)

    def audit(self, count):
        results = launch([(f"audit{s}", None, lambda s=s: self.audit_states(s)) for s in D])
        require(results == [count] * 4, "incomplete source commitments")

    def run(self):
        self.setup()
        sanitized = launch([(f"weights{s}", None, lambda s=s: self.sanitize(s)) for s in D])
        for result in sanitized:
            self.files.update(result)
        self.prepared = launch([(f"prepare{s}", None, lambda s=s: self.prepare(s)) for s in D])
        self.commit("prepare", self.prepared)
        print("Landlock prepare, source and blind probes enforced", flush=True)
        for phase, tasks in [
            ("source", [(s, None) for s in D]),
            ("blind", [(s, (s + offset) % 4) for offset in (1, 2, 3) for s in D]),
        ]:
            for item in batches(phase, self.compute, tasks, phase == "source" and self.cuda):
                self.files.update(item["files"])
                print(phase, "Landlock", item["probes"], flush=True)
            if phase == "source":
                require(len(self.files) == 40)
                self.audit(10)
                self.commit("source", self.files)
                print("SOURCE READY", self.chain["source"], flush=True)
        self.audit(28)
        require(len(self.files) == 112)
        self.commit("units", self.files)
        freeze = one("freeze", self.freeze)
        self.commit("freeze", freeze)
        blind = freeze["blind"]
        print("BLIND FREEZE", blind, flush=True)
        score = one("score", lambda: self.score(blind, False))
        manifest = get(self.work / "score" / "diagnostic_manifest.json", score["digest"])
        files = json.loads(manifest)["files"]
        require(set(files) == set(SCORES))
        for k in SCORES:
            publish(self.repo / k, get(self.work / "score" / k, files[k]))
        publish(self.repo / "diagnostic_manifest.json", manifest)
        self.commit("score", score)
        print("SCORED", blind, f"units=36 predictions={COUNT}", flush=True)
        self.verify(blind)
        return blind

    def manifest(self, diagnostics):
        return dict(
            run=dict(snapshot=self.code, dataset=ID, synthetic=self.synthetic, steps=self.steps),
            ids=self.ids,
            receipts={k: self.chain[k] for k in ("prepare", "source", "units")},
            files=self.files,
            diagnostics=diagnostics,
            units=36,
            predictions=COUNT,
            outputs=C["keys"],
            assets={k: C[k] for k in ("private_sha256", "raw_sha256", "pins")},
        )

    def payload(self):
        rows = {}
        for key in KEYS:
            name = unit(*key)
            k = f"pair{key[1]}{key[2]}/{key[0]}.pred"
            rows[name] = read(self.work / k, self.files[k])
            validate(rows[name], key, self.ids)
        return rows

    def freeze(self):
        allowed = [self.work / k for k in self.files if k.endswith((".diag", ".pred"))]
        print("blind coordinator Landlock", self.protect(allowed, [self.repo]), flush=True)
        self.payload()
        diagnostics = {k: read(self.work / k, h) for k, h in self.files.items() if k.endswith(".diag")}
        require(len(diagnostics) == 48)
        summary = dict(
            new=C["new_fits"], linear=C["lr_fits"], historical=len(PRIVATE), errors=0, states=diagnostics
        )
        h = publish(self.repo / "diagnostic_summary.json", encode(summary))
        b = publish(self.repo / "blind_manifest.json", encode(self.manifest(h)))
        return dict(blind=b, diagnostics=h)

    def score(self, blind, verify):
        stages = ["prepare", "source", "units", "freeze"] + (["score"] if verify else [])
        reports = ["blind_manifest.json", "diagnostic_summary.json"] + (
            [*SCORES, "diagnostic_manifest.json"] if verify else []
        )
        allowed = (
            [self.receipt / k for k in stages]
            + [self.repo / k for k in reports]
            + [self.work / k for k in self.files]
        )
        allowed.extend((ROOT / k).resolve() for k in self.code)
        allowed.append(ENTRY)
        if not self.synthetic:
            allowed.extend([*OLD, *(index(s) for s in D)])
        self.protect(allowed, [] if verify else [self.work / "score"], late=[self.raw])
        private_dir(self.receipt)
        require(self.code == snapshot() and sha(encode(self.code)) == self.lock)
        chain = {}
        data = {}
        for k in stages:
            raw = get(self.receipt / k, self.chain[k])
            r = json.loads(raw)
            require(
                encode(r) == raw
                and r["previous"] == chain
                and r["stage"] == k
                and r["dataset"] == ID
                and r["snapshot"] == self.lock
            )
            chain[k] = sha(raw)
            data[k] = r["data"]
        require(
            data["units"] == self.files
            and data["source"]
            == {k: h for k, h in self.files.items() if k.startswith(("src", "weights", "graphs"))}
        )
        expected = {f"weights{s}/{i}.pt" for s in D for i in I}
        expected.update(f"src{s}/{i}.{ext}" for s in D for i in I for ext in ("diag", "state"))
        expected.update(f"pair{s}{t}/{i}.{ext}" for i, s, t in KEYS for ext in ("diag", "pred"))
        expected.update(f"graphs/{s}.pt" for s in D)
        require(set(self.files) == expected and len(data["prepare"]) == 4)
        require(
            data["freeze"] == dict(blind=blind, diagnostics=digest(self.repo / "diagnostic_summary.json"))
        )
        require(
            read(self.repo / "blind_manifest.json", blind) == self.manifest(data["freeze"]["diagnostics"])
        )
        for k, h in self.files.items():
            get(self.work / k, h)
        rows = self.payload()
        if verify:
            doc = read(self.repo / "diagnostic_manifest.json", data["score"]["digest"])
            require(
                doc
                == dict(
                    blind_sha256=blind,
                    units=36,
                    predictions=COUNT,
                    files={k: digest(self.repo / k) for k in SCORES},
                )
            )
        for s in D:
            require(self.ids[s] == (synthetic_ids(s) if self.synthetic else roster(s)))
            require(
                data["prepare"][s]["source"] == s and data["prepare"][s]["ids"] == sha(encode(self.ids[s]))
            )
        print("validated before evaluation", flush=True)
        labels = []
        for s in D:
            b = records(self.raw, self.ids[s], self.n)
            require(sha(b) == data["prepare"][s]["digest"], "label commitment")
            labels.append(np.array(list(b)))
        files = render(
            rows,
            labels,
            self.synthetic,
            read(self.repo / "diagnostic_summary.json", data["freeze"]["diagnostics"]),
        )
        files["diagnostic_manifest.json"] = encode(
            dict(
                blind_sha256=blind, units=36, predictions=COUNT, files={k: sha(b) for k, b in files.items()}
            )
        )
        for k, b in files.items():
            if verify:
                require(get(self.repo / k) == b, "rescore " + k)
            else:
                publish(self.work / "score" / k, b)
        return dict(digest=sha(files["diagnostic_manifest.json"]))

    def verify(self, blind):
        if not self.chain:
            private_dir(self.receipt)
            self.files = read(self.repo / "blind_manifest.json", blind)["files"]
            self.chain = {
                k: digest(self.receipt / k) for k in ("prepare", "source", "units", "freeze", "score")
            }
            archive = read(self.repo / "archive.json")
            require(
                archive["blind_sha256"] == blind
                and archive["snapshot"] == self.lock
                and archive["score_receipt"] == self.chain["score"]
            )
        result = one("verify", lambda: self.score(blind, True))
        require(result == read(self.receipt / "score", self.chain["score"])["data"])
        print("INDEPENDENT VERIFY", blind, f"units=36 predictions={COUNT} rescored=True", flush=True)

    def archive(self, blind, log):
        record = dict(
            snapshot=self.lock,
            blind_sha256=blind,
            diagnostic_sha256=digest(self.repo / "diagnostic_manifest.json"),
            reports=str(self.repo.relative_to(ROOT)),
            log=str(log.relative_to(ROOT)),
            score_receipt=self.chain["score"],
            files={
                str(p.relative_to(ROOT)): digest(p) for p in (log, self.repo / "diagnostic_summary.json")
            },
        )
        publish(self.repo / "archive.json", encode(record))
