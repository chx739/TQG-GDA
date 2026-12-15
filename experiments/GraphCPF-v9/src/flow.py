"""K=0 fork boundary. The launcher receives identifiers and commitments only."""

from bench import *
from ledger9 import validate, render, expit, ARMS

SCORES = ["results_units.json", "results_aggregate.json", "REPORT.md", "scored_diagnostics.json"]
(OLD,) = [p for p in PUBLIC if p.name == "results_units.json"]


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
    require(all(x in (b"0\n", b"1\n") for x in rows), "record encoding")
    return bytes(int(x) for x in rows)


def train_one(S, T, y, i, s, steps):
    return core.fit(S, T, y, (C["dataset_code"], i, s), steps)


def state_summary(state):
    return {k: state[k] for k in ["counts", "diag", "peak"]}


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
            and not receipt.is_relative_to(REPO)
            and not receipt.is_relative_to(RAWROOT)
        )
        self.repo = receipt.parent / "reports" if synthetic else ROOT / "reports" / ID
        require(receipt.name not in ("", ".", ".."))
        self.work = receipt.parent / "work" if synthetic else ROOT / "results" / ID / receipt.name
        self.raw = receipt.parent / "fixture.txt" if synthetic else RAW
        self.steps = 3 if synthetic else 800
        self.ids = [synthetic_ids(s) if synthetic else roster(s) for s in D]
        self.n = sum(map(len, self.ids))
        coverage(self.ids, self.n)
        self.files = {}
        self.chain = {}

    def shard(self, s):
        return self.work / f"labels{s}/private"

    def graph(self, s, target=False):
        return self.work / f"g{s}-{int(target)}" if self.synthetic else pack(s, target)

    def setup(self, perturb=None):
        create(self.receipt)
        for p in (self.repo, self.work):
            require(p.parent.resolve() == p.parent)
            p.parent.mkdir(parents=True, exist_ok=True)
            create(p)
        if self.synthetic:
            publish(self.raw, b"".join(f"{(j%2)^int(j//8==perturb)}\n".encode() for j in range(32)))
            for s in D:
                for role in (False, True):
                    publish(self.graph(s, role), encode(self.ids[s]))
        for s in D:
            for name in ("labels", "weights", "src"):
                create(self.work / f"{name}{s}")
        for s, t in DIRS:
            create(self.work / f"pair{s}{t}")
        create(self.work / "merged")
        create(self.work / "score")

    def protect(self, allowed, out=(), cuda=False, late=()):
        protected = [self.raw, RAW, OLD, history(0, 0, 1), *INPUT]
        for s in D:
            protected.extend(
                [
                    self.graph(s),
                    self.graph(s, True),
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
        self.protect([] if self.synthetic else [p for i in I for p in weights(i, s)], [out])
        result = {}
        for i in I:
            w = extract(i, s, self.ids[s], self.synthetic)
            networks(w)
            path = out / f"{i}.pt"
            result[str(path.relative_to(self.work))] = publish(path, blob(w))
        return result

    def domain(self, s, target=False):
        if self.synthetic:
            require(read(self.graph(s, target)) == self.ids[s])
            return fixture(self.ids[s])
        return graphs(s, self.ids[s], target)

    def compute(self, task):
        s, t = task
        src = t is None
        prefix = f"src{s}" if src else f"pair{s}{t}"
        out = self.work / prefix
        allowed = [self.shard(s), self.graph(s)] + [self.work / f"weights{s}/{i}.pt" for i in I]
        if not src:
            allowed.extend([self.graph(t, True), *(self.work / f"src{s}/{i}.state" for i in I)])
        probes = self.protect(allowed, [out], self.cuda)
        private_dir(out)
        private_dir(self.shard(s).parent)
        require(stat.S_IMODE(self.shard(s).stat().st_mode) == 0o600)
        prep = self.prepared[s]
        require(prep["source"] == s and prep["ids"] == sha(encode(self.ids[s])))
        y = np.array(list(get(self.shard(s), prep["digest"])), dtype=np.float64)
        require(len(y) == len(self.ids[s]) and set(y) == {0, 1})
        target = torch.from_numpy(y).to(self.device)
        rows = self.domain(s)
        if not src:
            dest = self.domain(t, True)
            edges = [len(canonical_edges(g.edge_index, g.edge_attr)) for g in dest]
        hashes = {}
        for i in I:
            key = f"weights{s}/{i}.pt"
            w = load(self.work / key, self.files[key])
            before = sha(blob(w))
            S = features(w, rows, self.device)
            T = None if src else features(w, dest, self.device)
            state = train_one(S, T, target, i, s, self.steps)
            diag = state_summary(state)
            if src:
                state["linear"] = core.linear(S, y)
            else:
                k = f"src{s}/{i}.state"
                source = load(self.work / k, self.files[k])
                margin, diag["inference"] = core.predict(S, T, state, True)
                base, diag["base_inference"] = core.predict(S, T, source, False)
                scores = dict(
                    Full=margin,
                    SourceOnly=base,
                    R0=T["R0"].cpu().numpy(),
                    **core.readouts(T, source["linear"]),
                )
                require(list(scores) == ARMS[:9])
                pred = dict(
                    unit=unit(i, s, t),
                    ids=self.ids[t],
                    source_ids=self.ids[s],
                    edges=edges,
                    margin={a: x.tolist() for a, x in scores.items()},
                    prob={a: expit(x).tolist() for a, x in scores.items()},
                )
                hashes[f"{prefix}/{i}.pred"] = publish(out / f"{i}.pred", encode(pred))
            require(sha(blob(w)) == before, "frozen drift")
            hashes[f"{prefix}/{i}.state"] = publish(out / f"{i}.state", blob(state))
            hashes[f"{prefix}/{i}.diag"] = publish(out / f"{i}.diag", encode(diag))
        return dict(files=hashes, probes=probes)

    def merge(self):
        allowed = [self.work / k for k in self.files if k.endswith(".pred")]
        if not self.synthetic:
            allowed.extend(history(*key) for key in KEYS)
        out = self.work / "merged"
        self.protect(allowed, [out])
        hashes = {}
        for key in KEYS:
            i, s, t = key
            k = f"pair{s}{t}/{i}.pred"
            row = read(self.work / k, self.files[k])
            if self.synthetic:
                legacy = dict(
                    unit=unit(*key),
                    ids=self.ids[t],
                    source_ids=self.ids[s],
                    prob={a: np.linspace(0, 1, 8).tolist() for a in ("C", "Damp", "Full")},
                )
                imported = validate_old(legacy, key, self.ids)
            else:
                imported = old(key, self.ids)
            row["prob"].update(imported)
            validate(row, key, self.ids)
            name = unit(*key) + ".pred"
            hashes["merged/" + name] = publish(out / name, encode(row))
        return hashes

    def audit_states(self, s):
        # A source-local audit returns only the number of checked commitments.
        own = [k for k in self.files if k.startswith((f"weights{s}/", f"src{s}/", f"pair{s}"))]
        self.protect([self.work / k for k in own])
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
        for phase, tasks in [
            ("source", [(s, None) for s in D]),
            ("blind", [(s, (s + offset) % 4) for offset in (1, 2, 3) for s in D]),
        ]:
            for item in batches(phase, self.compute, tasks, self.cuda):
                self.files.update(item["files"])
            if phase == "source":
                require(len(self.files) == 36)
                self.audit(9)
                self.commit("source", self.files)
                print("SOURCE READY", self.chain["source"], flush=True)
        self.audit(36)
        self.files.update(one("import", self.merge))
        require(len(self.files) == 180)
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
        print("SCORED", blind, "units=36 predictions=432", flush=True)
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
            predictions=432,
            outputs=ARMS,
        )

    def payload(self):
        rows = {}
        for key in KEYS:
            name = unit(*key)
            k = f"merged/{name}.pred"
            rows[name] = read(self.work / k, self.files[k])
            validate(rows[name], key, self.ids)
        return rows

    def freeze(self):
        allowed = [self.work / k for k in self.files if k.endswith((".diag", ".pred"))]
        self.protect(allowed, [self.repo])
        self.payload()
        diagnostics = {k: read(self.work / k, h) for k, h in self.files.items() if k.endswith(".diag")}
        require(len(diagnostics) == 48)
        summary = dict(
            fits_per_source=dict(SourceOnly=3, Full=9, linear=18),
            cache_hits=0,
            historical="reused, cost excluded",
            errors=0,
            states=diagnostics,
            peak_residual=max(
                max(
                    x["peak"],
                    x.get("inference", {}).get("peak", 0),
                    x.get("base_inference", {}).get("peak", 0),
                )
                for x in diagnostics.values()
            ),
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
        allowed.extend(ROOT / k for k in self.code)
        if not self.synthetic:
            allowed.extend([OLD, *(index(s) for s in D)])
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
            and data["source"] == {k: h for k, h in self.files.items() if k.startswith(("src", "weights"))}
        )
        expected = {f"weights{s}/{i}.pt" for s in D for i in I}
        expected.update(f"src{s}/{i}.{ext}" for s in D for i in I for ext in ("diag", "state"))
        expected.update(f"pair{s}{t}/{i}.{ext}" for i, s, t in KEYS for ext in ("diag", "state", "pred"))
        expected.update("merged/" + unit(*key) + ".pred" for key in KEYS)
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
                    predictions=432,
                    files={k: digest(self.repo / k) for k in SCORES},
                )
            )
        history_table = None if self.synthetic else read(OLD, PUBLIC[OLD])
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
        if self.synthetic:
            # Independent fixed fixture reference for the historical probability path.
            from ledger9 import metrics

            history_table = {
                unit(*key): dict(
                    scores={k: metrics(np.linspace(0, 1, 8), labels[key[2]]) for k in ("C", "Damp", "Full")}
                )
                for key in KEYS
            }
        files = render(rows, labels, history_table)
        diagnostics = json.loads(files["scored_diagnostics.json"])
        # Keep every trajectory private. Only post-freeze cross-fit summaries leave work/.
        diagnostics["optimization"] = {}
        for role in ("src", "pair"):
            traces = [
                load(self.work / k, h)["trace"]
                for k, h in sorted(self.files.items())
                if k.startswith(role) and k.endswith(".state")
            ]
            diagnostics["optimization"][role] = {
                step: {
                    metric: [core.summary([r[step][metric][j] for r in traces]) for j in range(4)]
                    for metric in ("norms", "grad")
                }
                for step in traces[0]
            }
        files["scored_diagnostics.json"] = encode(diagnostics)
        files["diagnostic_manifest.json"] = encode(
            dict(blind_sha256=blind, units=36, predictions=432, files={k: sha(b) for k, b in files.items()})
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
        print("INDEPENDENT VERIFY", blind, "units=36 predictions=432 rescored=True", flush=True)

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
