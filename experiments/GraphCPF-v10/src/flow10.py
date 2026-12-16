"""Forked role boundaries and immutable receipts. Adapted from GraphCPF-v9."""

from assets10 import *

SCORES = ["results_units.json", "results_aggregate.json", "errors.json", "REPORT.md"]
OLD = REPO / C["history_score_only"]["path"]
ARMS = A["core"] + A["diagnostic_outputs"] + list(A["search"]["variants"])
require(len(set(ARMS)) == 38 and sum(map(len, A["contrasts"].values())) == 45)


def prefix(i, s, t=None):
    return f"src{s}-{i}" if t is None else f"pair{s}{t}-{i}"


def expected(source=False):
    keys = {f"graphs/{s}" for s in D}
    keys.update(f"{prefix(i,s)}/{k}" for s in D for i in I for k in ("state", "diag"))
    if not source:
        keys.update(f"{prefix(*key)}/{k}" for key in KEYS for k in ("pred", "diag"))
    return keys


def validate(row, key, ids, edges):
    i, s, t = key
    require(
        row["unit"] == unit(*key)
        and (row["seed"], row["s"], row["t"]) == key
        and row["ids"] == ids[t]
        and row["edges"] == edges[t],
        "prediction identity",
    )
    require(set(row["margin"]) == set(ARMS), "arms")
    for values in row["margin"].values():
        require(
            len(values) == len(ids[t]) and all(type(x) == float and np.isfinite(x) for x in values),
            "margin",
        )


def public_diag(obj):
    if isinstance(obj, dict):
        return {k: public_diag(v) for k, v in obj.items() if k != "q_f64le_base64"}
    if isinstance(obj, list):
        return list(map(public_diag, obj))
    return obj


def concurrency():
    n = int(os.environ.get("V10_JOBS", "1"))
    require(n in (1, 2, 3))
    return n


class Flow:
    def __init__(self, receipt, lock, synthetic=False, cuda=True):
        self.code = snapshot()
        self.lock = lock
        require(sha(encode(self.code)) == lock, "review mismatch")
        require(
            receipt.is_absolute()
            and receipt.resolve() == receipt
            and not receipt.is_relative_to(REPO)
            and not receipt.is_relative_to(RAWROOT)
            and receipt.name not in ("", ".", "..")
        )
        self.receipt = receipt
        self.synthetic = synthetic
        self.cuda = cuda
        self.device = "cuda:0" if cuda else "cpu"
        self.base = receipt.parent if synthetic else ROOT
        self.repo = self.base / "reports" / ID
        self.work = receipt.parent / "work" if synthetic else ROOT / "results" / ID / receipt.name
        self.raw = receipt.parent / "fixture.txt" if synthetic else RAW
        self.ids = [synthetic_ids(s) if synthetic else roster(s) for s in D]
        self.n = sum(map(len, self.ids))
        coverage(self.ids, self.n)
        self.files = {}
        self.chain = {}
        self.edges = []
        self.times = {}

    def shard(self, s):
        return self.work / f"labels{s}/private"

    def graph(self, s):
        return self.work / f"graphs/{s}"

    def setup(self, perturb=None):
        create(self.receipt)
        for p in (self.repo, self.work):
            require(p.parent.resolve() == p.parent)
            p.parent.mkdir(parents=True, exist_ok=True)
            create(p)
        if self.synthetic:
            publish(
                self.raw,
                b"".join(
                    f"{C['graph_classes'][(j%2)^int(j//8==perturb)]}\n".encode() for j in range(32)
                ),
            )
        for k in [
            "graphs",
            "score",
            *(f"labels{s}" for s in D),
            *(prefix(i, s) for s in D for i in I),
            *(prefix(*key) for key in KEYS),
        ]:
            create(self.work / k)

    def protect(self, allowed, out=(), cuda=False, late=()):
        paths = [
            self.raw,
            *FORBIDDEN,
            OLD,
            *INPUT,
            *(self.shard(s) for s in D),
            *(self.work / k for k in expected()),
            *self.receipt.iterdir(),
        ]
        denied = [
            p
            for p in paths
            if p.exists() and p not in late and not any(p.is_relative_to(d) for d in out)
        ]
        return guard(allowed, denied, out, cuda, late)

    def commit(self, stage, data):
        require(self.code == snapshot(), "snapshot drift")
        for k, h in self.chain.items():
            get(self.receipt / k, h)
        self.chain[stage] = publish(
            self.receipt / stage,
            encode(dict(dataset=ID, snapshot=self.lock, previous=self.chain, stage=stage, data=data)),
        )
        print("receipt", stage, self.chain[stage], flush=True)

    def make_graphs(self):
        self.protect([] if self.synthetic else [*INPUT, *(index(s) for s in D)], [self.work / "graphs"])
        data = [fixture(j) for j in range(self.n)] if self.synthetic else raw_graphs()
        files = {}
        edges = []
        for s in D:
            ids = synthetic_ids(s) if self.synthetic else roster(s)
            require(ids == self.ids[s], "graph order")
            rows = [data[j] for j in ids]
            files[f"graphs/{s}"] = publish(self.graph(s), blob(rows))
            edges.append([e.shape[1] // 2 for _, _, e in rows])
        return files, edges

    def prepare(self, s):
        out = self.shard(s).parent
        self.protect([] if self.synthetic else [index(s)], [out], late=[self.raw])
        ids = synthetic_ids(s) if self.synthetic else roster(s)
        require(ids == self.ids[s], "source order")
        private_dir(out)
        h = publish(self.shard(s), records(self.raw, ids, self.n))
        return dict(source=s, ids=sha(encode(ids)), digest=h)

    def check_shard(self, s, prep):
        require(prep["source"] == s and prep["ids"] == sha(encode(self.ids[s])), "source receipt")
        path = self.shard(s)
        private_dir(path.parent)
        require(stat.S_IMODE(path.stat().st_mode) == 0o600, "shard permission")
        y = np.frombuffer(get(path, prep["digest"]), dtype=np.uint8).astype(np.int64)
        require(len(y) == len(self.ids[s]) and set(y) == {0, 1}, "source labels")
        return y

    def prepare_all(self, perturb=None):
        self.setup(perturb)
        self.files, self.edges = one("prepare-graphs", self.make_graphs)
        self.prepared = launch([(f"prepare-source{s}", None, lambda s=s: self.prepare(s)) for s in D])
        self.commit("prepare", self.prepared)

    def domain(self, s):
        rows = load(self.graph(s), self.files[f"graphs/{s}"])
        require(
            [j for j, x, e in rows] == self.ids[s]
            and [e.shape[1] // 2 for j, x, e in rows] == self.edges[s]
        )
        return rows

    def compute(self, i, s, t):
        src = t is None
        k = prefix(i, s, t)
        out = self.work / k
        state_key = prefix(i, s) + "/state"
        allowed = [self.shard(s), self.graph(s)]
        if not src:
            require("source" in self.chain and state_key in self.files, "source barrier")
            allowed.extend([self.graph(t), self.work / state_key])
        prep = self.prepared[s]
        self.prepared = self.chain = None
        self.files = {name: h for name, h in self.files.items() if self.work / name in allowed}
        probes = self.protect(allowed, [out], self.cuda)
        import model10

        private_dir(out)
        y = self.check_shard(s, prep)
        rows = self.domain(s)
        start = monotonic()
        if src:
            state, diag = model10.source(A, C, rows, y, s, i, self.device, self.synthetic)
            filename = "state"
            payload = blob(dict(dataset=ID, seed=i, s=s, ids=self.ids[s], state=state))
        else:
            state = load(self.work / state_key, self.files[state_key])
            require(
                (state["dataset"], state["seed"], state["s"], state["ids"]) == (ID, i, s, self.ids[s]),
                "state identity",
            )
            margin, diag = model10.target(
                A, C, state["state"], rows, self.domain(t), y, s, t, i, self.device, self.synthetic
            )
            pred = dict(
                unit=unit(i, s, t),
                seed=i,
                s=s,
                t=t,
                ids=self.ids[t],
                edges=self.edges[t],
                margin=margin,
            )
            validate(pred, (i, s, t), self.ids, self.edges)
            filename = "pred"
            payload = encode(pred)
        require(isinstance(diag, dict) and diag, "diagnostic")
        hashes = {
            k + "/" + filename: publish(out / filename, payload),
            k + "/diag": publish(out / "diag", encode(diag)),
        }
        return dict(
            task=k,
            timings=dict(model10.timings),
            files=hashes,
            seconds=monotonic() - start,
            probes=probes,
            peak=torch.cuda.max_memory_reserved() if self.cuda else 0,
            card=os.environ["CUDA_VISIBLE_DEVICES"],
        )

    def batch(self, tasks):
        uuids = inventory() if self.cuda else [None] * 4
        jobs = [
            (prefix(i, s, t), uuids[s % len(uuids)], lambda i=i, s=s, t=t: self.compute(i, s, t))
            for i, s, t in tasks
        ]
        for result in launch(jobs):
            self.files.update(result.pop("files"))
            self.times[result.pop("task")] = result

    def audit(self, s):
        paths = [k for k in self.files if k == f"graphs/{s}" or k.startswith((f"src{s}-", f"pair{s}"))]
        self.protect([self.shard(s), *(self.work / k for k in paths)])
        self.check_shard(s, self.prepared[s])
        for k in paths:
            get(self.work / k, self.files[k])
        return len(paths)

    def phase(self, source):
        n = len(cards()) if self.cuda else 4
        c = concurrency() if self.cuda else 1
        start = monotonic()
        for offset in [0] if source else [1, 2, 3]:
            for g in range(0, 4, n):
                for j in range(0, 3, c):
                    self.batch(
                        [
                            (i, s, None if source else (s + offset) % 4)
                            for s in D[g : g + n]
                            for i in I[j : j + c]
                        ]
                    )
        require(set(self.files) == expected(source), "coverage")
        require(
            launch([(f"audit{s}", None, lambda s=s: self.audit(s)) for s in D])
            == [7 if source else 25] * 4
        )
        self.commit("source" if source else "units", self.files)
        if source:
            print("SOURCE READY", self.chain["source"], flush=True)
        print("phase", "source" if source else "blind", monotonic() - start, flush=True)

    def run(self):
        self.prepare_all()
        self.phase(True)
        self.phase(False)
        freeze = one("freeze", self.freeze)
        self.commit("freeze", freeze)
        blind = freeze["blind"]
        print("BLIND FREEZE", blind, flush=True)
        score = one("score", lambda: self.score(blind, False))
        manifest = get(self.work / "score/diagnostic_manifest.json", score["digest"])
        files = json.loads(manifest)["files"]
        require(set(files) == set(SCORES))
        for k in SCORES:
            publish(self.repo / k, get(self.work / "score" / k, files[k]))
        publish(self.repo / "diagnostic_manifest.json", manifest)
        self.commit("score", score)
        print("SCORED", blind, "units=36 predictions=1368", flush=True)
        self.verify(blind)
        return blind

    def manifest(self, diagnostics):
        return dict(
            run=dict(snapshot=self.code, dataset=ID, synthetic=self.synthetic),
            ids=self.ids,
            edges=self.edges,
            receipts={k: self.chain[k] for k in ("prepare", "source", "units")},
            files=self.files,
            diagnostics=diagnostics,
            units=36,
            predictions=1368,
            outputs=ARMS,
        )

    def payload(self):
        rows = []

        def obj(k):
            return read(self.work / k, self.files[k])

        for key in KEYS:
            i, s, t = key
            k = prefix(*key)
            row = obj(k + "/pred")
            validate(row, key, self.ids, self.edges)
            rows.append(
                dict(**row, diagnostic=obj(k + "/diag"), source_diagnostic=obj(prefix(i, s) + "/diag"))
            )
        return rows

    def freeze(self):
        allowed = [self.work / k for k in self.files if k.endswith(("/pred", "/diag"))]
        probes = self.protect(allowed, [self.repo])
        self.payload()
        summary = dict(
            probes=probes,
            tasks=self.times,
            states={
                k: public_diag(read(self.work / k, h))
                for k, h in self.files.items()
                if k.endswith("/diag")
            },
        )
        require(len(summary["states"]) == len(self.times) == 48)
        h = publish(self.repo / "diagnostic_summary.json", encode(summary))
        b = publish(self.repo / "blind_manifest.json", encode(self.manifest(h)))
        return dict(blind=b, diagnostics=h)

    def score(self, blind, verify):
        stages = ["prepare", "source", "units", "freeze"] + (["score"] if verify else [])
        reports = ["blind_manifest.json", "diagnostic_summary.json"] + (
            [*SCORES, "diagnostic_manifest.json"] if verify else []
        )
        require(set(self.files) == expected(), "files")
        allowed = [
            *(self.receipt / k for k in stages),
            *(self.repo / k for k in reports),
            *(self.work / k for k in self.files),
            *(self.shard(s) for s in D),
            *(ROOT / k for k in self.code),
            *PUBLIC,
        ]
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
            data["units"] == self.files and data["source"] == {k: self.files[k] for k in expected(True)}
        )
        require(len(data["prepare"]) == 4)
        require(
            data["freeze"]
            == dict(blind=blind, diagnostics=digest(self.repo / "diagnostic_summary.json"))
        )
        require(
            get(self.repo / "blind_manifest.json", blind)
            == encode(self.manifest(data["freeze"]["diagnostics"]))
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
                    predictions=1368,
                    files={k: digest(self.repo / k) for k in SCORES},
                )
            )
        history = read(OLD, PUBLIC[OLD])
        for s in D:
            require(self.ids[s] == (synthetic_ids(s) if self.synthetic else roster(s)))
            prep = data["prepare"][s]
            require(prep["source"] == s and prep["ids"] == sha(encode(self.ids[s])), "shard identity")
            private_dir(self.shard(s).parent)
            require(stat.S_IMODE(self.shard(s).stat().st_mode) == 0o600)
            get(self.shard(s), prep["digest"])
        print("validated before evaluation", flush=True)
        labels = {}
        for s in D:
            b = records(self.raw, self.ids[s], self.n)
            require(sha(b) == data["prepare"][s]["digest"], "label commitment")
            labels.update(zip(self.ids[s], b, strict=True))
        import ledger10

        files = ledger10.render(A, C, rows, labels, history)
        require(set(files) == set(SCORES))
        files["diagnostic_manifest.json"] = encode(
            dict(
                blind_sha256=blind,
                units=36,
                predictions=1368,
                files={k: sha(b) for k, b in files.items()},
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
            manifest = read(self.repo / "blind_manifest.json", blind)
            self.files = manifest["files"]
            self.edges = manifest["edges"]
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
        print("INDEPENDENT VERIFY", blind, "units=36 predictions=1368 rescored=True", flush=True)

    def archive(self, blind, log):
        record = dict(
            snapshot=self.lock,
            blind_sha256=blind,
            diagnostic_sha256=digest(self.repo / "diagnostic_manifest.json"),
            reports=str(self.repo.relative_to(self.base)),
            log=str(log.relative_to(self.base)),
            score_receipt=self.chain["score"],
            files={
                str(p.relative_to(self.base)): digest(p)
                for p in (log, self.repo / "diagnostic_summary.json")
            },
        )
        publish(self.repo / "archive.json", encode(record))
