"""The clean fork broker carries hashes. Role workers open only their own inputs."""

from runtime11 import *
from tasks11 import *
from functools import partial

INDEX = [REPO / f"data/idx_{ID}_{s}.npy" for s in D]
SCORES = {"diagnostic_manifest.json", "REPORT.md", "results_units.json", "results_aggregate.json"}
CHAIN = ("prepare", "source", "units", "freeze", "score")


def private(path):
    require(
        path.is_dir()
        and path.resolve() == path
        and path.stat().st_uid == os.getuid()
        and stat.S_IMODE(path.stat().st_mode) == 0o700,
        str(path),
    )


def ids(s, smoke):
    import inputs11

    return inputs11.domain_ids(C, REPO, s, smoke=smoke).tolist()


def validate_state(state, s, i, k):
    require(
        [state[f] for f in ("dataset", "track", "source", "seed", "key")] == [ID, track(k), s, i, k],
        "checkpoint identity",
    )


def validate_pred(row, s, t, i, h, roster, edges):
    require(
        row["routes"] == outputs(s, t, i, h) and row["ids"] == roster and row["edge_counts"] == edges,
        "routing or order",
    )
    require(set(row["margins"]) == set(row["routes"]))
    for m in row["margins"].values():
        require(np.asarray(m).shape == (len(roster),) and np.isfinite(m).all())


class Flow:
    def __init__(self, receipt, lock, policy, smoke=False, flip=None):
        require(
            receipt.is_absolute() and receipt.resolve() == receipt and not receipt.is_relative_to(REPO)
        )
        self.receipt = receipt
        self.code = snapshot()
        self.lock = lock
        require(sha(encode(self.code)) == lock, "snapshot mismatch")
        self.smoke = smoke
        self.flip = flip
        self.policy = policy
        self.base = receipt / "fixture" if smoke else ROOT
        self.work = self.base / "results" / ID / receipt.name
        self.repo = self.base / "reports" / ID
        self.files = {}
        self.chain = {}
        self.shards = {}
        self.metrics = {}
        self.cards = [] if not policy["cards"] else [P["devices"][j][2] for j in cards()]
        require(policy["cards"] == ([] if not self.cards else cards()))
        for st in STAGES:
            require(policy["selected"][st] in C["resources"]["eligible_jobs_per_card"][st])
        require(smoke or self.cards and flip is None)
        import inputs11

        self.raw = inputs11.label_path(C, RAWROOT)
        self.forbidden = [self.raw, ROOT / "README.md", *inputs11.raw_files(C, RAWROOT)]
        if "Strong" in C["tracks"]:
            import history11

            self.forbidden.extend(p for s in D for p in history11.state_files(C, REPO, s, 0))

    def path(self, k):
        return self.work / k / "data"

    def shard(self, s):
        return self.work / f"label-{s}" / "data"

    def sandbox(self, keys=(), out=(), extra=(), labels=(), cuda=False, late=()):
        reads = [self.path(k) for k in keys] + list(extra) + [self.shard(s) for s in labels]
        deny = [
            *self.forbidden,
            *(self.shard(s) for s in D),
            *(self.path(k) for k in self.files),
            *(self.receipt / k / "receipt" for k in self.chain),
        ]
        deny = [p for p in deny if p.exists() and p not in late]
        evidence = guard(reads, deny, list(out), cuda, late)
        require(evidence["denied"] > 0)
        if not late:
            # Only retain current authorizations in the task context.
            self.files = {k: self.files[k] for k in keys}
            self.shards = {str(s): self.shards[str(s)] for s in labels}
            self.chain = {}
        self.access = evidence
        return evidence

    def put(self, k, b):
        return {k: publish(self.path(k), b)}

    def obj(self, k):
        return load(self.path(k), self.files[k])

    def data(self, k):
        return read(self.path(k), self.files[k])

    def directory(self, k):
        p = self.work / k
        p.mkdir(mode=0o700)
        private(p)
        return p

    def commit(self, stage_name, data):
        require(
            stage_name == CHAIN[len(self.chain)] and snapshot() == self.code, "chain or snapshot drift"
        )
        for k, h in self.chain.items():
            get(self.receipt / k / "receipt", h)
        rec = dict(stage=stage_name, dataset=ID, snapshot=self.lock, previous=self.chain, data=data)

        def coordinate():
            # Receipt directory has one fresh, empty write slot per phase.
            out = self.receipt / stage_name
            access = self.sandbox(out=[out])
            return publish(out / "receipt", encode(dict(rec, access=access)))

        (self.receipt / stage_name).mkdir()
        self.chain[stage_name] = one("coordinate", coordinate)

    def graphs(self):
        import inputs11 as inp

        raw = [] if self.smoke else inp.raw_files(C, RAWROOT)
        self.sandbox(extra=[*INDEX, *raw], out=[self.work / f"graph-{s}" for s in D])
        graphs = None if self.smoke else inp.load_graphs(C, RAWROOT)
        result = {}
        for s in D:
            roster = ids(s, self.smoke)
            g = inp.fixture(C, s) if self.smoke else [graphs[j] for j in roster]
            require([x["id"] for x in g] == roster)
            result.update(self.put(f"graph-{s}", blob(g)))
        return result

    def packet(self, s):
        import labels11

        self.sandbox(extra=[*INDEX, self.raw], out=[self.work / f"packet-{s}"])
        return publish(self.path(f"packet-{s}"), labels11.trusted_records(C, REPO, RAWROOT, s))

    def prepare(self, s, packet):
        import inputs11 as inp

        path = self.path(f"packet-{s}") if packet else self.raw
        self.sandbox(extra=INDEX + ([] if self.smoke else [path]), out=[self.shard(s).parent])
        roster = ids(s, self.smoke)
        if self.smoke:
            y = (np.arange(8) + s + int(s == self.flip)) % 2
        elif packet:
            import labels11

            y = labels11.accept_records(C, REPO, s, get(path, packet), packet)
        else:
            y = inp.source_labels(C, REPO, RAWROOT, s)
        require(y.shape == (len(roster),) and np.isin(y, [0, 1]).all())
        return dict(
            source=s,
            ids=sha(encode(roster)),
            digest=publish(self.shard(s), bytes(y.astype("uint8"))),
            packet=packet,
            access=self.access,
        )

    def labels(self, s, roster):
        item = self.shards[str(s)]
        require(item["source"] == s and item["ids"] == sha(encode(roster)))
        private(self.shard(s).parent)
        require(stat.S_IMODE(self.shard(s).stat().st_mode) == 0o600)
        y = np.frombuffer(get(self.shard(s), item["digest"]), dtype=np.uint8)
        require(len(y) == len(roster) and np.isin(y, [0, 1]).all())
        return y.astype(np.int64)

    def spectral(self, s, source):
        import model11 as m

        key = ("src-" if source else "donor-") + str(s)
        self.sandbox([f"graph-{s}"], [self.work / key])
        spec = m.spectra(self.obj(f"graph-{s}"), source=source)
        if not source:
            require(all(set(x) == {"id", "positive"} for x in spec))
        return self.put(key, blob(spec))

    def fit(self, s, i, k, t, card):
        import model11 as m

        name = job(s, i, k, t)
        strong = k == "Strong_Init"
        extra = []
        if strong and not self.smoke:
            import history11, inputs11

            extra = history11.state_files(C, REPO, s, i)
        dev = "cuda" if card else "cpu"
        keys = [f"graph-{s}"]
        if stage(k):
            keys.extend([job(s, i, init(k)), f"src-{s}"])
        if t is not None:
            keys.append(f"donor-{t}")
        self.sandbox(
            keys,
            [self.work / name, self.work / ("diag-" + name)],
            extra,
            [] if strong else [s],
            bool(card),
        )
        require(stage(k) == 2 if t is not None else stage(k) != 2)
        if t is not None:
            require(t != s and t in D)
        graphs = self.obj(keys[0])
        if strong:
            raw = (
                m.synthetic_strong(C, graphs, s, i)
                if self.smoke
                else inputs11.strong_state(C, REPO, s, i)
            )
            state, d = m.assemble_strong(C, graphs, s, i, raw)
        else:
            if stage(k):
                start = self.obj(keys[1])
                validate_state(start, s, i, init(k))
            y = self.labels(s, [x["id"] for x in graphs])
            if stage(k):
                state, d = m.train_arm(
                    C,
                    A,
                    graphs,
                    y,
                    s,
                    i,
                    k,
                    start,
                    self.obj(keys[2]),
                    self.obj(keys[3]) if t is not None else None,
                    dev,
                    smoke=self.smoke,
                )
            else:
                state, d = m.pretrain(C, A, graphs, y, s, i, dev, smoke=self.smoke)
        validate_state(state, s, i, k)
        require(d["key"] == k and d["track"] == track(k) and d["final_sha256"] == m.state_sha256(state))
        return self.put(name, blob(state)) | self.put("diag-" + name, encode(d))

    def infer(self, s, t, i, h, probe):
        import model11 as m

        name = f"{'probe' if probe else 'pred'}-{s}-{t}-{i}-{h}"
        routes = outputs(s, t, i, h)
        if probe:
            k = "Init" if h == "Main" else "Strong_Init"
            keys = [f"graph-{s}", routes[k], f"src-{s}", f"donor-{t}"]
            self.sandbox(keys, [self.work / name])
            state = self.obj(keys[1])
            validate_state(state, s, i, k)
            row = m.probe(
                C,
                A,
                self.obj(keys[0]),
                s,
                i,
                state,
                self.obj(keys[2]),
                self.obj(keys[3]),
                smoke=self.smoke,
            )
        else:
            self.sandbox([f"graph-{t}", *routes.values()], [self.work / name])
            g = self.obj(f"graph-{t}")
            margins = {}
            for k, r in routes.items():
                state = self.obj(r)
                validate_state(state, s, i, r.split("-")[3])
                margins[k] = m.predict(C, g, state).tolist()
            row = dict(
                routes=routes,
                ids=[x["id"] for x in g],
                edge_counts=[x["edge_index"].shape[1] // 2 for x in g],
                margins=margins,
            )
        return self.put(name, encode(row))

    def audit_source(self, s, source):
        import model11 as m

        jobs = [a for n in range(2 if source else 3) for a in tasks(s, n)]
        keys = [key for a in jobs for key in (job(*a), "diag-" + job(*a))]
        self.sandbox(keys)
        starts = {}
        for args in jobs:
            _, i, k, t = args
            state = self.obj(job(*args))
            d = self.data("diag-" + job(*args))
            validate_state(state, s, i, k)
            require(
                d["track"] == track(k) and d["key"] == k and d["final_sha256"] == m.state_sha256(state)
            )
            if not stage(k):
                starts[i, k] = d["final_sha256"]
            else:
                require(d["initial_sha256"] == starts[i, init(k)], "start")
            epochs = 0 if k == "Strong_Init" else 2 if self.smoke else 200 if k == "Init" else 100
            require(
                len(d["epochs"]) == epochs
                and d["steps"] == epochs * (((8 if self.smoke else C["domain_counts"][s]) + 63) // 64)
            )
        return dict(count=len(jobs), access=self.access)

    def payload(self):
        rows = []
        for t in D:
            roster = ids(t, self.smoke)
            graphs = self.obj(f"graph-{t}")
            require([g["id"] for g in graphs] == roster)
            edges = [g["edge_index"].shape[1] // 2 for g in graphs]
            for s in D:
                if s == t:
                    continue
                for i in I:
                    margins = {}
                    for h in C["tracks"]:
                        row = self.data(f"pred-{s}-{t}-{i}-{h}")
                        validate_pred(row, s, t, i, h, roster, edges)
                        margins.update(
                            {k: np.array(v, dtype=np.float64) for k, v in row["margins"].items()}
                        )
                    require(set(margins) == set(C["keys"]))
                    rows.append(
                        dict(
                            source=s,
                            target=t,
                            seed=i,
                            ids=np.asarray(roster),
                            edge_counts=np.asarray(edges),
                            margins=margins,
                        )
                    )
        require(len(rows) == 36 and sum(len(r["margins"]) for r in rows) == C["predictions"])
        return rows

    def audit_pred(self):
        self.sandbox([k for k in self.files if k.startswith(("graph-", "pred-"))], extra=INDEX)
        return dict(count=len(self.payload()), access=self.access)

    def manifest(self, summary):
        return dict(
            dataset=ID,
            smoke=self.smoke,
            run=dict(snapshot=self.code, policy=self.policy),
            files=self.files,
            chain={k: self.chain[k] for k in CHAIN[:3]},
            diagnostics=summary,
            units=36,
            predictions=C["predictions"],
        )

    def freeze(self):
        import model11 as m

        keys = [k for k in self.files if k.startswith(("diag-", "probe-", "src-"))]
        all_files = self.files
        chain = self.chain
        self.sandbox(keys, [self.repo])
        refs = {k: self.data(k) for k in keys if k.startswith("diag-")}
        summary = dict(
            smoke=self.smoke,
            units=[],
            refs=refs,
            pretraining=[k for k in refs if k.endswith("-Init")],
            replay=self.replay,
            domains=[m.spectrum_summary(self.obj(f"src-{s}")) for s in D],
            concurrency=self.policy["selected"],
            schedule="paired",
        )
        for i, s, t in KEYS:
            arms = {
                k: "diag-" + route(s, t, i, k)
                for k in C["keys"]
                if arm(k) not in ("Init", "Wrong1", "Wrong2")
            }
            probes = {h: self.data(f"probe-{s}-{t}-{i}-{h}") for h in C["tracks"]}
            check_schedule({k: refs[r] for k, r in arms.items()}, probes)
            summary["units"].append(dict(source=s, target=t, seed=i, arms=arms, probes=probes))
        digest_summary = publish(self.repo / "diagnostic_summary.json", encode(summary))
        self.files = all_files
        self.chain = chain
        blind = publish(self.repo / "blind_manifest.json", encode(self.manifest(digest_summary)))
        return dict(blind=blind, summary=digest_summary, access=self.access)

    def score(self, blind, verify):
        import ledger11

        stages = CHAIN if verify else CHAIN[:-1]
        reports = [self.repo / k for k in ("blind_manifest.json", "diagnostic_summary.json")]
        if verify:
            reports.extend(self.repo / k for k in SCORES)
        receipts = [self.receipt / k / "receipt" for k in stages]
        require(set(self.files) == expected())
        self.sandbox(
            self.files,
            [] if verify else [self.work / "score"],
            [*reports, *receipts, *PUBLIC, *(ROOT / k for k in self.code)],
            late=[self.shard(s) for s in D],
        )
        private(self.receipt)
        require(snapshot() == self.code and sha(encode(self.code)) == self.lock)
        for p, h in PUBLIC.items():
            get(p, h)
        previous = {}
        data = {}
        for k, p in zip(stages, receipts):
            private(p.parent)
            rec = read(p, self.chain[k])
            require(
                rec["stage"] == k
                and rec["dataset"] == ID
                and rec["previous"] == previous
                and rec["snapshot"] == self.lock,
                "receipt chain",
            )
            previous[k] = self.chain[k]
            data[k] = rec["data"]
        require(data["prepare"]["shards"] == self.shards and set(self.shards) == set(map(str, D)))
        require(
            data["prepare"]["graphs"] == {k: self.files[k] for k in self.files if k.startswith("graph-")}
        )
        require(
            data["source"]["files"] == {k: self.files[k] for k in expected(True)}
            and data["units"]["files"] == self.files
        )
        summary_h = data["freeze"]["summary"]
        require(
            data["freeze"]["blind"] == blind
            and get(reports[0], blind) == encode(self.manifest(summary_h))
        )
        summary = read(reports[1], summary_h)
        require(summary["smoke"] is self.smoke)
        for k, h in self.files.items():
            get(self.path(k), h)
        rows = self.payload()
        if verify:
            require(data["score"] == {k: digest(self.repo / k) for k in SCORES}, "score receipt")
            doc = read(self.repo / "diagnostic_manifest.json")
            require(
                doc["files"] == {k: data["score"][k] for k in SCORES - {"diagnostic_manifest.json"}}
                and doc["blind_sha256"] == blind
                and doc["units"] == 36
                and doc["predictions"] == C["predictions"]
            )
        for s in D:
            require(self.shards[str(s)]["ids"] == sha(encode(ids(s, self.smoke))))
        if not self.smoke and C["batch"] == "A":
            import history11

            for r in rows:
                r["historical"] = history11.historical(C, REPO, r["source"], r["target"], r["seed"])
        print("validated before evaluation", flush=True)
        y = {s: self.labels(s, ids(s, self.smoke)) for s in D}
        for row in rows:
            row["y"] = y[row["target"]]
        files = ledger11.score(C, A, rows, summary, blind)
        require(set(files) == SCORES)
        for k, b in files.items():
            if verify:
                require(get(self.repo / k) == b, "rescore " + k)
            else:
                publish(self.work / "score" / k, b)
        return {k: sha(b) for k, b in files.items()}

    def timed(self, name, fn):
        start = monotonic()
        result = fn()
        self.metrics[name] = monotonic() - start
        print("phase", name, "seconds", self.metrics[name], flush=True)
        return result

    def batch(self, jobs, limit):
        def wrapped(fn):
            result = fn()
            return dict(result=result, access=self.access)

        results = launch([(name, c, partial(wrapped, f)) for name, c, f in jobs], limit)
        for item in results:
            require(item["access"]["denied"] > 0)
            require(not self.files.keys() & item["result"].keys())
            self.files.update(item["result"])
        print(
            "workers",
            len(results),
            "cap",
            limit,
            "access",
            {k: sum(r["access"][k] for r in results) for k in ("allowed", "denied")},
            flush=True,
        )

    def train(self, n):
        selected = self.policy["selected"][STAGES[n]]
        gpu = self.cards or [None] * 4
        for j in range(0, 4, len(gpu)):
            jobs = []
            if self.cards:
                require(inventory() == self.cards)
            for s in range(j, j + len(gpu)):
                for args in tasks(s, n):
                    name = job(*args)
                    self.directory(name)
                    self.directory("diag-" + name)
                    card = gpu[s % len(gpu)]
                    if args[2] == "Strong_Init":
                        card = None
                    jobs.append((name, card, partial(self.fit, *args, card)))
            self.batch(jobs, selected if self.cards else selected * 4)

    def spectra(self, source):
        jobs = []
        for s in D:
            k = ("src-" if source else "donor-") + str(s)
            self.directory(k)
            jobs.append((k, None, partial(self.spectral, s, source)))
        self.batch(jobs, 4)

    def infer_all(self, probe):
        jobs = []
        for s, t, i, h in units():
            name = f"{'probe' if probe else 'pred'}-{s}-{t}-{i}-{h}"
            self.directory(name)
            jobs.append((name, None, partial(self.infer, s, t, i, h, probe)))
        self.batch(jobs, 8)

    def audit(self, source):
        require(set(self.files) == expected(source))
        result = launch([(str(s), None, partial(self.audit_source, s, source)) for s in D])
        audit = dict(files=self.files, sources=result)
        if not source:
            audit["predictions"] = one("audit-predictions", self.audit_pred)
        self.commit("source" if source else "units", audit)

    def run(self, replay):
        self.replay = replay
        require(self.code == snapshot())
        self.receipt.mkdir(mode=0o700)
        private(self.receipt)
        self.work.mkdir(parents=True, mode=0o700)
        self.repo.mkdir(parents=True, exist_ok=True)
        require(not any(self.repo.iterdir()), "nonempty reports directory")
        require(self.repo.resolve() == self.repo and self.work.resolve() == self.work)
        for s in D:
            self.directory(f"graph-{s}")
        self.files = self.timed("graphs", lambda: one("graphs", self.graphs))
        for s in D:
            self.directory(f"label-{s}")
            packet = None
            if not self.smoke and ID == "molhiv":
                self.directory(f"packet-{s}")
                packet = one("trusted", partial(self.packet, s))
            self.shards[str(s)] = one("prepare", partial(self.prepare, s, packet))
        self.commit("prepare", dict(shards=self.shards, graphs=self.files))
        self.timed("source-spectrum", lambda: self.spectra(True))
        for n in (0, 1):
            self.timed(STAGES[n], partial(self.train, n))
        self.audit(True)
        print("SOURCE READY", self.chain["source"], flush=True)
        self.timed("target-spectrum", lambda: self.spectra(False))
        self.timed(STAGES[2], partial(self.train, 2))
        self.timed("inference-including-wrong", partial(self.infer_all, False))
        self.timed("probe", partial(self.infer_all, True))
        self.audit(False)
        freeze = self.timed("freeze", lambda: one("freeze", self.freeze))
        self.commit("freeze", freeze)
        blind = freeze["blind"]
        print("BLIND FREEZE", blind, flush=True)
        self.directory("score")
        scores = self.timed("score", lambda: one("score", partial(self.score, blind, False)))
        for k, h in scores.items():
            publish(self.repo / k, get(self.work / "score" / k, h))
        self.commit("score", scores)
        print("SCORED", blind, f"units=36 predictions={C['predictions']}", flush=True)
        self.timed("verify", partial(self.verify, blind))
        publish(self.receipt / "timing.json", encode(self.metrics))
        return blind

    def verify(self, blind):
        if not self.chain:
            private(self.receipt)
            manifest = read(self.repo / "blind_manifest.json", blind)
            self.files = manifest["files"]
            self.chain = {k: digest(self.receipt / k / "receipt") for k in CHAIN}
            self.shards = read(self.receipt / "prepare" / "receipt", self.chain["prepare"])["data"][
                "shards"
            ]
            archive = read(self.repo / "archive.json")
            require(
                archive["blind_sha256"] == blind
                and archive["snapshot"] == self.lock
                and archive["score_receipt"] == self.chain["score"]
            )
        result = one("verify", partial(self.score, blind, True))
        require(result == read(self.receipt / "score" / "receipt", self.chain["score"])["data"])
        print(
            "INDEPENDENT VERIFY",
            blind,
            f"units=36 predictions={C['predictions']} rescored=True",
            flush=True,
        )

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
        import importlib.util

        path = REPO / "scripts/experiment.py"
        get(path, PUBLIC[path])
        spec = importlib.util.spec_from_file_location("archive_checker", path)
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        if self.smoke:
            for k, h in self.code.items():
                (self.base / k).parent.mkdir(parents=True, exist_ok=True)
                publish(self.base / k, get(ROOT / k, h))
        checker.check_archive(self.base, C, record)
