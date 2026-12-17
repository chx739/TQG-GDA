"""Trusted fork broker. Workers return only scheduling metadata and commitments."""

from jobs12 import *

SCORES = {"REPORT.md", "results_units.json", "results_aggregate.json", "diagnostic_summary.json"}
DIAG = "diagnostic_manifest.json"
BLIND = "blind_manifest.json"
CHAIN = ("prepare", "source", "freeze", "score")


class Flow:
    def __init__(self, receipt, lock, policy, smoke=False, flip=None):
        self.receipt = external(receipt)
        self.lock = lock
        self.code = snapshot()
        require(sha(encode(self.code)) == lock, "snapshot mismatch")
        self.smoke = smoke
        self.flip = flip
        self.policy = policy
        self.cards = [P["devices"][j][2] for j in policy["cards"]]
        require(smoke or (flip is None and self.cards), "real GPU policy")
        self.work = ROOT / "results" / ID / receipt.name
        self.repo = ROOT / "reports" / ID
        self.files = {}
        self.shards = {}
        self.chain = {}
        self.metrics = {}
        self.counts = []

    def shard(self, s):
        return self.work / f"labels-{s}" / "data"

    def denied(self):
        paths = [
            *DENY,
            *RAW,
            *(self.shard(s) for s in D),
            *(self.receipt / k / "receipt" for k in self.chain),
        ]
        return [p for p in paths if p.exists()] + [self.work / k / "data" for k in self.files]

    def commit(self, stage, data):
        require(stage == CHAIN[len(self.chain)] and snapshot() == self.code, "snapshot or phase")
        for k, h in self.chain.items():
            get(self.receipt / k / "receipt", h)
        out = self.receipt / stage
        out.mkdir(mode=0o700)
        record = dict(
            dataset=ID, snapshot=self.lock, smoke=self.smoke, stage=stage, previous=self.chain, data=data
        )

        def coordinate():
            access = guard([], self.denied(), [out])
            return publish(out / "receipt", encode(dict(record, access=access)))

        self.chain[stage] = one("coordinator", coordinate)

    def graphs(self):
        outs = [self.work / f"graph-{s}" for s in D]
        guard(INDEX + ([] if self.smoke else RAW), self.denied(), outs)
        groups = [inp.fixture(C, s) for s in D] if self.smoke else inp.graphs(C)
        result = {}
        for s, g in enumerate(groups):
            require([x["id"] for x in g] == ids(s, self.smoke))
            k = f"graph-{s}"
            result[k] = publish(outs[s] / "data", blob((ID, k, g)))
        return result

    def prepare(self, s):
        out = self.shard(s)
        access = guard(INDEX + ([] if self.smoke else [LABEL]), self.denied(), [out.parent])
        roster = ids(s, self.smoke)
        if self.smoke:
            y = (np.arange(len(roster)) + s + int(self.flip == s)) % 2
        else:
            y = inp.source_labels(C, REPO, RAWROOT, s, roster)
        h = publish(out, bytes(y.astype(np.uint8)))
        return dict(source=s, ids=sha(encode(roster)), sha256=h, stamp=stamp(out), access=access)

    def batch(self, stage, jobs, gpu=None):
        start = monotonic()
        devices = self.cards if gpu else []
        limit = self.policy[gpu] if devices else 8
        if devices:
            worker_budget = WORKER_MIB if self.smoke else self.policy["worker_mib"][gpu]
            require(inventory(expected_mib=limit * worker_budget) == devices)
        denied = self.denied()
        queue = []
        for name, s, keys, args in jobs:
            out = self.work / name
            out.mkdir(mode=0o700)
            private(out)
            card = devices[s % len(devices)] if devices else None
            if stage == "model":
                continue
            shard = (self.shard(s), self.shards[str(s)], s) if stage == "bank" else None
            reads = {k: self.files[k] for k in keys}
            queue.append(
                (
                    name,
                    card,
                    partial(worker, self.work, name, reads, denied, card, args, self.smoke, shard),
                )
            )
        if stage == "model":
            queue = []
            for s in D:
                group = [(name, args) for name, ss, keys, args in jobs if ss == s]
                reads = {k: self.files[k] for k in [f"graph-{s}", f"bank-{s}"]}
                card = devices[s % len(devices)] if devices else None
                for j in range(min(limit, len(group))):
                    shard = (self.shard(s), self.shards[str(s)], s)
                    queue.append(
                        (
                            f"pool-{s}-{j}",
                            card,
                            partial(
                                model_group,
                                self.work,
                                group[j::limit],
                                reads,
                                denied,
                                card,
                                shard,
                                self.smoke,
                            ),
                        )
                    )
        spans = {}
        results = launch(queue, limit, spans=spans)
        if spans:
            busy = {k: end - begin for k, (begin, end) in spans.items()}
            self.metrics[stage + "_gpu_seconds"] = busy
            print(stage, "GPU queue seconds", busy, flush=True)
        for (name, card, _), r in zip(queue, results, strict=True):
            require(not self.files.keys() & r["files"].keys() and r["access"]["denied"] > 0)
            self.files.update(r["files"])
            self.metrics[name] = dict(r["clock"], access=r["access"])
        print(
            "phase", stage, "jobs", len(queue), "cap", limit, "seconds", monotonic() - start, flush=True
        )
        return results

    def source(self):
        rows = self.batch("bank", [(f"bank-{s}", s, [f"graph-{s}"], ()) for s in D])
        self.counts = [r["meta"]["count"] for r in rows]
        jobs = [
            (f"model-{s}-{i}-{k}", s, [f"graph-{s}", f"bank-{s}"], (i, k))
            for s in D
            for i in I
            for k in api.models(self.counts[s])
        ]
        self.batch("model", jobs, "source")
        require(set(self.files) == expected(self.counts, True))
        audits = []
        for s in D:
            keys = [
                f"graph-{s}",
                f"bank-{s}",
                *(k for i in I for k in source_keys(s, i, self.counts[s])),
            ]
            reads = {k: self.files[k] for k in keys}
            audits.append(
                (
                    str(s),
                    None,
                    partial(
                        check_source,
                        self.work,
                        s,
                        reads,
                        (self.shard(s), self.shards[str(s)]),
                        self.denied(),
                        self.smoke,
                    ),
                )
            )
        require(launch(audits) == self.counts, "source validation")
        self.commit("source", dict(files=self.files, counts=self.counts))
        print("SOURCE READY", self.chain["source"], flush=True)

    def manifest(self):
        return dict(
            dataset=ID,
            smoke=self.smoke,
            run=dict(snapshot=self.code, policy=self.policy),
            files=self.files,
            chain={k: self.chain[k] for k in CHAIN[:2]},
            counts=self.counts,
            units=36,
            predictions=612,
        )

    def freeze(self):
        require(set(self.files) == expected(self.counts))
        guard([self.work / k / "data" for k in self.files] + INDEX, self.denied(), [self.repo])
        for k, h in self.files.items():
            get(self.work / k / "data", h)
        payload(self.work, self.files, self.smoke)
        return publish(self.repo / BLIND, encode(self.manifest()))

    def score(self, blind, verify):
        import ledger12

        stages = CHAIN if verify else CHAIN[:-1]
        names = [BLIND] + ([DIAG, *SCORES] if verify else [])
        reads = [self.work / k / "data" for k in self.files] + [self.repo / k for k in names]
        reads += (
            [self.receipt / k / "receipt" for k in stages] + list(PUBLIC) + [ROOT / k for k in self.code]
        )
        late = [self.shard(s) for s in D]
        guard(reads, set(self.denied()) - set(late), [] if verify else [self.work / "score"], late=late)
        private(self.receipt)
        require(snapshot() == self.code and sha(encode(self.code)) == self.lock)
        for path, h in PUBLIC.items():
            get(path, h)
        previous = {}
        data = {}
        for k in stages:
            p = self.receipt / k / "receipt"
            private(p.parent)
            rec = read(p, self.chain[k])
            require(
                rec["stage"] == k
                and rec["dataset"] == ID
                and rec["smoke"] is self.smoke
                and rec["previous"] == previous
                and rec["snapshot"] == self.lock,
                "receipt chain",
            )
            data[k] = rec["data"]
            previous[k] = self.chain[k]
        require(
            get(self.repo / BLIND, blind) == encode(self.manifest()) and data["freeze"] == blind, "blind"
        )
        require(len(self.counts) == 4 and all(type(m) is int and 0 <= m <= 36 for m in self.counts))
        require(set(self.files) == expected(self.counts))
        require(
            data["prepare"]
            == dict(graphs={f"graph-{s}": self.files[f"graph-{s}"] for s in D}, shards=self.shards)
            and set(self.shards) == set(map(str, D))
        )
        require(
            data["source"]
            == dict(counts=self.counts, files={k: self.files[k] for k in expected(self.counts, True)})
        )
        for k, h in self.files.items():
            get(self.work / k / "data", h)
        rows = payload(self.work, self.files, self.smoke)
        if verify:
            require(
                data["score"] == {k: digest(self.repo / k) for k in [DIAG, *SCORES]}, "published files"
            )
            require(
                read(self.repo / DIAG)
                == dict(
                    blind_sha256=blind,
                    units=36,
                    predictions=612,
                    files={k: data["score"][k] for k in SCORES},
                ),
                "diagnostic manifest",
            )
        rosters = [ids(s, self.smoke) for s in D]
        for s in D:
            shard_check(self.shard(s), self.shards[str(s)], s, rosters[s])
        print("validated before evaluation", flush=True)
        y = [labels(self.shard(s), self.shards[str(s)], s, rosters[s]) for s in D]
        for r in rows:
            r["y"] = y[r["t"]]
        outputs = ledger12.score(C, rows, blind)
        require(set(outputs) == SCORES)
        outputs[DIAG] = encode(
            dict(
                blind_sha256=blind,
                units=36,
                predictions=612,
                files={k: sha(v) for k, v in outputs.items()},
            )
        )
        for k, b in outputs.items():
            if verify:
                require(get(self.repo / k) == b, "rescore " + k)
            else:
                publish(self.work / "score" / k, b)
        return {k: sha(v) for k, v in outputs.items()}

    def verify(self, blind):
        if not self.chain:
            private(self.receipt)
            doc = read(self.repo / BLIND, blind)
            require(doc["dataset"] == ID and doc["smoke"] is self.smoke)
            self.files = doc["files"]
            self.counts = doc["counts"]
            self.chain = {k: digest(self.receipt / k / "receipt") for k in CHAIN}
            self.shards = read(self.receipt / "prepare" / "receipt", self.chain["prepare"])["data"][
                "shards"
            ]
            record = read(self.repo / ("archive.json" if self.smoke else "run_record.json"))
            require(
                record["score_receipt"] == self.chain["score"]
                and record["snapshot"] == self.lock
                and record["blind_sha256"] == blind,
                "archive",
            )
            require(set(self.files) == expected(self.counts))
        result = one("verify", partial(self.score, blind, True))
        require(result == read(self.receipt / "score" / "receipt", self.chain["score"])["data"])
        print("INDEPENDENT VERIFY", blind, "units=36 predictions=612 rescored=True", flush=True)

    def timed(self, name, fn):
        start = monotonic()
        result = fn()
        self.metrics[name] = monotonic() - start
        print("phase", name, "seconds", self.metrics[name], flush=True)
        return result

    def run(self):
        self.receipt.mkdir(mode=0o700)
        private(self.receipt)
        require(self.work.resolve() == self.work and self.repo.resolve() == self.repo)
        self.work.mkdir(parents=True, mode=0o700)
        self.repo.mkdir(parents=True, exist_ok=True)
        require(not any(self.repo.iterdir()), "preserve existing reports")
        for s in D:
            (self.work / f"graph-{s}").mkdir()
        self.files = self.timed("prepare-graphs", lambda: one("graphs", self.graphs))
        for s in D:
            self.shard(s).parent.mkdir(mode=0o700)
            self.shards[str(s)] = self.timed(
                f"prepare-source-{s}", lambda: one("prepare", partial(self.prepare, s))
            )
        self.commit("prepare", dict(shards=self.shards, graphs=self.files))
        self.timed("source", self.source)
        for stage, jobs in stages(self.counts):
            gpu = "target" if stage in ("train", "adjust", "deploy", "wrong1", "wrong2") else None
            self.timed(stage, lambda: self.batch(stage, jobs, gpu))
        blind = self.timed("freeze", lambda: one("freeze", self.freeze))
        self.commit("freeze", blind)
        print("BLIND FREEZE", blind, flush=True)
        (self.work / "score").mkdir()
        scores = self.timed("score", lambda: one("score", partial(self.score, blind, False)))
        for k, h in scores.items():
            publish(self.repo / k, get(self.work / "score" / k, h))
        self.commit("score", scores)
        print("SCORED", blind, "units=36 predictions=612", flush=True)
        self.timed("verify", partial(self.verify, blind))
        publish(self.receipt / "timing.json", encode(self.metrics))
        return blind

    def archive(self, blind, log):
        record = dict(
            snapshot=self.lock,
            blind_sha256=blind,
            diagnostic_sha256=digest(self.repo / DIAG),
            reports=str(self.repo.relative_to(ROOT)),
            log=str(log.relative_to(ROOT)),
            score_receipt=self.chain["score"],
            files={str(log.relative_to(ROOT)): digest(log)},
        )
        for k in [BLIND, DIAG, *SCORES]:
            record["files"][str((self.repo / k).relative_to(ROOT))] = digest(self.repo / k)
        publish(self.repo / ("archive.json" if self.smoke else "run_record.json"), encode(record))
