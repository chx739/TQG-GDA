"""Stage-scoped filesystem permissions and append-only external receipts."""

import argparse, subprocess, re, json
from common import (
    P,
    D,
    ROOT,
    REPO,
    RAW,
    INPUTS,
    PLAN,
    EXP,
    V6,
    DIRS,
    ARMS,
    PURE,
    OLD,
    unit,
    require,
    digest,
    regular,
    read,
    load,
    sha,
    encode,
    publish,
    blob,
    snapshot,
    assets,
    stats,
    Path,
    os,
    sys,
    stat,
    tempfile,
    np,
    monotonic,
)
from isolation import env, inventory, one, launch, guard, preflight, cards
from graphcpf_label_io import read_labels
from geometry import fixture, pack, index, Inputs, source_key, old_key
from engine import run, validate, load_state
from pool import Pool
from ledger import KEYS, render
from common import KEYS as OUTPUTS, tensor_sha
from scipy.special import expit

STAGES = (
    "init",
    "prepare-graphs",
    "prepare-source",
    "source",
    "source-ready",
    "target",
    "blind",
    "freeze",
    "score",
    "verify",
)
BLIND = "blind_manifest.json"
DIAG = "diagnostic_summary.json"
REPORTS = (
    "results_units.json",
    "results_aggregate.json",
    "REPORT.md",
    "scored_diagnostics.json",
    "diagnostic_manifest.json",
)
HIST = [EXP / "GraphCPF-v6/reports" / p for p in REPORTS[:2]]


def private(path, directory=False):
    require(
        path.is_absolute()
        and path.resolve() == path
        and path.stat().st_uid == os.getuid()
        and stat.S_IMODE(path.stat().st_mode) == (0o700 if directory else 0o600),
        str(path),
    )
    if directory:
        require(path.is_dir())
    else:
        regular(path)


def validate_dir(p):
    require(
        p.is_absolute()
        and p == p.resolve()
        and not p.is_relative_to(REPO)
        and not p.is_relative_to(Path(P["raw"])),
        str(p),
    )


def simulate(out, permute):
    guard([], [RAW, *HIST], [out], False)
    y = np.tile([0, 1, 0, 1], 4)
    if permute:
        y[:4] = y[:4][::-1]
    publish(out / "classes", "".join(f"{i}\n" for i in y).encode())
    files = {}
    for i, s, t in KEYS:
        name = unit(i, s, t)
        m = np.random.default_rng([81011, i, s, t]).normal(size=4)
        old = dict(
            width=64,
            seed=i,
            source=s,
            target=t,
            source_ids=fixture(s)["ids"],
            ids=fixture(t)["ids"],
            source_model_sha256=P["assets"][source_key(i, s)],
            source_ready_sha256=P["source_barrier"],
            margin=dict(C=m.tolist()),
            prob={k: expit(m / (j + 1)).tolist() for j, k in enumerate(OLD)},
        )
        files[name] = publish(out / name, encode(old))
    return files


def check_pins(mapping):
    for p, d in mapping.items():
        require(digest(p) == d, str(p))


def job_folder(i, s, t):
    return f"source{s}.{i}" if t is None else f"blind{s}-{t}.{i}"


class Workflow:
    def __init__(self, receipts, mode="formal", permute=False):
        validate_dir(receipts)
        self.receipts = receipts
        self.mode = mode
        self.synthetic = mode != "formal"
        self.permute = permute
        self.reports = receipts.parent / "reports" if self.synthetic else ROOT / "reports"
        self.files = {}
        self.weights = {}
        self.chain = {}
        # Keep a second copy outside the on-disk chain across pipeline stages.
        self.accepted = {}
        self.records = {}
        self.device = "cpu" if mode == "cpu" else "cuda"

    def receipt(self, stage):
        return self.receipts / (stage + ".json")

    def init(self):
        if self.synthetic:
            require(self.receipts.is_relative_to("/tmp"))
        self.receipts.mkdir(mode=0o700)
        private(self.receipts, True)
        if self.synthetic:
            self.reports.mkdir(mode=0o700)
            self.work = self.receipts.parent / "work"
            self.work.mkdir(mode=0o700)
            fixtures = self.work / "fixtures"
            fixtures.mkdir(mode=0o700)
            old = one("fixtures", lambda: simulate(fixtures, self.permute))
        else:
            base = ROOT / "results"
            base.mkdir(mode=0o700, exist_ok=True)
            require(base.resolve() == base)
            self.work = Path(tempfile.mkdtemp(prefix="formal.", dir=base))
            old = {unit(i, s, t): P["assets"][old_key(i, s, t)] for i, s, t in KEYS}
        require(not any((self.reports / k).exists() for k in (*REPORTS, BLIND, DIAG)))
        self.record(
            "init",
            dict(
                mode=self.mode,
                work=str(self.work),
                receipts=str(self.receipts),
                snapshot=snapshot(),
                environment=env(),
                lp_workers=workers(),
                selected_cards=cards(),
                history=old,
                plan=digest(PLAN),
                pins={str(k): v for k, v in assets().items()} if not self.synthetic else {},
            ),
        )

    def restore(self, stage):
        private(self.receipts, True)
        self.files = {}
        self.weights = {}
        self.chain = {}
        self.records = {}
        for key in STAGES[: STAGES.index(stage)]:
            p = self.receipt(key)
            private(p)
            payload = p.read_bytes()
            actual = sha(payload)
            if key in self.accepted:
                require(actual == self.accepted[key], "receipt drift " + key)
            r = json.loads(payload)
            require(r["previous"] == self.chain and r["stage"] == key and encode(r) == payload, key)
            info = r["data"]
            if key == "init":
                self.work = Path(info["work"])
                private(self.work, True)
                require(
                    info["mode"] == self.mode
                    and info["receipts"] == str(self.receipts)
                    and info["snapshot"] == snapshot()
                    and info["environment"] == env()
                    and info["plan"] == digest(PLAN),
                    "snapshot drift",
                )
                require(
                    self.work == self.receipts.parent / "work"
                    if self.synthetic
                    else self.work.parent == ROOT / "results" and self.work.name.startswith("formal.")
                )
            self.chain[key] = actual
            self.records[key] = info
            for k, v in info.get("files", {}).items():
                require(
                    k not in self.files
                    and (self.work / k).resolve() == self.work / k
                    and (self.work / k).is_relative_to(self.work)
                )
                self.files[k] = v
            for k, v in info.get("weights", {}).items():
                require(k not in self.weights)
                self.weights[k] = v
        if "prepare-graphs" in self.records:
            # All receivers (including independent score/verify) bind the prepared
            # order to the registered split before any data-bearing job starts.
            self.authorized = one("domain indices", self.registered_domains)
            require(encode(self.ids) == encode(self.authorized), "unregistered domain order")
        require(not self.receipt(stage).exists() or stage == "verify", "reused stage")
        if stage == "verify" and self.receipt(stage).exists():
            private(self.receipt(stage))
            previous = read(self.receipt(stage))
            require(encode(previous) == self.receipt(stage).read_bytes(), "noncanonical verification receipt")
            require(previous == dict(previous=self.chain, stage=stage, data=self.records["score"]))
        if not self.synthetic:
            require(self.records["init"]["pins"] == {str(k): v for k, v in assets().items()})
            require(
                self.records["init"]["history"]
                == {unit(i, s, t): P["assets"][old_key(i, s, t)] for i, s, t in KEYS}
            )

    def record(self, stage, data):
        for key, d in self.chain.items():
            require(digest(self.receipt(key)) == d)
        if stage == "verify" and self.receipt(stage).exists():
            require(data == self.records["score"])
            return digest(self.receipt(stage))
        d = publish(self.receipt(stage), encode(dict(stage=stage, previous=self.chain, data=data)))
        self.accepted[stage] = d
        return d

    @property
    def label(self):
        return self.work / "fixtures/classes" if self.synthetic else RAW

    def old(self, i, s, t):
        return self.work / "fixtures" / unit(i, s, t) if self.synthetic else V6 / old_key(i, s, t)

    def sandbox(self, keys=(), extra=(), out=None, cuda=False, labels=False):
        allowed = [self.work / k for k in keys] + list(extra)
        sensitive = {
            RAW,
            self.label,
            *HIST,
            *INPUTS.values(),
            *(V6 / k for k in P["assets"]),
            *(self.work / k for k in self.files),
            *(self.old(*k) for k in KEYS),
        }
        sensitive.update(self.receipt(k) for k in self.chain)
        if labels:
            sensitive.discard(self.label)
        else:
            require(self.label not in allowed)
        denied = list(sensitive - set(allowed))
        probes = guard(allowed, denied, [out] if out else [], cuda, late=[self.label] if labels else [])
        require(probes["denied"] > 0)
        for k in keys:
            p = self.work / k
            private(p.parent, True)
            private(p)
            require(digest(p) == self.files[k], k)
        return probes

    def index_access(self, s):
        require(type(s) is int and s in D, "unknown domain")
        return [] if self.synthetic else [INPUTS[f"data/idx_Mutagenicity_{s}.npy"]]

    def registered(self, s):
        return fixture(s)["ids"] if self.synthetic else index(s)

    def registered_domains(self):
        allowed = [p for s in D for p in self.index_access(s)]
        self.sandbox(extra=allowed)
        rows = [self.registered(s) for s in D]
        require(sorted(sum(rows, [])) == list(range(16 if self.synthetic else P["graph_count"])))
        return rows

    def labels(self, s, ids, allowed):
        require(encode(ids) == encode(allowed) == encode(self.authorized[s]), "unauthorized label order")
        regular(self.label)
        if self.synthetic:
            private(self.label)
        count = 16 if self.synthetic else P["graph_count"]
        return read_labels(self.label, ids, allowed, np.setdiff1d(np.arange(count), allowed), count)

    def shard_payload(self, s, ids, y):
        return encode(
            dict(source=s, ids=ids, y=y.tolist(), graph=self.files[f"graphs{s}/graphs.pt"], plan=digest(PLAN))
        )

    def graph_job(self, s, target):
        folder = ("target" if target else "graphs") + str(s)
        out = self.work / folder
        allowed = self.index_access(s)
        if not self.synthetic:
            allowed.extend(v for k, v in INPUTS.items() if not k.startswith("data/"))
        probes = self.sandbox(extra=allowed, out=out)
        if self.synthetic:
            data = fixture(s)
        else:
            check_pins({v: P["pins"][k] for k, v in INPUTS.items() if v in allowed})
            ids = index(s)
            data = pack(Inputs(P).graphs(ids), ids)
        d = publish(out / "graphs.pt", blob(data))
        if target:
            require(d == self.files[f"graphs{s}/graphs.pt"], "graph role drift")
        return dict(files={folder + "/graphs.pt": d}, ids=data["ids"], probes=probes)

    def shard_job(self, s):
        folder = f"shard{s}"
        out = self.work / folder
        key = f"graphs{s}/graphs.pt"
        probes = self.sandbox([key], extra=self.index_access(s), out=out, labels=True)
        allowed = self.registered(s)
        ids = load(self.work / key)["ids"]
        require(encode(ids) == encode(self.ids[s]) == encode(allowed), "unregistered source graph order")
        data = self.shard_payload(s, ids, self.labels(s, ids, allowed))
        return dict(files={folder + "/labels": publish(out / "labels", data)}, probes=probes)

    @property
    def ids(self):
        return self.records["prepare-graphs"]["ids"]

    def train_job(self, i, s, t):
        folder = job_folder(i, s, t)
        out = self.work / folder
        g, l = f"graphs{s}/graphs.pt", f"shard{s}/labels"
        keys = [g, l]
        if t is not None:
            target = f"target{t}/graphs.pt"
            keys.append(target)
            keys.append(f"source{s}.{i}/{i}-M{s}.state")
        extra = [] if self.synthetic else [V6 / source_key(i, s)]
        if t is not None:
            extra.append(self.old(i, s, t))
            if not self.synthetic:
                extra.append(self.old(i, s, t).with_suffix(".net"))
        probes = self.sandbox(keys, extra, out, self.device == "cuda")
        if t is not None:
            check_pins({self.old(i, s, t): self.records["init"]["history"][unit(i, s, t)]})
        probes["lp_workers"] = workers()
        probes["lp_denied"] = ["raw", "shards", "graphs", "CUDA", "writes"]

        src = load(self.work / g)
        shard = read(self.work / l)
        require(
            shard["source"] == s
            and shard["graph"] == self.files[g]
            and shard["plan"] == digest(PLAN)
            and encode(src["ids"]) == encode(shard["ids"]) == encode(self.authorized[s])
        )
        require(len(shard["y"]) == len(src["ids"]) and set(shard["y"]) <= {0, 1})
        tgt = None if t is None else load(self.work / target)
        if tgt:
            require(
                encode(tgt["ids"]) == encode(self.authorized[t])
                and not set(tgt["ids"]).intersection(src["ids"])
            )
        files = {}
        weights = {}
        denied = [self.label, RAW, *[self.work / k for k in self.files if k.endswith(("labels", ".pt"))]]
        with Pool(workers(), denied=denied, writable_probe=PLAN, phase="blind") as pool:
            start = monotonic()
            f, w = run(
                pool,
                i,
                s,
                t,
                src,
                tgt,
                np.asarray(shard["y"]),
                self.device,
                self.synthetic,
                out,
                self.work / f"source{s}.{i}",
                self.files,
                self.old(i, s, t),
            )
            files.update({folder + "/" + k: v for k, v in f.items()})
            weights.update(w)
        probes.update(task=folder, seconds=monotonic() - start)
        if not self.synthetic and i == 0:
            print("FIRST", folder, "seconds", round(probes["seconds"], 3), flush=True)
        return dict(files=files, weights=weights, probes=probes)

    def audit(self, s, t):
        names = [f"{i}-M{s}" if t is None else unit(i, s, t) for i in range(3)]
        extensions = [".diag", ".state"] if t is None else [".diag", ".fit", ".pred", ".pairs"]
        keys = [job_folder(i, s, t) + "/" + name + ext for i, name in enumerate(names) for ext in extensions]
        if t is None:
            keys.extend(
                [
                    f"graphs{s}/graphs.pt",
                    f"shard{s}/labels",
                    *([f"target{s}/graphs.pt"] if "target" in self.records else []),
                ]
            )
        self.sandbox(keys)
        for i, name in enumerate(names):
            folder = job_folder(i, s, t)
            base = self.work / folder
            diag = read(base / (name + ".diag"))
            require(diag["name"] == name)
            if t is None:
                h, ss, sc, weights = load_state(
                    base / (name + ".state"), self.files[folder + "/" + name + ".state"]
                )
                require(h.ids == self.ids[s] and set(weights) == set(PURE))
            else:
                pred = read(base / (name + ".pred"))
                validate(pred, name, self.ids[s], self.ids[t])
                weights = read(base / (name + ".fit"))
                require(set(weights) == set(ARMS[:2]))
                for k in ARMS:
                    key = f"{i}-M{s}" if k in PURE else name
                    require(pred["weights"][k] == self.weights[key + "/" + k])
            for k, v in weights.items():
                require(tensor_sha({k: v}) == self.weights[name + "/" + k] == diag["trace"][k]["hash"])
        return keys

    def barrier(self, full):
        expected = {f"{i}-M{s}/" + k for i, s, t in KEYS for k in PURE}
        tasks = [(s, None) for s in D]
        if full:
            expected.update(unit(i, s, t) + "/" + k for i, s, t in KEYS for k in ARMS[:2])
            tasks += DIRS
        require(set(self.weights) == expected and len(expected) == (96 if full else 24))
        keys = []
        for s, t in tasks:
            keys += one(f"audit{s}-{t}", lambda: self.audit(s, t))
        require(sorted(keys) == sorted(self.files))
        return dict(count=len(expected), identity=sha(encode(self.weights)))

    def manifest(self, diag):
        return dict(
            run=self.records["init"],
            receipts={k: v for k, v in self.chain.items() if STAGES.index(k) < STAGES.index("freeze")},
            ids=self.ids,
            weights=self.weights,
            files=self.files,
            diagnostic_sha256=diag,
            keys=OUTPUTS,
            units=36,
            predictions=540,
            fits=96,
            probes={k: r["probes"] for k, r in self.records.items() if "probes" in r},
            unit_weights={
                unit(i, s, t): [(f"{i}-M{s}" if k in PURE else unit(i, s, t)) + "/" + k for k in ARMS]
                for i, s, t in KEYS
            },
        )

    def payloads(self):
        units = {}
        for i, s, t in KEYS:
            name = unit(i, s, t)
            row = read(self.work / f"blind{s}-{t}.{i}/{name}.pred")
            validate(row, name, self.ids[s], self.ids[t])
            units[name] = row
        require(len(units) == 36 and sum(len(r["prob"]) for r in units.values()) == 540)
        return units

    def freeze(self):
        keys = [k for k in self.files if k.endswith((".pred", ".diag"))]
        self.sandbox(keys, out=self.reports)
        self.payloads()
        diagnostics = {Path(k).stem: read(self.work / k) for k in keys if k.endswith(".diag")}
        require(len(diagnostics) == 48)
        data = encode(diagnostics)
        manifest = encode(self.manifest(sha(data)))
        publish(self.reports / DIAG, data)
        return dict(blind=publish(self.reports / BLIND, manifest), diagnostics=sha(data))

    def check_external(self, expected, verify):
        require(
            expected
            and re.fullmatch("[0-9a-f]{64}", expected)
            and self.records["freeze"]["blind"] == expected == digest(self.reports / BLIND),
            "blind digest",
        )
        diag = digest(self.reports / DIAG)
        require(self.records["freeze"] == dict(blind=expected, diagnostics=diag), "unexpected freeze receipt")
        require(
            diag == self.records["freeze"]["diagnostics"] and sha(encode(self.manifest(diag))) == expected,
            "manifest mismatch",
        )
        if verify:
            r = self.records["score"]
            require(r["blind"] == expected and set(r["reports"]) == set(REPORTS))
            check_pins({self.reports / k: v for k, v in r["reports"].items()})
            expected_files = {k: r["reports"][k] for k in REPORTS[:-1]}
            require(
                read(self.reports / REPORTS[-1])
                == dict(blind_sha256=expected, files=expected_files, units=36, predictions=540),
                "score manifest mismatch",
            )
        else:
            require(not any((self.reports / k).exists() for k in REPORTS))

    def scoring(self, expected, verify):
        keys = [k for k in self.files if k.endswith((".pred", ".pairs"))]
        extra = [self.reports / BLIND, self.reports / DIAG]
        if not self.synthetic:
            extra.extend(HIST)
        if verify:
            extra.extend(self.reports / k for k in REPORTS)
        self.sandbox(keys, extra, None if verify else self.work / "scored", labels=True)
        self.check_external(expected, verify)
        units = self.payloads()

        def pairs(name):
            k = f"blind{name[3]}-{name[-1]}.{name[0]}/{name}.pairs"
            return load_state(self.work / k, self.files[k])

        domains = {unit(i, s, t): {"source": s, "target": t} for i, s, t in KEYS}

        def labels(name, role, ids):
            s = domains[name][role]
            y = self.labels(s, ids, self.authorized[s])
            # Every domain was prepared once in its source role. Reconstruct the
            # exact committed bytes without granting the scorer shard access.
            require(sha(self.shard_payload(s, ids, y)) == self.files[f"shard{s}/labels"], "label input drift")
            return y

        print("LABEL GATE PASSED", flush=True)
        files = render(units, labels, expected, pairs, self.synthetic)
        require(set(files) == set(REPORTS))
        if verify:
            for k, b in files.items():
                require(regular(self.reports / k).read_bytes() == b, "rescore mismatch " + k)
        else:
            for k, b in files.items():
                publish(self.work / "scored" / k, b)
        return dict(blind=expected, reports={k: sha(b) for k, b in files.items()})

    def check_external_after_publish(self, record):
        require(
            digest(self.reports / BLIND) == record["blind"]
            and digest(self.reports / DIAG) == self.records["freeze"]["diagnostics"]
        )
        check_pins({self.reports / k: d for k, d in record["reports"].items()})

    def publish_score(self, record):
        # The scorer only writes in its own empty staging directory.
        pending = {self.work / "scored" / k: d for k, d in record["reports"].items()}
        guard(
            list(pending),
            [RAW, self.label, *HIST, self.reports / BLIND, self.reports / DIAG],
            [self.reports],
            False,
            write_only=True,
        )
        check_pins(pending)
        for p, d in pending.items():
            data = p.read_bytes()
            require(sha(data) == d)
            publish(self.reports / p.name, data)
        return record

    def verify_inputs(self):
        if not self.synthetic:

            def check():
                self.sandbox(extra=list(assets()))
                check_pins(assets())
                return True

            one("input hashes", check)
        self.barrier(True)

        def old_check():
            old = {self.old(*k): self.records["init"]["history"][unit(*k)] for k in KEYS}
            self.sandbox(extra=list(old))
            check_pins(old)
            return True

        one("old pins", old_check)

    def jobs(self, stage):
        results = []
        if stage in ("prepare-graphs", "target", "prepare-source"):
            folder = {"prepare-graphs": "graphs", "target": "target", "prepare-source": "shard"}[stage]
            for s in D:
                (self.work / f"{folder}{s}").mkdir(mode=0o700)
            results = launch(
                [
                    (
                        stage + str(s),
                        None,
                        lambda s=s: (
                            self.shard_job(s)
                            if stage == "prepare-source"
                            else self.graph_job(s, stage == "target")
                        ),
                    )
                    for s in D
                ]
            )
        elif stage in ("source", "blind"):
            for offset in [0] if stage == "source" else [1, 2, 3]:
                size = len(cards()) if self.device == "cuda" else 1
                for j in range(0, 4, size):
                    selected = inventory() if self.device == "cuda" else [None]
                    times = {}
                    for i in range(3):
                        jobs = []
                        for k, s in enumerate(list(D)[j : j + size]):
                            t = (s + offset) % 4 if offset else None
                            folder = job_folder(i, s, t)
                            (self.work / folder).mkdir(mode=0o700)
                            jobs.append((folder, selected[k], lambda i=i, s=s, t=t: self.train_job(i, s, t)))
                        batch = launch(jobs)
                        for k, r in enumerate(batch):
                            times.setdefault(k, []).append(r["probes"]["seconds"])
                            if i == 2:
                                z = times[k]
                                r["probes"].update(
                                    first_seed_projection_s=3 * z[0],
                                    actual_s=sum(z),
                                    residual_s=sum(z) - 3 * z[0],
                                )
                        results += batch
        require(results)
        data = {
            field: {k: v for r in results for k, v in r.get(field, {}).items()}
            for field in ("files", "weights")
        }
        data["probes"] = [r["probes"] for r in results]
        if stage == "prepare-graphs":
            ids = data["ids"] = [r["ids"] for r in results]
            require(sorted(sum(ids, [])) == list(range(16 if self.synthetic else 4337)))
        return data

    def execute(self, stage, expected=None):
        start = monotonic()
        print("START", stage, flush=True)
        if stage == "init":
            self.init()
            print("RUN", self.work, "external", self.receipts, flush=True)
        else:
            self.restore(stage)
            if stage == "source-ready":
                data = self.barrier(False)
            elif stage == "freeze":
                self.verify_inputs()
                data = one(stage, self.freeze)
            elif stage in ("score", "verify"):
                verify = stage == "verify"
                self.check_external(expected, verify)
                self.verify_inputs()
                if not verify:
                    (self.work / "scored").mkdir(mode=0o700)
                data = one(stage, lambda: self.scoring(expected, verify))
                if not verify:
                    one("publish", lambda: self.publish_score(data))
                    self.check_external_after_publish(data)
            else:
                data = self.jobs(stage)
            d = self.record(stage, data)
            if stage == "source-ready":
                print("SOURCE READY", d)
            if stage in ("freeze", "score"):
                print("PUBLISHED", stage, d, flush=True)
            if stage == "freeze":
                print("BLIND FREEZE", data["blind"])
            if stage == "score":
                print("SCORED", expected, "units=36 predictions=540")
            if stage == "verify":
                print("INDEPENDENT VERIFY", expected, "units=36 predictions=540 rescored=True")
        print("END", stage, "exit=0 seconds", round(monotonic() - start, 3), flush=True)


def command(stage, receipt, mode, permute=False, expected=None):
    cmd = [
        sys.executable,
        "-B",
        "-u",
        str(ROOT / "src/entry.py"),
        stage,
        "--digest-dir",
        str(receipt),
        "--mode",
        mode,
    ]
    if permute:
        cmd.append("--permute")
    if expected:
        cmd.extend(["--blind-sha256", expected])
    return cmd


def stream(cmd):
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as process:
        lines = []
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        require(process.wait() == 0, "failed " + cmd[4])
    return "".join(lines)


def automatic(flow, runner=stream):
    logged = runner(command("pipeline", flow.receipts, flow.mode, flow.permute))
    matches = re.findall(r"^BLIND FREEZE ([0-9a-f]{64})$", logged, re.M)
    require(len(matches) == 1 and logged.count("BLIND FREEZE") == 1, "missing or duplicate freeze")
    expected = matches[0]
    for stage in ("score", "verify"):
        previous = "freeze" if stage == "score" else "score"
        receipts = re.findall(r"^PUBLISHED " + previous + r" ([0-9a-f]{64})$", logged, re.M)
        require(len(receipts) == 1, "missing or duplicate stage digest")
        flow.accepted[previous] = receipts[0]
        flow.restore(stage)
        flow.check_external(expected, stage == "verify")
        logged = runner(
            command(stage, flow.receipts, flow.mode, expected=expected) + ["--previous-sha256", receipts[0]]
        )
        marker = "SCORED" if stage == "score" else "INDEPENDENT VERIFY"
        require(
            logged.splitlines().count(
                f"{marker} {expected} units=36 predictions=540"
                + (" rescored=True" if stage == "verify" else "")
            )
            == 1,
            marker,
        )


def workers():
    n = int(os.environ.get("V8_LP", "1"))
    require(1 <= n <= P["lp_max"] and n * len(cards()) <= min(P["lp_max"], len(os.sched_getaffinity(0))))
    return n


def replay_geometry(s):
    from geometry import modules, extract, scales
    from transfer import cross, history

    allowed = [
        *INPUTS.values(),
        *[V6 / k for k in P["assets"] if k.startswith((f"source/M{s}/", f"blind/M{s}/"))],
    ]
    guard(allowed, [RAW, *HIST], [], True)
    ids = [index(j) for j in D]
    graphs = [pack(Inputs(P).graphs(row), row) for row in ids]
    result = {}
    with Pool(workers(), denied=[RAW, *allowed], writable_probe=PLAN, phase="blind") as pool:
        for i in range(3):
            nets = modules(i, s, ids[s], "cuda")
            h = extract(nets, graphs[s], "cuda")
            sc = scales(h, nets[-1])
            for t in D:
                if s == t:
                    continue
                g = extract(nets, graphs[t], "cuda")
                r = history(i, s, t, h.ids, g.ids)
                cross(pool, g, h, sc, r)
                result[unit(i, s, t)] = dict(source=h.audit, target=g.audit, replay=r.audit)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["preflight", "geometry", "automatic", "pipeline", "score", "verify"]
    )
    parser.add_argument("--mode", choices=["formal", "cpu", "cuda"], default="formal")
    parser.add_argument("--permute", action="store_true")
    parser.add_argument("--digest-dir", type=Path)
    parser.add_argument("--blind-sha256")
    parser.add_argument("--previous-sha256")
    parser.add_argument("--snapshot", default=os.environ.get("V8_SNAPSHOT"))
    a = parser.parse_args()
    os.umask(0o077)
    environment = env()
    require(environment["abi"] >= 3 and all(environment[k] == v for k, v in P["versions"].items()))
    code = sha(encode(snapshot()))
    print("ENV", environment, "LP", workers(), "cards", cards(), "SNAPSHOT", code, flush=True)
    if a.stage == "preflight":
        inventory(False)
        print("PREFLIGHT", encode(one("preflight", preflight)).decode())
        print("SNAPSHOT", code)
        return
    if a.stage == "geometry":
        for s in D:
            card = inventory()[s % len(cards())]
            print("GEOMETRY", encode(launch([(f"M{s}", card, lambda: replay_geometry(s))])[0]).decode())
        return
    require(a.digest_dir is not None and (a.stage in ("score", "verify")) == (a.blind_sha256 is not None))
    if a.mode == "formal":
        require(not a.permute and a.snapshot == code, "reviewed snapshot required")
        os.environ["V8_SNAPSHOT"] = code
    flow = Workflow(a.digest_dir, a.mode, a.permute)
    if a.previous_sha256 is not None:
        require(a.stage in ("score", "verify") and re.fullmatch("[0-9a-f]{64}", a.previous_sha256))
        flow.accepted["freeze" if a.stage == "score" else "score"] = a.previous_sha256
    if a.stage == "verify" and not flow.receipt("verify").exists():
        require(a.previous_sha256 is not None, "first verify requires published score receipt digest")
    if a.stage == "automatic":
        automatic(flow)
    elif a.stage == "pipeline":
        if not flow.synthetic:
            inventory()
            result = one("preflight", preflight)
            require(result["snapshot"] == code)
            print("PREFLIGHT", result["snapshot"], result["pins"], result["probes"], result["opportunity"])
        for stage in STAGES[:-2]:
            require(sha(encode(snapshot())) == code)
            flow.execute(stage)
    else:
        flow.execute(a.stage, a.blind_sha256)
