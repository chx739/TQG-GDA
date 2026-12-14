"""Stage-scoped filesystem permissions and append-only external receipts."""

import argparse, subprocess, re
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
from isolation import env, inventory, one, launch, guard, preflight, geometry_check
from graphcpf_label_io import read_labels
from geometry import fixture, pack, index, Inputs, source_key, old_key
from branch import run, checked_state, state_key
from fusion import combine, check_r
from ledger import KEYS, render
from scipy.special import expit

STAGES = (
    "init",
    "prepare-graphs",
    "prepare-source",
    "source",
    "source-ready",
    "target",
    "blind",
    "r-ready",
    "combine",
    "freeze",
    "score",
    "verify",
)
BLIND = "blind_manifest.json"
DIAG = "diagnostic_summary.json"
REPORTS = ("results_units.json", "results_aggregate.json", "REPORT.md", "diagnostic_manifest.json")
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
        self.records = {}
        self.device = "cpu" if mode == "cpu" else "cuda"

    def receipt(self, stage):
        return self.receipts / (stage + ".json")

    def init(self):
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
            r = read(p)
            require(r["previous"] == self.chain and r["stage"] == key and encode(r) == p.read_bytes(), key)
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
            self.chain[key] = digest(p)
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
        require(not self.receipt(stage).exists(), "reused stage")
        if not self.synthetic:
            require(self.records["init"]["pins"] == {str(k): v for k, v in assets().items()})
            require(
                self.records["init"]["history"]
                == {unit(i, s, t): P["assets"][old_key(i, s, t)] for i, s, t in KEYS}
            )

    def record(self, stage, data):
        for key, d in self.chain.items():
            require(digest(self.receipt(key)) == d)
        return publish(self.receipt(stage), encode(dict(stage=stage, previous=self.chain, data=data)))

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

    def labels(self, ids):
        regular(self.label)
        if self.synthetic:
            private(self.label)
        count = 16 if self.synthetic else P["graph_count"]
        return read_labels(self.label, ids, ids, np.setdiff1d(np.arange(count), ids), count)

    def graph_job(self, s, target):
        folder = ("target" if target else "graphs") + str(s)
        out = self.work / folder
        allowed = [] if self.synthetic else list(INPUTS.values())
        probes = self.sandbox(extra=allowed, out=out)
        if self.synthetic:
            data = fixture(s)
        else:
            check_pins({v: P["pins"][k] for k, v in INPUTS.items()})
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
        probes = self.sandbox([key], out=out, labels=True)
        ids = load(self.work / key)["ids"]
        require(ids == self.ids[s])
        data = dict(
            source=s, ids=ids, y=self.labels(ids).tolist(), graph=self.files[key], plan=digest(PLAN)
        )
        return dict(files={folder + "/labels": publish(out / "labels", encode(data))}, probes=probes)

    @property
    def ids(self):
        return self.records["prepare-graphs"]["ids"]

    def train_job(self, s, t):
        folder = f"source{s}" if t is None else f"blind{s}-{t}"
        out = self.work / folder
        g, l = f"graphs{s}/graphs.pt", f"shard{s}/labels"
        keys = [g, l]
        if t is not None:
            target = f"target{t}/graphs.pt"
            keys.append(target)
            keys.extend(k for k in self.files if k.startswith(f"source{s}/") and k.endswith(".pt"))
        extra = [] if self.synthetic else [V6 / source_key(i, s) for i in range(3)]
        probes = self.sandbox(keys, extra, out, self.device == "cuda")
        src = load(self.work / g)
        shard = read(self.work / l)
        require(
            shard["source"] == s
            and shard["graph"] == self.files[g]
            and shard["plan"] == digest(PLAN)
            and src["ids"] == shard["ids"] == self.ids[s]
        )
        require(len(shard["y"]) == len(src["ids"]) and set(shard["y"]) <= {0, 1})
        tgt = None if t is None else load(self.work / target)
        if tgt:
            require(tgt["ids"] == self.ids[t] and not set(tgt["ids"]).intersection(src["ids"]))
        files = {}
        weights = {}
        geometry = {}
        for i in range(3):
            f, w, info = run(
                i, s, t, src, tgt, shard["y"], self.device, self.synthetic, out, self.work / f"source{s}"
            )
            files.update({folder + "/" + k: v for k, v in f.items()})
            for k, v in w.items():
                if k in self.weights:
                    require(self.weights[k] == v)
                else:
                    weights[k] = v
            if info:
                geometry[f"{i}-M{s}"] = info
            if not self.synthetic:
                print("UNIT GROUP", folder, i, len(w), flush=True)
        return dict(files=files, weights=weights, geometry=geometry, probes=probes)

    def audit(self, s):
        prefixes = (f"shard{s}/", f"graphs{s}/", f"target{s}/", f"source{s}/", f"blind{s}-")
        keys = [k for k in self.files if k.startswith(prefixes)]
        old_sources = (
            {}
            if self.synthetic
            else {V6 / source_key(i, s): P["assets"][source_key(i, s)] for i in range(3)}
        )
        self.sandbox(keys, list(old_sources))
        check_pins(old_sources)
        found = {}
        for k in keys:
            if not k.endswith(".pt") or k.endswith("/graphs.pt"):
                continue
            name = Path(k).stem
            _, rep = checked_state(self.work / k, name, self.weights[name])
            require(rep == read(self.work / (k[:-3] + ".trace")))
            require(rep["source"] == s and rep["steps"] == (2 if self.synthetic else 1700))
            require(
                rep["arm"] in ARMS
                and rep["seed"] in range(3)
                and name.startswith(f"{rep['seed']}-M{s}-")
                and name.endswith("-" + rep["arm"])
            )
            require(name not in found)
            found[name] = [rep["init"], rep["order"], rep["lr"]]
        for i in range(3):
            require(
                len({tuple(v) for k, v in found.items() if k.startswith(f"{i}-")}) == 1, "pairing drift"
            )
        for k in keys:
            if k.endswith(".R"):
                i, a, t = next(x for x in KEYS if unit(*x) == Path(k).stem)
                require(a == s)
                check_r(read(self.work / k), i, s, t, self.ids, self.weights)
        return sorted(found)

    def barrier(self, full):
        names = {state_key(i, s, a, t) for i, s, t in KEYS for a in (ARMS if full else PURE)}
        require(set(self.weights) == names and len(names) == (108 if full else 36))
        results = launch([(f"audit{s}", None, lambda s=s: self.audit(s)) for s in D])
        require(sorted(sum(results, [])) == sorted(names))
        require(len(self.records["source"]["geometry"]) == 12)
        if full:
            require({Path(k).stem for k in self.files if k.endswith(".R")} == {unit(*x) for x in KEYS})
        return dict(count=len(names), identity=sha(encode(self.weights)))

    def combine_job(self, i, s, t):
        name = unit(i, s, t)
        k = f"blind{s}-{t}/{name}.R"
        out = self.work / ("combine" + name)
        old = self.old(i, s, t)
        probes = self.sandbox([k], [old], out)
        require(digest(old) == self.records["init"]["history"][name])
        row = read(self.work / k)
        check_r(row, i, s, t, self.ids, self.weights)
        data = combine(row, read(old), i, s, t)
        return dict(files={"combine" + name + "/pred": publish(out / "pred", encode(data))}, probes=probes)

    def manifest(self, diag):
        return dict(
            run=self.records["init"],
            receipts={k: v for k, v in self.chain.items() if STAGES.index(k) < STAGES.index("freeze")},
            ids=self.ids,
            weights=self.weights,
            files=self.files,
            diagnostic_sha256=diag,
            keys=P["keys"],
            units=36,
            predictions=972,
            fits=108,
            unit_weights={unit(i, s, t): [state_key(i, s, a, t) for a in ARMS] for i, s, t in KEYS},
        )

    def payloads(self, history):
        units = {}
        for i, s, t in KEYS:
            name = unit(i, s, t)
            row = read(self.work / f"blind{s}-{t}/{name}.R")
            check_r(row, i, s, t, self.ids, self.weights)
            pred = read(self.work / f"combine{name}/pred")
            if history:
                old = self.old(i, s, t)
                require(digest(old) == self.records["init"]["history"][name])
                original = read(old)
            else:
                original = dict(
                    width=64,
                    seed=i,
                    source=s,
                    target=t,
                    ids=self.ids[t],
                    source_ids=self.ids[s],
                    source_model_sha256=P["assets"][source_key(i, s)],
                    source_ready_sha256=P["source_barrier"],
                    margin=pred["margin"],
                    prob=pred["prob"],
                )
            require(encode(combine(row, original, i, s, t)) == encode(pred), "fusion mismatch " + name)
            units[name] = pred
        require(len(units) == 36 and sum(len(u["prob"]) for u in units.values()) == 972)
        return units

    def freeze(self):
        keys = [k for k in self.files if k.endswith((".R", "/pred", ".diag", ".trace"))]
        self.sandbox(keys, out=self.reports)
        units = self.payloads(False)
        training = {Path(k).stem: read(self.work / k) for k in keys if k.endswith(".trace")}
        require({k: r["final"] for k, r in training.items()} == self.weights)
        diagnostics = {}
        for i, s, t in KEYS:
            name = unit(i, s, t)
            diag = read(self.work / f"blind{s}-{t}/{name}.diag")
            require(
                diag["fallback"] == 0
                and diag["geometry"][0] == self.records["source"]["geometry"][f"{i}-M{s}"]["geometry"]
            )
            require(diag["Full"]["SS"]["cache"] == self.records["source"]["geometry"][f"{i}-M{s}"]["cache"])
            diagnostics[name] = dict(**diag, fusion=units[name]["fusion"])
        cosines = {}
        for s, t in DIRS:
            cosines[f"M{s}->M{t}"] = {
                k: stats([diagnostics[unit(i, s, t)]["sign"][k]["cosine"] for i in range(3)])
                for k in ("d", "rho_d", "v", "mixed")
            }
        cosines["macro"] = {
            k: stats([r[k]["mean"] for r in cosines.values()]) for k in ("d", "rho_d", "v", "mixed")
        }
        data = encode(dict(training=training, units=diagnostics, cosines=cosines))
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
        require(
            diag == self.records["freeze"]["diagnostics"] and sha(encode(self.manifest(diag))) == expected,
            "manifest mismatch",
        )
        if verify:
            r = self.records["score"]
            require(r["blind"] == expected and set(r["reports"]) == set(REPORTS))
            check_pins({self.reports / k: v for k, v in r["reports"].items()})
        else:
            require(not any((self.reports / k).exists() for k in REPORTS))

    def scoring(self, expected, verify):
        keys = [k for k in self.files if k.endswith((".R", "/pred"))]
        extra = [self.reports / BLIND, self.reports / DIAG, *(self.old(*x) for x in KEYS)]
        if not self.synthetic:
            extra.extend(HIST)
        if verify:
            extra.extend(self.reports / k for k in REPORTS)
        self.sandbox(keys, extra, None if verify else self.work / "scored", labels=True)
        self.check_external(expected, verify)
        units = self.payloads(True)
        diagnostics = read(self.reports / DIAG)

        def labels(name, ids):
            require(ids == self.ids[int(name[-1])])
            return self.labels(ids)

        print("LABEL GATE PASSED", flush=True)
        files = render(units, labels, expected, diagnostics, self.synthetic)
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
                jobs = []
                for s in D:
                    t = (s + offset) % 4 if offset else None
                    folder = f"source{s}" if t is None else f"blind{s}-{t}"
                    (self.work / folder).mkdir(mode=0o700)
                    jobs.append((folder, s, lambda s=s, t=t: self.train_job(s, t)))
                for group in [[j] for j in jobs] if self.mode == "serial" else [jobs]:
                    cards = inventory() if self.device == "cuda" else [None] * 4
                    results += launch(
                        [(folder, cards[0 if self.mode == "serial" else s], fn) for folder, s, fn in group]
                    )
        elif stage == "combine":
            for start in range(0, 36, 4):
                group = KEYS[start : start + 4]
                for x in group:
                    (self.work / ("combine" + unit(*x))).mkdir(mode=0o700)
                results += launch([(unit(*x), None, lambda x=x: self.combine_job(*x)) for x in group])
        require(results)
        data = {
            field: {k: v for r in results for k, v in r.get(field, {}).items()}
            for field in ("files", "weights", "geometry")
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
            if stage in ("source-ready", "r-ready"):
                data = self.barrier(stage == "r-ready")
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
            if stage == "r-ready":
                print("R READY", d)
            if stage == "freeze":
                print("BLIND FREEZE", data["blind"])
            if stage == "score":
                print("SCORED", expected, "units=36 predictions=972")
            if stage == "verify":
                print("INDEPENDENT VERIFY", expected, "units=36 predictions=972 rescored=True")
        print("END", stage, "exit=0 seconds", round(monotonic() - start, 3), flush=True)


def command(stage, receipt, mode, permute=False, expected=None):
    cmd = [
        sys.executable,
        "-B",
        "-u",
        str(Path(__file__).resolve()),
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
        flow.restore(stage)
        flow.check_external(expected, stage == "verify")
        logged = runner(command(stage, flow.receipts, flow.mode, expected=expected))
        marker = "SCORED" if stage == "score" else "INDEPENDENT VERIFY"
        require(
            logged.splitlines().count(
                f"{marker} {expected} units=36 predictions=972"
                + (" rescored=True" if stage == "verify" else "")
            )
            == 1,
            marker,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=[*STAGES, "preflight", "geometry", "automatic", "pipeline"])
    parser.add_argument("--mode", choices=["formal", "cpu", "serial", "parallel"], default="formal")
    parser.add_argument("--permute", action="store_true")
    parser.add_argument("--digest-dir", type=Path)
    parser.add_argument("--blind-sha256")
    a = parser.parse_args()
    os.umask(0o077)
    print("ENV", env(), flush=True)
    if a.stage in ("preflight", "geometry"):
        cards = inventory()
        if a.stage == "preflight":
            print("PREFLIGHT", one("preflight", preflight))
        else:
            print("GEOMETRY", launch([(f"M{s}", cards[s], lambda s=s: geometry_check(s)) for s in D]))
        return
    require(a.digest_dir is not None and (a.stage in ("score", "verify")) == (a.blind_sha256 is not None))
    require(not a.permute or a.mode != "formal")
    flow = Workflow(a.digest_dir, a.mode, a.permute)
    if a.stage == "automatic":
        automatic(flow)
    elif a.stage == "pipeline":
        if not flow.synthetic:
            inventory()
            print("PREFLIGHT", one("preflight", preflight))
        for stage in STAGES[:-2]:
            flow.execute(stage)
    else:
        flow.execute(a.stage, a.blind_sha256)


if __name__ == "__main__":
    start = monotonic()
    try:
        main()
    except BaseException:
        print("EXIT 1 seconds", monotonic() - start, flush=True)
        raise
    print("EXIT 0 seconds", monotonic() - start, flush=True)
