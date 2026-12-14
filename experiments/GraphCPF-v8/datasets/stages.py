"""Dataset-scoped V8 pipeline. New worker jobs retain the V8 receipt and publication protocol."""

import argparse
import os
import tempfile
from registry import (
    ID,
    NCI,
    RUN,
    P,
    PLAN,
    RAW,
    HERE,
    INPUTS,
    WORK,
    index,
    index_path,
    assets,
    snapshot,
    verify_files,
    unit,
    source_key,
    old_key,
    require,
    read,
    digest,
    sha,
    encode,
    Path,
    np,
)
from common import ROOT, D, DIRS, ARMS, PURE, blob, load, publish, monotonic, tensor_sha, json
from isolation import env, launch, one, guard, cards, inventory
from inputs import Graphs, fixture, labels
from checks import preflight, geometry
from compute import run, name_for
from accounts import render
from ledger import KEYS as TASKS
from exact import Pool
from engine import load_state, validate
import workflow as v8
from workflow import STAGES, BLIND, DIAG, REPORTS, private, job_folder, workers


def command(stage, receipt, mode, permute=False, expected=None):
    cmd = v8_command(stage, receipt, mode, permute, expected)
    cmd[3] = str(HERE / "entry.py")
    return cmd


v8_command = v8.command
v8.command = command
v8.HIST = []
v8.render = render


def simulate(out, permute):
    guard([], [RAW], [out], False)
    y = np.arange(48) % 2
    if permute:
        y[:12] = 1 - y[:12]
    return publish(out / "classes", "".join(f"{P['graph_classes'][j]}\n" for j in y).encode())


class Workflow(v8.Workflow):
    def __init__(self, receipts, mode="formal", permute=False):
        super().__init__(receipts, mode, permute)
        self.base = ROOT / "results" / ID
        if not self.synthetic:
            self.reports = ROOT / "reports" / ID
            require(all(p.resolve() == p for p in (self.base, self.reports)))
        self.reuse = NCI and not self.synthetic

    def init(self):
        if self.synthetic:
            require(self.receipts.is_relative_to("/tmp"))
        self.receipts.mkdir(mode=0o700)
        private(self.receipts, True)
        self.reports.mkdir(mode=0o700)
        require(not any((self.reports / k).exists() for k in (*REPORTS, BLIND, DIAG)))
        if self.synthetic:
            self.work = self.receipts.parent / "work"
            self.work.mkdir(mode=0o700)
            fixtures = self.work / "fixtures"
            fixtures.mkdir(mode=0o700)
            one("fixtures", lambda: simulate(fixtures, self.permute))
        else:
            self.base.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.work = Path(tempfile.mkdtemp(prefix="formal.", dir=self.base))
        self.record(
            "init",
            dict(
                dataset=ID,
                mode=self.mode,
                work=str(self.work),
                receipts=str(self.receipts),
                snapshot=snapshot(),
                environment=env(),
                lp_workers=workers(),
                selected_cards=cards(),
                plan=digest(PLAN),
                pins={} if self.synthetic else {str(k): v for k, v in assets().items()},
            ),
        )

    def restore(self, stage):
        private(self.receipts, True)
        self.files, self.weights, self.chain, self.records = {}, {}, {}, {}
        for key in STAGES[: STAGES.index(stage)]:
            p = self.receipt(key)
            private(p)
            raw = p.read_bytes()
            h = sha(raw)
            require(key not in self.accepted or self.accepted[key] == h, "receipt drift")
            r = json.loads(raw)
            require(encode(r) == raw and r["previous"] == self.chain and r["stage"] == key, key)
            info = r["data"]
            if key == "init":
                self.work = Path(info["work"])
                private(self.work, True)
                require(
                    (self.work == self.receipts.parent / "work")
                    if self.synthetic
                    else (self.work.parent == self.base and self.work.name.startswith("formal."))
                )
                require(
                    info["dataset"] == ID
                    and info["mode"] == self.mode
                    and info["receipts"] == str(self.receipts)
                    and info["snapshot"] == snapshot()
                    and info["environment"] == env()
                    and info["plan"] == digest(PLAN)
                    and info["pins"]
                    == ({} if self.synthetic else {str(k): v for k, v in assets().items()}),
                    "snapshot drift",
                )
                if stage not in ("score", "verify"):
                    require(info["lp_workers"] == workers() and info["selected_cards"] == cards())
            self.chain[key] = h
            self.records[key] = info
            for k, v in info.get("files", {}).items():
                path = self.work / k
                require(
                    k not in self.files
                    and path.resolve() == path
                    and path.is_relative_to(self.work)
                    and not Path(k).is_absolute()
                )
                self.files[k] = v
            for k, v in info.get("weights", {}).items():
                require(k not in self.weights)
                self.weights[k] = v
        if "prepare-graphs" in self.records:
            self.authorized = one("domain indices", self.registered_domains)
            require(encode(self.ids) == encode(self.authorized), "unregistered domain order")
        p = self.receipt(stage)
        if p.exists():
            private(p)
            require(
                stage == "verify"
                and p.read_bytes()
                == encode(dict(previous=self.chain, stage=stage, data=self.records["score"]))
            )

    def sandbox(self, keys=(), extra=(), out=None, cuda=False, labels=False):
        allowed = [self.work / k for k in keys] + list(extra)
        protected = {
            RAW,
            self.label,
            *INPUTS,
            *[self.work / k for k in self.files],
            *[self.receipt(k) for k in self.chain],
        }
        if NCI:
            protected.update(assets())
        if labels:
            protected.discard(self.label)
        require(self.label not in allowed)
        probes = guard(
            allowed,
            list(protected - set(allowed)),
            [out] if out else [],
            cuda,
            late=[self.label] if labels else [],
        )
        require(probes["denied"] > 0)
        for k in keys:
            p = self.work / k
            private(p.parent, True)
            private(p)
            require(digest(p) == self.files[k], k)
        return probes

    def index_access(self, s):
        return [] if self.synthetic else [index_path(s)]

    def registered(self, s):
        return fixture(s)["ids"] if self.synthetic else index(s)

    def registered_domains(self):
        self.sandbox(extra=[p for s in D for p in self.index_access(s)])
        rows = [self.registered(s) for s in D]
        require(sorted(sum(rows, [])) == list(range(48 if self.synthetic else P["graph_count"])))
        return rows

    def labels(self, s, ids, allowed):
        require(encode(allowed) == encode(self.authorized[s]))
        if self.synthetic:
            private(self.label)
        return labels(self.label, ids, allowed, 48 if self.synthetic else P["graph_count"])

    def graph_job(self, s, target):
        folder = ("target" if target else "graphs") + str(s)
        out = self.work / folder
        extra = [] if self.synthetic else [index_path(s), *[p for p in INPUTS if p.suffix == ".txt"]]
        probes = self.sandbox(extra=extra, out=out)
        data = fixture(s) if self.synthetic else Graphs().domain(index(s))
        h = publish(out / "graphs.pt", blob(data))
        if target:
            require(h == self.files[f"graphs{s}/graphs.pt"], "graph role drift")
        return dict(files={folder + "/graphs.pt": h}, ids=data["ids"], probes=probes)

    def jobs(self, stage):
        if stage != "prepare-graphs":
            return super().jobs(stage)
        for s in D:
            (self.work / f"graphs{s}").mkdir(mode=0o700)
        results = launch([(f"graphs{s}", None, lambda s=s: self.graph_job(s, False)) for s in D])
        ids = [r["ids"] for r in results]
        require(sorted(sum(ids, [])) == list(range(48 if self.synthetic else P["graph_count"])))
        return dict(
            files={k: v for r in results for k, v in r["files"].items()},
            ids=ids,
            probes=[r["probes"] for r in results],
        )

    def train_job(self, i, s, t):
        name = job_folder(i, s, t)
        out = self.work / name
        source_dir = self.work / job_folder(i, s, None)
        g, l = f"graphs{s}/graphs.pt", f"shard{s}/labels"
        keys = [g, l]
        extra = [WORK / source_key(i, s)] if self.reuse else []
        if t is not None:
            require(self.records["source-ready"]["count"] == 24, "missing source barrier")
            target = f"target{t}/graphs.pt"
            keys.extend([target, source_dir.name + "/" + name_for(i, s, None) + ".state"])
            if self.reuse:
                extra.extend(WORK / (old_key(i, s, t)[:-4] + ext) for ext in ("json", "lp", "pt"))
            else:
                keys.append(source_dir.name + "/" + name_for(i, s, None) + ".base")
        probes = self.sandbox(keys, extra, out, self.device == "cuda")
        src = load(self.work / g)
        shard = read(self.work / l)
        require(
            shard["source"] == s
            and shard["graph"] == self.files[g]
            and shard["plan"] == digest(PLAN)
            and encode(src["ids"]) == encode(shard["ids"]) == encode(self.authorized[s])
        )
        y = np.asarray(shard["y"])
        require(y.shape == (len(src["ids"]),) and y.dtype.kind in "iu" and np.isin(y, [0, 1]).all())
        tgt = None if t is None else load(self.work / target)
        if tgt:
            require(
                encode(tgt["ids"]) == encode(self.authorized[t]) and not set(src["ids"]) & set(tgt["ids"])
            )
        denied = [RAW, self.label, *extra, *[self.work / k for k in self.files]]
        start = monotonic()
        with Pool(workers(), denied=denied, writable_probe=PLAN, phase="blind") as pool:
            files, weights = run(
                pool,
                i,
                s,
                t,
                src,
                tgt,
                y,
                self.device,
                self.synthetic,
                out,
                source_dir,
                {k: self.files[k] for k in keys},
            )
        probes.update(
            task=name,
            lp_workers=workers(),
            seconds=monotonic() - start,
            lp_denied=["raw", "shards", "graphs", "CUDA", "writes"],
        )
        return dict(files={name + "/" + k: v for k, v in files.items()}, weights=weights, probes=probes)

    def audit(self, s, t):
        extensions = [".diag", ".state"] if t is None else [".diag", ".fit", ".pred", ".pairs"]
        if not self.reuse:
            extensions.append(".base")
        keys = [job_folder(i, s, t) + "/" + name_for(i, s, t) + ext for i in range(3) for ext in extensions]
        if t is None:
            keys.extend([f"graphs{s}/graphs.pt", f"shard{s}/labels"])
            if "target" in self.records:
                keys.append(f"target{s}/graphs.pt")
        self.sandbox(keys)
        for i in range(3):
            folder = job_folder(i, s, t)
            root = self.work / folder
            name = name_for(i, s, t)
            diag = read(root / (name + ".diag"))
            require(diag["name"] == name)
            if t is None:
                h, ss, sc, weights = load_state(
                    root / (name + ".state"), self.files[folder + "/" + name + ".state"]
                )
                require(h.ids == self.ids[s] and set(weights) == set(PURE))
            else:
                pred = read(root / (name + ".pred"))
                validate(pred, name, self.ids[s], self.ids[t])
                weights = read(root / (name + ".fit"))
                require(set(weights) == set(ARMS[:2]))
                for k in ARMS:
                    key = name_for(i, s, None) if k in PURE else name
                    require(pred["weights"][k] == self.weights[key + "/" + k])
            for k, v in weights.items():
                require(tensor_sha({k: v}) == self.weights[name + "/" + k] == diag["trace"][k]["hash"])
        return keys

    def barrier(self, full):
        expected = {name_for(i, s, None) + "/" + k for i, s, t in TASKS for k in PURE}
        tasks = [(s, None) for s in D]
        if full:
            expected.update(unit(i, s, t) + "/" + k for i, s, t in TASKS for k in ARMS[:2])
            tasks += DIRS
        require(set(self.weights) == expected and len(expected) == (96 if full else 24))
        keys = []
        for s, t in tasks:
            keys += one(f"audit{s}-{t}", lambda: self.audit(s, t))
        require(sorted(keys) == sorted(self.files))
        return dict(count=len(expected), identity=sha(encode(self.weights)))

    def manifest(self, diag):
        result = super().manifest(diag)
        result["unit_weights"] = {
            unit(i, s, t): [name_for(i, s, None if k in PURE else t) + "/" + k for k in ARMS]
            for i, s, t in TASKS
        }
        return result

    def verify_inputs(self):
        if not self.synthetic:

            def check():
                self.sandbox(extra=list(assets()))
                verify_files(assets())
                return True

            one("input hashes", check)
        self.barrier(True)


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
    os.environ.setdefault("V8_LP", str(RUN["lp_per_card"]))
    require(
        RUN["gpus"] == P["cards"]
        and RUN["threads"] == 1
        and os.environ["MKL_THREADING_LAYER"] == "SEQUENTIAL"
    )
    environment = env()
    require(environment["abi"] >= 3 and all(environment[k] == v for k, v in P["versions"].items()))
    code = sha(encode(snapshot()))
    print("ENV", environment, "LP", workers(), "cards", cards(), "SNAPSHOT", code, flush=True)
    if a.stage == "preflight":
        inventory(False)
        print("PREFLIGHT", encode(preflight()).decode())
        print("SNAPSHOT", code)
        return
    if a.stage == "geometry":
        geometry()
        return
    require(a.digest_dir is not None and (a.stage in ("score", "verify")) == (a.blind_sha256 is not None))
    if a.mode == "formal":
        require(not a.permute and a.snapshot == code, "reviewed snapshot required")
        os.environ["V8_SNAPSHOT"] = a.snapshot
    flow = Workflow(a.digest_dir, a.mode, a.permute)
    if a.previous_sha256 is not None:
        require(a.stage in ("score", "verify"))
        flow.accepted["freeze" if a.stage == "score" else "score"] = a.previous_sha256
    if a.stage == "verify" and not flow.receipt("verify").exists():
        require(a.previous_sha256 is not None, "first verify requires published score receipt digest")
    if a.stage == "automatic":
        v8.automatic(flow)
    elif a.stage == "pipeline":
        if not flow.synthetic:
            inventory()
            result = preflight()
            require(result["snapshot"] == code)
            print("PREFLIGHT", encode(result).decode(), flush=True)
        for stage in STAGES[:-2]:
            require(sha(encode(snapshot())) == code)
            flow.execute(stage)
    else:
        flow.execute(a.stage, a.blind_sha256)
