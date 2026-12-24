"""Restricted Linux jobs. Parent dispatches only metadata, never labels or tensors."""
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import traceback

from v251_design import ROOT, REPO, CFG, GRID, need, read, put, sha, encode, digest


def query_card(index):
    def query(field):
        return subprocess.check_output(["nvidia-smi", "-i", str(index), "--query-"+field,
                                        "--format=csv,noheader,nounits"], text=True).strip()
    name, pci, uuid, total, used, driver = map(str.strip, query(
        "gpu=name,pci.bus_id,uuid,memory.total,memory.used,driver_version").split(","))
    need(int(used) < 512 and not query("compute-apps=pid"), "GPU already in use")
    return dict(index=index, name=name, pci=pci, uuid=uuid, total_mib=int(total),
                used_mib=int(used), driver=driver)


def dispatch(fn, jobs, cards=(None,), width=1):
    """Fork before numerical libraries load. One isolated child per fit or direction."""
    active, pending = {}, iter(jobs)
    failed = exhausted = False
    available = list(cards) * width
    need(available, "empty scheduling pool")
    while True:
        while available and not (failed or exhausted):
            args = next(pending, None)
            if args is None:
                exhausted = True
                break
            card = available.pop(0)
            sys.stdout.flush()
            pid = os.fork()
            if not pid:
                try:
                    os.closerange(3, os.sysconf("SC_OPEN_MAX"))
                    os.dup2(os.open("/dev/null", os.O_RDONLY), 0)
                    fn(card, *args)
                    sys.stdout.flush()
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
            active[pid] = (card, args)
        if not active:
            break
        pid, status = os.wait()
        card, args = active.pop(pid)
        available.append(card)
        rc = os.waitstatus_to_exitcode(status)
        print(fn.__name__, args, "pid", pid, "exit", rc, flush=True)
        failed |= rc != 0
    need(not failed, "role failed, preserve evidence and stop")


def runtime(card, scratch):
    import tempfile
    # Forked dispatchers may have cached a parent tempdir before confinement.
    tempfile.tempdir = None
    os.environ.update(CUDA_VISIBLE_DEVICES=card["uuid"] if card else "", TMPDIR=str(scratch),
                      HOME=str(scratch), XDG_CACHE_HOME=str(scratch), TORCHINDUCTOR_CACHE_DIR=str(scratch))


def device_for(card):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if card:
        need(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == card["name"],
             "visible GPU")
        torch.empty(1, device="cuda:0")
    return "cuda:0" if card else "cpu"


def ordered_ids(reg, d):
    import numpy as np
    paths = sorted(k for k in reg["pins"] if k.endswith(".npy"))
    need(len(paths) == 4 and paths[d].endswith(f"_{d}.npy"), "domain index")
    file = REPO / paths[d]
    need(sha(file) == reg["pins"][paths[d]], "index pin")
    ids = np.load(file, allow_pickle=False)
    need(ids.ndim == 1 and ids.dtype.kind in "iu" and
         ids.size == reg["inputs"]["graphs_by_domain"][str(d)] and
         len(set(ids.tolist())) == ids.size, "index shape")
    return ids.tolist()


def partition(reg):
    index = {d: ordered_ids(reg, d) for d in range(4)}
    need(sorted(sum(index.values(), [])) == list(range(reg["inputs"]["graphs"])), "partition")
    return index


def ordered_labels(tu, spec, ids):
    shard = tu.split_labels(tu.label_path(spec), sorted(ids), spec["graphs"])
    by_id = dict(zip(shard["gids"], shard["y"], strict=True))
    return dict(gids=ids, y=[by_id[i] for i in ids], classes=shard["classes"])


def guard(tu, allow, write, denied, card=None, scratch=None):
    runtime(card, scratch if scratch is not None else Path("/nonexistent"))
    return tu.restrict([ROOT / "src", *allow], write, denied, card, scratch)


def check_receipt(file, expected):
    need(sha(file) == expected, f"changed receipt {file}")
    return read(file)


class Production:
    def __init__(self, root, reg, binding, tu, cfg=CFG, grid=GRID):
        self.d = reg["dataset"]
        self.reg, self.tu, self.binding = reg, tu, binding
        self.cfg, self.grid = cfg, grid
        self.base = root
        self.input = reg["inputs"]
        self.label = tu.label_path(self.input)
        self.raw = [Path(self.input["raw_root"]) / k for k in self.input["raw_sha256"]]
        self.indices = sorted(REPO / k for k in reg["pins"] if k.endswith(".npy"))
        self.graphs = root / "graphs"
        self.shards = root / "shards"
        self.fits = root / "fits"
        self.blocks = root / "blocks"
        self.receipts = root / "receipts"
        self.domains = cfg["domains"]
        self.fit_jobs = [(s, se) for s in self.domains for se in cfg["seeds"]]
        self.jobs = [(s, se, t) for s, se in self.fit_jobs for t in self.domains if t != s]

    def prepare_graphs(self, card, preflight):
        out = [] if preflight else [self.graphs, self.receipts]
        audit = guard(self.tu, self.raw + self.indices, out, [self.label])
        graphs = self.tu.split_graphs(self.input, partition(self.reg))
        if preflight:
            print("unlabeled", self.d, {d: len(g) for d, g in graphs.items()}, audit)
            return
        pins = {str(d): put(self.graphs / str(d), rows) for d, rows in graphs.items()}
        put(self.receipts / "graphs.json", dict(pins=pins, audit=audit, binding=self.binding))

    def prepare_source(self, card, s):
        folder = self.shards / str(s)
        audit = guard(self.tu, [self.indices[s], self.label], [folder, self.receipts],
                      [self.graphs / str(s)])
        ids = ordered_ids(self.reg, s)
        pin = put(folder / "y", ordered_labels(self.tu, self.input, ids))
        put(self.receipts / f"shard-{s}.json",
            dict(binding=self.binding, s=s, order=digest(encode(ids)), sha256=pin, audit=audit))

    def initialize(self):
        self.base.mkdir(parents=True, exist_ok=False)
        for path in (self.graphs, self.shards, self.fits, self.blocks, self.receipts):
            path.mkdir(mode=0o700)
        for s in self.domains:
            (self.shards / str(s)).mkdir(mode=0o700)
        dispatch(self.prepare_graphs, [(False,)])
        dispatch(self.prepare_source, [(s,) for s in self.domains])
        self.preparation()

    def preparation(self):
        graphs = read(self.receipts / "graphs.json")
        need(graphs["binding"] == self.binding and graphs["audit"]["denied"], "preparation")
        shards = {}
        for s in self.domains:
            entry = read(self.receipts / f"shard-{s}.json")
            need(entry["s"] == s and entry["binding"] == self.binding and entry["audit"]["denied"],
                 "shard binding")
            shards[str(s)] = entry["sha256"]
        self.inputs = dict(graphs=graphs["pins"], shards=shards)
        self.input_sha = digest(encode(self.inputs))

    def identity(self, s, seed, t=None):
        inputs = [self.inputs["graphs"][str(s)], self.inputs["shards"][str(s)]]
        if t is not None:
            inputs.append(self.inputs["graphs"][str(t)])
        return dict(dataset=self.d, s=s, seed=seed, t=t, inputs=digest(encode(inputs)),
                    run=self.binding["run_id"], snapshot=self.binding["snapshot"])

    def folder(self, s, seed, t=None):
        return self.fits / f"{s}-{seed}" if t is None else self.blocks / f"{s}-{t}-{seed}"

    def receipt(self, s, seed, t=None):
        return self.receipts / (("fit-" if t is None else "block-") + self.folder(s, seed, t).name + ".json")

    def restore(self, card, prior, args, receipt_pin):
        """Same host and approved run only. Never import another run's labels or preprocessing."""
        folder = self.folder(*args)
        folder.mkdir()
        receipt = self.receipt(*args)
        receipt.touch(exist_ok=False)
        old = prior.folder(*args)
        name = "source.pt" if len(args) == 2 else "block.gz"
        allowed = [old / "cost.jsonl", old / name, prior.receipt(*args)]
        if len(args) == 3:
            allowed.extend([self.receipt(*args[:2]), old / "model.pt"])
        guard(self.tu, allowed, [folder, receipt], [self.label, self.shards / "0/y"])
        rec = check_receipt(prior.receipt(*args), receipt_pin)
        need(rec["identity"] == self.identity(*args) and rec["binding"] == self.binding
             and rec["exit_code"] == 0, "retry scope")
        if len(args) == 3:
            need(rec["source_pin"] == self.record(*args[:2])["sha256"], "retry parent")
        files = [(name, rec["sha256"]), ("cost.jsonl", rec["ledger"])]
        if len(args) == 3:
            files.append(("model.pt", rec["model"]))
        for filename, pin in files:
            with (old / filename).open("rb") as src, (folder / filename).open("xb") as dest:
                shutil.copyfileobj(src, dest)
            need(sha(folder / filename) == pin, "invalid retry input")
        receipt.write_bytes(encode(rec))
        need(sha(receipt) == receipt_pin, "noncanonical retry receipt")
        self.record(*args)

    def compute(self, card, s, seed, t=None):
        start = time.monotonic()
        started = time.time()
        folder = self.folder(s, seed, t)
        folder.mkdir()
        scratch = folder / "tmp"
        scratch.mkdir()
        src, labels = self.graphs / str(s), self.shards / str(s) / "y"
        allowed = [src, labels]
        other = [self.graphs / str(d) for d in self.domains if d not in (s, t)]
        denied = [self.label, *other] + [self.shards / str(d) / "y" for d in self.domains if d != s]
        source_pin = model_pin = None
        if t is not None:
            source_pin = self.record(s, seed)["sha256"]
            ckpt = self.folder(s, seed) / "source.pt"
            allowed += [ckpt, self.graphs / str(t)]
        # Only the assigned receipt file, not siblings, is writable from the compute process.
        receipt = self.receipt(s, seed, t)
        receipt.touch(exist_ok=False)
        audit = guard(self.tu, allowed, [folder, scratch, receipt], denied, card, scratch)
        device = device_for(card)
        import numpy as np
        import torch
        from v251_block import save_block, plain, validate
        from v251_gin import fit_source

        def graphs(d):
            return check_receipt(self.graphs / str(d), self.inputs["graphs"][str(d)])

        x = graphs(s)
        shard = check_receipt(labels, self.inputs["shards"][str(s)])
        need(shard["gids"] == [g["gid"] for g in x], "source order")
        y = np.asarray(shard["y"], dtype=np.int64)
        job = self.identity(s, seed, t)
        with (folder / "cost.jsonl").open("xb") as ledger:
            def log(row):
                ledger.write(encode(dict(row, elapsed=time.monotonic()-start)) + b"\n")
                ledger.flush()
            log(dict(stage="start", identity=job, card=card))
            try:
                if t is None:
                    checkpoint = fit_source(x, y, seed, device=device)
                    need(tuple(checkpoint["schedule"]) == (75, 25) and checkpoint["seed"] == seed,
                         "source schedule")
                    file = folder / "source.pt"
                    with file.open("xb") as stream:
                        torch.save(checkpoint, stream)
                    log(dict(stage="source", cost=plain(checkpoint["cost"])))
                else:
                    need(sha(ckpt) == source_pin, "changed source")
                    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=True)
                    need(tuple(checkpoint["schedule"]) == (75, 25), "schedule")
                    from v251_solver import solve
                    target = graphs(t)
                    pred, diag, cost, exports = solve(checkpoint, x, y, target, device,
                                                      self.cfg, self.grid)
                    ids = [g["gid"] for g in target]
                    result = plain(dict(identity=job, ids=ids, pred=pred, diagnostics=diag,
                                        cost=cost, source_cost=checkpoint["cost"],
                                        curves=checkpoint["curves"]))
                    validate(result, self.cfg, self.grid, job, ids)
                    need(set(exports) == set(self.cfg["wrong"]), "deployment keys")
                    for key, state in exports.items():
                        reference = checkpoint["states"]["A75" if key == "S01" else "O25"]
                        need(set(state) == set(reference)
                             and all(torch.is_tensor(a) and a.shape == reference[k].shape
                                     and torch.isfinite(a).all() for k, a in state.items()),
                             "model-only export")
                    model = folder / "model.pt"
                    with model.open("xb") as stream:
                        torch.save(dict(stat=checkpoint["stat"], states=exports), stream)
                    model_pin = sha(model)
                    log(dict(stage="solve", cost=result["cost"]))
                    file = folder / "block.gz"
                    save_block(file, result)
                if card:
                    torch.cuda.synchronize()
                log(dict(stage="complete", peak_gpu=torch.cuda.max_memory_allocated() if card else 0))
            except BaseException as exc:
                log(dict(stage="failed", error=type(exc).__name__))
                raise
        receipt.write_bytes(encode(dict(binding=self.binding, identity=job, sha256=sha(file),
            source_pin=source_pin, model=model_pin, audit=audit, card=card, seconds=time.monotonic()-start,
            started=started, ended=time.time(), exit_code=0, output_bytes=file.stat().st_size,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ledger=sha(folder / "cost.jsonl"), keys=0 if t is None else len(result["pred"]))))

    def record(self, s, seed, t=None):
        rec = read(self.receipt(s, seed, t))
        need(rec["exit_code"] == 0 and rec["binding"] == self.binding and rec["identity"] == self.identity(s, seed, t)
             and rec["audit"]["denied"] and rec["audit"]["abi"] >= 1
             and rec["keys"] == (0 if t is None else self.cfg["physical_keys"]), "job receipt")
        if t is not None:
            need(rec["source_pin"] == self.record(s, seed)["sha256"], "source lineage")
        return rec


    def neg_receipt(self, s, seed, t):
        return self.receipts / f"negative-{s}-{t}-{seed}.json"

    def negative(self, card, s, seed, t):
        """Deploy two fixed models without other domains' inputs or any labels."""
        start = time.monotonic()
        started = time.time()
        identity = self.identity(s, seed, t)
        target = self.graphs / str(t)
        files, pins = {}, {}
        for alt in self.domains:
            if alt in (s, t):
                continue
            files[str(alt)] = self.folder(s, seed, alt) / "model.pt"
            pins[str(alt)] = self.record(s, seed, alt)["model"]
        root = self.folder(s, seed, t)
        out = root / "negative.gz"
        receipt = self.neg_receipt(s, seed, t)
        scratch = root / "neg-tmp"
        scratch.mkdir()
        out.touch(exist_ok=False)
        receipt.touch(exist_ok=False)
        deny = [self.label, root / "block.gz", self.folder(s, seed) / "source.pt"]
        deny += [self.graphs / str(d) for d in self.domains if d != t]
        deny += [self.shards / str(d) / "y" for d in self.domains]
        audit = guard(self.tu, [target, *files.values()], [out, scratch, receipt], deny, card, scratch)
        device = device_for(card)
        import gzip
        import torch
        from v251_solver import infer_export
        from v251_block import validate_neg, plain
        graphs = check_receipt(target, self.inputs["graphs"][str(t)])
        ids = [g["gid"] for g in graphs]
        wrong = {}
        for alt, file in files.items():
            need(sha(file) == pins[alt], "mismatched negative control")
            model = torch.load(file, map_location="cpu", weights_only=True)
            need(set(model) == {"stat", "states"}, "unexpected export")
            wrong[alt] = plain(infer_export({"stat": model["stat"]}, graphs, device, model["states"]))
        item = dict(identity=identity, ids=ids, parents=pins, wrong=wrong)
        validate_neg(item, self.cfg, identity, ids, pins)
        out.write_bytes(gzip.compress(encode(item), compresslevel=3, mtime=0))
        if card:
            torch.cuda.synchronize()
        receipt.write_bytes(encode(dict(identity=identity, binding=self.binding,
            audit=audit, card=card, parents=pins, sha256=sha(out), started=started,
            ended=time.time(), seconds=time.monotonic()-start, exit_code=0,
            peak_gpu=torch.cuda.max_memory_allocated() if card else 0, output_bytes=out.stat().st_size,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, keys=4)))

    def neg_record(self, s, seed, t):
        rec = read(self.neg_receipt(s, seed, t))
        pins = {str(u): self.record(s, seed, u)["model"] for u in self.domains if u not in (s, t)}
        need(rec["binding"] == self.binding and rec["identity"] == self.identity(s, seed, t)
             and rec["parents"] == pins and rec["keys"] == 4 and rec["exit_code"] == 0
             and rec["audit"]["denied"] and rec["audit"]["abi"] >= 1, "negative receipt")
        return rec
