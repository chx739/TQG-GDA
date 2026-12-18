"""The clean broker schedules roles. Only commitments and operational counters return."""

from functools import partial
import resource
from runtime13 import (
    ROOT,
    REPO,
    P,
    Path,
    os,
    torch,
    np,
    read,
    encode,
    sha,
    get,
    publish,
    blob,
    load,
    require,
    launch,
    guard,
    monotonic,
    inventory,
    snapshot,
    environment,
    pins,
)
import inputs13 as inp
import jobs13 as jobs
from jobs13 import D, I

TRACKS = "U"  # Formal scope 1.1. Never schedule the historical S arm.
UNITS = [(s, t, i) for s in D for t in D if s != t for i in I]


class Role:
    def __init__(self, b, name, deps, cuda):
        self.cfg, self.plan, self.raw = b.cfg, b.plan, b.raw
        self.smoke = b.smoke
        self.epochs, self.steps = (2, 2) if self.smoke else (200, 100)
        self.work, self.name = b.work, name
        self.out = b.work / name
        self.deps = {k: b.files[k] for k in deps}
        self.files = {}
        self.times = {}
        self.device = "cuda" if cuda else "cpu"

    def load(self, k):
        p = self.work / k
        return (read if k.endswith(".json") else load)(p, self.deps[k])

    def save(self, k, x):
        self.files[f"{self.name}/{k}"] = publish(
            self.out / k, encode(x) if k.endswith(".json") else blob(x)
        )

    def run(self, fn, args, extra, deny):
        self.start = start = monotonic()
        cuda = self.device == "cuda"
        evidence = guard([*(self.work / k for k in self.deps), *extra], deny, [self.out], cuda)
        evidence["inputs"] = sorted(self.deps)
        fn(self, *args)
        if cuda:
            torch.cuda.synchronize()
            self.times["gpu_peak"] = torch.cuda.max_memory_reserved()
        self.times.update(
            wall=monotonic() - start,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            landlock=evidence,
        )
        return dict(files=self.files, times=self.times)


class Broker:
    def __init__(self, dataset, work, smoke=False, cuda=False, slots=(1, 1, 1)):
        self.plan = read(ROOT / "configs/plan.json")
        require(dataset in self.plan["dataset_order"])
        self.cfg = read(ROOT / f"datasets/{dataset}/plan.json")
        require(self.cfg["dataset"] == dataset)
        require(self.cfg["active_tracks"] == list(TRACKS) and self.plan["track_prefixes"] == ["U/"])
        require(self.cfg["predictions"] == 2520 and self.cfg["outputs_per_unit"] == 70)
        self.raw = Path(os.environ[self.cfg["raw_root_env"]])
        require(self.raw.is_absolute() and self.raw.resolve() == self.raw)
        self.work = work
        self.smoke, self.cuda = smoke, cuda
        self.slots = slots if isinstance(slots, dict) else {r: slots for r in TRACKS}
        self.files, self.records, self.phases = {}, {}, []
        self.pending = []
        self.launcher = None
        self.restricted = False
        self.indices = [] if smoke else inp.index_files(self.cfg, REPO)
        self.label = inp.label_path(self.cfg, self.raw)
        self.forbidden = [ROOT / "scripts/formal.sh"]
        if not smoke:
            self.forbidden.append(self.label)
        if not smoke and dataset == "Mutagenicity":
            self.forbidden.append(self.raw / "Mutagenicity_edge_labels.txt")
        if not smoke:
            # Negative probes for every other source and track, even before replay.
            import history13

            self.forbidden.extend(
                history13.history_files(self.cfg, r, REPO, s, 0)[1] for r in TRACKS for s in D
            )
        self.snap = snapshot(dataset)

    def start(self):
        require(self.work.is_absolute() and self.work.resolve() == self.work)
        self.work.mkdir(mode=0o700)
        if self.cuda:
            inventory()

        self.launcher = Launcher(self)

    def close(self):
        if self.launcher:
            self.launcher.close()
            self.launcher = None

    def coordinated(self, fn):
        from runtime13 import one, check_denied

        require(self.launcher is not None)

        def restricted():
            self.restricted = True
            evidence = guard([], self.deny())
            fn(self)
            # Re-probe including all files that appeared after initial restriction.
            check_denied(self.deny())
            evidence["denied_after"] = len(self.deny())
            self.records["coordinator_" + fn.__name__] = evidence
            return dict(files=self.files, records=self.records, phases=self.phases)

        data = one("coordinate", restricted, keep=(self.launcher.socket.fileno(),))
        self.files, self.records, self.phases = data["files"], data["records"], data["phases"]

    def deny(self):
        return self.forbidden + [self.work / k for k in self.files]

    def job(self, name, fn, args=(), deps=(), extra=(), s=0, gpu=False):
        gpu = gpu and self.cuda
        role = Role(self, name, deps, gpu)
        card = P["devices"][s][2] if gpu else f"cpu{s}"
        if fn.__module__ == jobs.__name__:
            require(self.launcher is not None, "start broker before role dispatch")
            body = dict(
                name=name,
                kind=fn.__name__,
                args=args,
                card=card,
                cuda=gpu,
                deps=role.deps,
                extra=list(map(str, extra)),
                deny=list(map(str, self.deny())),
            )
            call = partial(self.launcher.request, body)
        else:
            # Synthetic timing/test callbacks only, outside the production coordinator.
            require(not self.restricted)
            role.out.mkdir(mode=0o700)
            call = partial(role.run, fn, args, extra, self.deny())
        self.pending.append((name, card, call))

    def stage(self, name, limit):
        start = monotonic()
        if any(card.startswith("GPU-") for _, card, _ in self.pending):
            if self.restricted:
                self.launcher.request({"inventory": True})
            else:
                inventory()
        keep = (self.launcher.socket.fileno(),) if self.launcher else ()
        results = launch(self.pending, limit, keep=keep)
        for (key, _, _), row in zip(self.pending, results, strict=True):
            require(not self.files.keys() & row["files"].keys())
            self.files.update(row["files"])
            self.records[key] = row["times"]
        elapsed = monotonic() - start
        self.phases.append(
            dict(name=name, seconds=elapsed, jobs=len(results), jobs_per_second=len(results) / elapsed)
        )
        print("phase", name, len(results), round(elapsed, 3), flush=True)
        self.pending.clear()

    def views(self, topology=False):
        for r in TRACKS:
            extra = [] if self.smoke else [*self.indices, *inp.raw_files(self.cfg, r, self.raw)]
            self.job(f"graphs{r}", jobs.graphs, (r,), extra=extra)
            self.stage("graphs" + r, 1)
            if topology:
                self.job("topology" + r, jobs.topology, (r,), [f"graphs{r}/{s}" for s in D])
                self.stage("topology" + r, 1)

    def replay(self, r):
        import history13

        for i in I:
            for s in D:
                deps = [f"graphs{r}/{s}"]
                extra = []
                if self.smoke:
                    deps.append(f"prepare{s}/labels")
                else:
                    extra = [*self.indices, *history13.history_files(self.cfg, r, REPO, s, i)]
                self.job(f"history{r}{s}{i}", jobs.historical, (r, s, i), deps, extra, s, self.smoke)
        self.stage("history" + r, min(3, self.slots[r][0]) if self.smoke else 3)

    def prepare(self):
        for s in D:
            self.job(
                f"prepare{s}",
                jobs.prepare,
                (s,),
                extra=[] if self.smoke else [*self.indices, self.label],
                s=s,
            )
        self.stage("prepare-source", 1)

    def fit(self, r, phase):
        nested = phase == "inner"
        for s in D:
            deps = [f"graphs{r}/{s}", f"prepare{s}/labels"]
            if not nested:
                require(f"lock{r}{s}/search_lock.json" in self.files, "search lock")
            self.job(f"split{phase}{r}{s}", jobs.split, (r, s, phase), deps, s=s)
        self.stage("split" + phase + r, 1)
        for e in range(8):
            for s in D:
                self.job(
                    f"train{phase}{r}{s}{e}",
                    jobs.train,
                    (r, s, phase, e),
                    [f"split{phase}{r}{s}/graphs{e}", f"split{phase}{r}{s}/{e}"],
                    s=s,
                    gpu=True,
                )
        self.stage("train" + phase + r, self.slots[r][0])
        if nested:
            for i in I:
                for s in D:
                    self.job(
                        f"traininner{r}{s}8{i}",
                        jobs.train,
                        (r, s, phase, 8, i),
                        [f"splitinner{r}{s}/graphs8", f"splitinner{r}{s}/8"],
                        s=s,
                        gpu=True,
                    )
            self.stage("validation teachers" + r, self.slots[r][0])
        for i in I:
            for s in D:
                deps = [
                    f"splitinner{r}{s}/graphs8" if nested else f"graphs{r}/{s}",
                    *(f"train{phase}{r}{s}{e}/{i}" for e in range(8)),
                ]
                deps += (
                    [f"splitinner{r}{s}/8", f"traininner{r}{s}8{i}/{i}"]
                    if nested
                    else [
                        f"prepare{s}/labels",
                        f"history{r}{s}{i}/first4",
                    ]
                )
                self.job(
                    f"control{phase}{r}{s}{i}", jobs.control, (r, s, phase, i), deps, s=s, gpu=True
                )
        self.stage("control" + phase + r, self.slots[r][1])
        if nested:
            for i in I:
                for s in D:
                    self.job(
                        f"validate{r}{s}{i}",
                        jobs.validation,
                        (r, s, i),
                        [
                            f"splitinner{r}{s}/graphslow",
                            f"splitinner{r}{s}/graphshigh",
                            f"controlinner{r}{s}{i}/inference",
                            f"traininner{r}{s}8{i}/{i}",
                        ],
                        s=s,
                    )
            self.stage("validate" + r, self.slots[r][1])
            for s in D:
                commitments = {
                    k: v
                    for k, v in self.files.items()
                    if k.startswith(
                        tuple(
                            p + r + str(s)
                            for p in ("splitinner", "traininner", "controlinner", "validate")
                        )
                    )
                }
                self.job(
                    f"lock{r}{s}",
                    jobs.select,
                    (r, s, commitments),
                    [
                        f"splitinner{r}{s}/low",
                        f"splitinner{r}{s}/high",
                        *(f"validate{r}{s}{i}/pred" for i in I),
                    ],
                    s=s,
                )
            self.stage("select" + r, 1)

    def predict(self, r):
        for kind, fn in (("blind", jobs.blind), ("wrong", jobs.wrong), ("unit", jobs.unit)):
            for s, t, i in UNITS:
                k = f"{r}{s}{t}{i}"
                deps = [f"graphs{r}/{t}"]
                if kind != "unit":
                    deps += [
                        (
                            f"controlfinal{r}{s}{i}/inference"
                            if kind == "blind"
                            else f"controlfinal{r}{s}{i}/wrong"
                        ),
                        f"history{r}{s}{i}/models" if kind == "blind" else f"history{r}{s}{i}/first4",
                    ]
                if kind == "blind":
                    deps += [f"splitfinal{r}{s}/rules", f"lock{r}{s}/choice"]
                elif kind == "wrong":
                    deps.extend(f"blind{r}{s}{d}{i}/g" for d in D if d not in (s, t))
                else:
                    deps += [
                        f"lock{r}{s}/choice",
                        f"controlfinal{r}{s}{i}/diagnostics",
                        f"blind{k}/main",
                        f"wrong{k}/wrong",
                        f"validate{r}{s}{i}/diagnostics",
                    ]
                self.job(kind + k, fn, (r, s, t, i), deps, s=s)
            self.stage(kind + r, self.slots[r][2])


def preflight(dataset, work):
    env = environment()
    b = Broker(dataset, work)
    pins(b.cfg)
    b.start()
    try:
        b.views(True)
        for r in TRACKS:
            b.replay(r)
    finally:
        b.close()
    return dict(
        dataset=dataset,
        snapshot=sha(encode(b.snap)),
        env=env,
        phases=b.phases,
        records=b.records,
        files=b.files,
    )


# The exec'ed process never receives a batch or a receipt. It accepts only a
# socket descriptor and forks BEFORE the child reads its one request.
class Launcher:
    def __init__(self, b):
        import socket, sys, subprocess

        self.socket, peer = socket.socketpair(type=socket.SOCK_SEQPACKET)
        with peer:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    __file__,
                    str(peer.fileno()),
                    b.cfg["dataset"],
                    str(b.work),
                    str(int(b.smoke)),
                    str(int(b.cuda)),
                ],
                pass_fds=(peer.fileno(),),
                stdin=subprocess.DEVNULL,
            )
        require(self.socket.recv(1) == b"+", "launcher init")

    def request(self, body):
        import socket, json

        client, peer = socket.socketpair()
        with client:
            with peer:
                socket.send_fds(self.socket, [b"+"], [peer.fileno()])
            # Acquire the worker's pidfd while it is blocked waiting for this
            # request. Slot release must wait for process exit, including CUDA
            # context destruction, even when it has already sent its JSON.
            import select, ctypes

            with client.makefile("rb") as stream:
                # bfn4jet lacks os.pidfd_open. Linux x86_64 and aarch64 both use 434.
                pidfd = ctypes.CDLL(None, use_errno=True).syscall(434, int(stream.readline()), 0)
                if pidfd < 0:
                    raise OSError(ctypes.get_errno(), "pidfd_open")

                try:
                    client.sendall(encode(body))
                    client.shutdown(socket.SHUT_WR)
                    data = stream.read()
                    poller = select.poll()
                    poller.register(pidfd, select.POLLIN)
                    require(poller.poll(60000), "worker teardown timeout")
                finally:
                    os.close(pidfd)
            require(data, "role exited before publishing a commitment")
            return json.loads(data)

    def close(self):
        self.socket.close()
        require(self.process.wait(timeout=60) == 0, "launcher exit")


def serve():
    import json, sys, socket, signal
    from runtime13 import clean_fds
    import history13, host13, policy13, answers13, search13, torch._dynamo

    fd, dataset, work, smoke, cuda = sys.argv[1:]
    template = Broker(dataset, Path(work), bool(int(smoke)), bool(int(cuda)))
    require(not torch.cuda.is_initialized() and len(os.listdir("/proc/self/task")) == 1)
    control = socket.socket(fileno=int(fd))
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    control.sendall(b"+")
    while True:
        data, fds, _, _ = socket.recv_fds(control, 1, 1)
        if not data:
            return
        require(data == b"+" and len(fds) == 1)
        stream = socket.socket(fileno=fds[0])
        if os.fork():
            stream.close()
            continue
        try:
            signal.signal(signal.SIGCHLD, signal.SIG_DFL)
            control.close()
            clean_fds([stream.fileno()])
            stream.sendall(f"{os.getpid()}\n".encode())
            with stream.makefile("rb") as f:
                body = json.load(f)
            if body.get("inventory"):
                require(template.cuda)
                result = inventory()
            else:
                kind = body["kind"]
                require(
                    kind
                    in (
                        "graphs",
                        "topology",
                        "prepare",
                        "split",
                        "historical",
                        "train",
                        "control",
                        "validation",
                        "select",
                        "blind",
                        "wrong",
                        "unit",
                    )
                )
                require(
                    body["name"].isalnum()
                    and body["card"] in [x[2] for x in P["devices"]] + [f"cpu{s}" for s in D]
                )
                os.environ["CUDA_VISIBLE_DEVICES"] = body["card"] if body["cuda"] else ""
                require(not body["cuda"] or template.cuda)
                require(not template.files and not template.records and not template.pending)
                template.files = body["deps"]
                j = Role(template, body["name"], body["deps"], body["cuda"])
                j.out.mkdir(mode=0o700)
                result = j.run(
                    getattr(jobs, kind),
                    body["args"],
                    list(map(Path, body["extra"])),
                    list(map(Path, body["deny"])),
                )
                result["times"]["isolated"] = True
            stream.sendall(encode(result))
            stream.close()
            os._exit(0)
        except BaseException:
            import traceback

            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)


if __name__ == "__main__":
    serve()
