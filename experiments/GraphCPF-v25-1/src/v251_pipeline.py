"""V25.1 phased Linux entry. No automatic transition from blind production to scoring."""
import argparse
import os
from pathlib import Path
import socket

from v251_design import (CFG, DATASETS, REG, digest, encode, need, parent, put,
                        read, sha, snapshot)
from v251_roles import Production, dispatch, query_card, guard
from v251_evidence import global_manifest, rescore, seal_local


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["snapshot", "preflight", "pilot", "blind",
                                     "freeze", "score", "verify", "automatic"])
    p.add_argument("--dataset", default=os.getenv("GRAPHCPF_DATASET"), choices=DATASETS)
    p.add_argument("--root", type=Path, default=Path(os.getenv("V251_ROOT", "/root/autodl-tmp/v251")))
    p.add_argument("--gpu-index", default="0", help="one or more comma-separated local indices")
    p.add_argument("--workers", type=int, default=1, help="per GPU")
    p.add_argument("--snapshot")
    p.add_argument("--blind-sha256")
    p.add_argument("--digest-dir", type=Path)
    p.add_argument("--pilot-sha256")
    p.add_argument("--retry-from", type=Path, help="failed attempt root on this same producer")
    p.add_argument("--seals", type=Path, default=os.getenv("V251_SEALS"))
    return p


def check_auth(auth, spec, args):
    doc, pin = auth.protected("V251_APPROVAL")
    d = args.dataset
    auth.approved(doc, spec, d or DATASETS[0], args.action, os.environ["V251_SESSION"])
    need(args.snapshot in (None, spec["snapshot"]), "stale command")
    hosts = doc["hosts"]
    need(set(hosts) == set(DATASETS) and all(isinstance(h, str) and h for h in hosts.values()),
         "host assignment")
    host = socket.gethostname()
    need(set(hosts.values()) == {host} and doc["freeze_host"] == host, "single host only")
    need(doc["hardware"] == CFG["hardware"], "hardware scope")
    if d:
        need(host == hosts[d], "wrong local producer")
    else:
        need(args.action == "freeze" and host == doc["freeze_host"], "wrong freeze host")
    return doc, dict(run_id=doc["run_id"], snapshot=spec["snapshot"], approval_sha256=pin,
                     coordinator_signoff=doc["coordinator_signoff"], hosts=hosts, host=host, dataset=d)


def output_cards(args, approval):
    indexes = [int(i) for i in args.gpu_index.split(",")]
    need(len(set(indexes)) == len(indexes) and min(indexes) >= 0, "GPU index")
    cards = [query_card(i) for i in indexes]
    hw = approval["hardware"]
    for card in cards:
        need(card["name"] in hw["models"] and card["total_mib"] >= hw["min_mib"]
             and 0 < args.workers <= hw["max_workers_per_gpu"], "hardware scope")
    need(len(set(c["uuid"] for c in cards)) == len(cards), "duplicate GPU")
    return cards


def originals(auth, args, binding):
    doc, _ = auth.protected("V251_ORIGINALS")
    need(doc["approval_sha256"] == binding["approval_sha256"] and
         doc["run_id"] == binding["run_id"], "originals binding")
    need(args.seals is not None, "--seals directory required")
    return global_manifest(auth.external(args.seals), doc["units"], binding)


def freeze_only(auth, tu, args, binding, root):
    """A single-host coordinator sees only external pins and the six seals."""
    need(args.seals is not None, "six authenticated unit seals required")
    files = [auth.external(args.seals) / (d + ".json") for d in DATASETS]
    index = auth.external(Path(os.environ["V251_ORIGINALS"]))
    target = root / "global.json"
    target.touch(exist_ok=False, mode=0o600)
    denied = sorted({tu.label_path(REG[d]["inputs"]) for d in DATASETS})
    denied += [root / d / "shards" / str(s) / "y" for d in DATASETS for s in CFG["domains"]]
    audit = guard(tu, [index, *files], [target], denied)
    print("FREEZE COORDINATOR", audit, flush=True)
    record = originals(auth, args, binding)
    target.write_bytes(encode(record))
    print("BLIND FREEZE", sha(target), flush=True)


def frozen(auth, args, binding):
    record = originals(auth, args, binding)
    pin = digest(encode(record))
    release, _ = auth.protected("V251_RELEASE")
    for k in ("run_id", "approval_sha256", "snapshot", "coordinator_signoff"):
        need(release[k] == binding[k], f"score release {k}")
    need(release["global_freeze"] == pin and release["score_authorized"] is True
         and (args.blind_sha256 == pin or
              (args.action == "automatic" and args.blind_sha256 is None)),
         "wrong global freeze or no release")
    frozen_file = auth.external(args.root / binding["run_id"] / "global.json")
    need(sha(frozen_file) == pin, "missing original global freeze")
    return record, pin


def _seal(card, job, pilot, pin):
    seal_local(job, pilot, pin)


def resume_tasks(job, args, auth):
    """Only controller-pinned complete jobs survive an interrupted, unsealed attempt."""
    if not args.retry_from:
        need(not (job.base / "retry.json").exists(), "repeat the approved retry arguments")
        return set()
    prior_base = auth.external(args.retry_from / job.binding["run_id"] / job.d)
    need(prior_base != job.base and not (prior_base / "unit.json").exists(), "invalid retry root")
    record, pin = auth.protected("V251_RETRY")
    need(record["binding"] == job.binding and record["previous"] == str(prior_base)
         and record["destination"] == str(job.base) and record["reason"].strip(), "retry authorization")
    if args.action == "pilot":
        put(job.base / "retry.json", dict(pin=pin, previous=str(prior_base)))
    else:
        need(read(job.base / "retry.json")["pin"] == pin, "retry pin")
    prior = Production(prior_base, job.reg, job.binding, job.tu, job.cfg, job.grid)
    pins = record["receipts"]
    catalog = {job.receipt(*task).name: task for task in job.fit_jobs + job.jobs}
    need(set(pins) <= catalog.keys(), "unexpected retry receipt")
    restored = {catalog[name] for name in pins}
    need(all(task[:2] in restored for task in restored), "orphaned direction")
    return restored, prior, pins


def launch(job, args, doc, auth):
    cards = output_cards(args, doc)
    if args.action == "pilot":
        job.initialize()
    else:
        job.preparation()
        pilot = job.base / "pilot.json"
        need(sha(pilot) == args.pilot_sha256, "external pilot pin required")
        old = read(pilot)
        need(old["binding"] == job.binding and old["inputs"] == job.input_sha and
             all(sha(job.receipts / name) == pin for name, pin in old["receipts"].items()),
             "pilot identity")
        need(not (job.base / "unit.json").exists(), "already sealed")
    pilot = args.action == "pilot"
    recovery = resume_tasks(job, args, auth)
    for group in (job.fit_jobs, job.jobs):
        n = 1 if group is job.fit_jobs else 3
        tasks = group[:n] if pilot else group[n:]
        if recovery:
            restored, prior, pins = recovery
            dispatch(job.restore, [(prior, a, pins[job.receipt(*a).name]) for a in tasks if a in restored])
            tasks = [a for a in tasks if a not in restored]
        dispatch(job.compute, tasks, cards, 1 if pilot else args.workers)
    dispatch(job.negative, job.jobs[:3] if pilot else job.jobs[3:], cards, 1 if pilot else args.workers)
    dispatch(_seal, [(job, pilot, None if pilot else args.pilot_sha256)])


def main():
    os.umask(0o077)
    args = parser().parse_args()
    spec = snapshot()
    if args.action == "snapshot":
        print(encode(spec).decode())
        return
    auth, tu = parent()
    d = args.dataset
    need((args.action == "freeze") == (d is None), "choose a unit except for global freeze")
    base = auth.external(args.root)
    if args.action == "preflight":
        job = Production(base, REG[d], {}, tu)
        dispatch(job.prepare_graphs, [(True,)])
        return
    doc, binding = check_auth(auth, spec, args)
    root = auth.external(base / binding["run_id"])
    if args.action == "freeze":
        freeze_only(auth, tu, args, binding, root)
        return
    job = Production(auth.external(root / d), REG[d], binding, tu)
    if args.action in ("pilot", "blind"):
        launch(job, args, doc, auth)
        return
    record, freeze = frozen(auth, args, binding)
    need(sha(job.base / "unit.json") == record["original_seals"][d], "local unit binding")
    tail = f"{freeze} units={REG[d]['units']} predictions={REG[d]['expected_vector_keys']}"
    if args.action == "score":
        rescore(job, record, job.base / "score", False)
        print("SCORED", tail)
    elif args.action == "verify":
        out = job.base / "verify"
        if args.digest_dir is not None:
            folder = auth.external(args.digest_dir)
            need(read(folder / "verified.json")["freeze"] == freeze, "wrong archive")
            out = folder / ("recheck-" + str(os.getpid()))
        files = rescore(job, record, out, True)
        put(out.parent / (out.name + ".json"), dict(binding=binding, freeze=freeze, files=files))
        print("INDEPENDENT VERIFY", tail, "rescored=True")
    else:
        # The common formal entry is a post-verify archive handoff only.
        from v251_archive import archive
        need(args.digest_dir is not None and args.snapshot == spec["snapshot"], "archive inputs")
        confirmed, _ = auth.protected("V251_VERIFIED")
        need(confirmed["freeze"] == freeze and set(confirmed["units"]) == set(DATASETS)
             and len(set(confirmed["units"].values())) == len(DATASETS)
             and all(auth.SHA.fullmatch(v) for v in confirmed["units"].values())
             and sha(job.base / "verify.json") == confirmed["units"][d],
             "six original verification receipts required")
        job.preparation()
        archive(job, spec, record, auth.external(args.digest_dir))


if __name__ == "__main__":
    main()
