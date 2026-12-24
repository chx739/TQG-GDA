"""Evidence boundaries. Only authenticated unit manifests travel between machines."""
from v251_design import CFG, DATASETS, REG, need, encode, digest, sha, read
from v251_roles import guard, dispatch, partition, ordered_labels, check_receipt


def _tasks(job, pilot):
    return job.fit_jobs[:1] + job.jobs[:3] if pilot else job.fit_jobs + job.jobs


def seal_local(job, pilot, pilot_pin=None):
    """The coordinator reads content hashes from producing jobs, never loads their values."""
    dispatch(preseal, [(job, pilot)])
    receipts = job.receipts
    target = job.base / ("pilot.json" if pilot else "unit.json")
    target.touch(exist_ok=False)
    allow = [receipts]
    if not pilot:
        allow.append(job.base / "pilot.json")
    audit = guard(job.tu, allow, [target], [job.label, job.shards / "0/y", job.graphs / "0"])
    job.preparation()
    files = {}
    for args in _tasks(job, pilot):
        record = job.record(*args)
        need(record["card"] and record["card"]["uuid"] and record["seconds"] > 0,
             "missing production card/timing")
        path = job.receipt(*args)
        files[path.name] = sha(path)
        if len(args) == 3:
            neg = job.neg_record(*args)
            need(neg["card"] and neg["card"]["uuid"] and neg["seconds"] > 0, "control resources")
            control = job.neg_receipt(*args)
            files[control.name] = sha(control)
    for name in ["graphs.json"] + [f"shard-{s}.json" for s in job.domains]:
        files[name] = sha(receipts / name)
    if not pilot:
        old = check_receipt(job.base / "pilot.json", pilot_pin)
        need(old["binding"] == job.binding and old["inputs"] == job.input_sha and
             all(files.get(k) == v for k, v in old["receipts"].items()), "changed pilot")
    target.write_bytes(encode(dict(binding=job.binding, inputs=job.input_sha, pilot_pin=pilot_pin,
                                   receipts=files, keys=job.reg["outputs_per_unit"] *
                                   (3 if pilot else len(job.jobs)), audit=audit)))
    print("PILOT" if pilot else "SOURCE READY", job.d, sha(target), flush=True)


def validate_seals(seals, originals, binding):
    need(set(originals) == set(seals) == set(DATASETS) and len(set(originals.values())) == 6,
         "all six original seals required")
    for name, seal in seals.items():
        b = seal["binding"]
        need(digest(encode(seal)) == originals[name] and b["dataset"] == name and
             b["host"] == binding["hosts"][name] and seal["audit"]["denied"] and
             seal["keys"] == REG[name]["expected_vector_keys"], "unit seal")
        for key in ("snapshot", "approval_sha256", "run_id", "hosts", "coordinator_signoff"):
            need(b[key] == binding[key], f"wrong seal {key}")
        expected = {"graphs.json"} | {f"shard-{s}.json" for s in CFG["domains"]}
        for s in CFG["domains"]:
            for se in CFG["seeds"]:
                expected.add(f"fit-{s}-{se}.json")
                expected.update(f"negative-{s}-{t}-{se}.json" for t in CFG["domains"] if t != s)
                expected.update(f"block-{s}-{t}-{se}.json" for t in CFG["domains"] if t != s)
        need(set(seal["receipts"]) == expected, f"missing lineage {name}")
        for h in [seal["inputs"], seal["pilot_pin"], *seal["receipts"].values()]:
            need(isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h),
                 "malformed pin")
    return dict(run_id=binding["run_id"], snapshot=binding["snapshot"],
                approval_sha256=binding["approval_sha256"], original_seals=originals,
                keys=CFG["counts"]["total_vector_keys"], primary_key=CFG["primary_key"])


def global_manifest(directory, originals, binding):
    seals = {name: check_receipt(directory / (name + ".json"), originals[name]) for name in DATASETS}
    return validate_seals(seals, originals, binding)


def compare_outputs(actual, expected):
    def files(base):
        result = {}
        for p in sorted(base.rglob("*")):
            need(not p.is_symlink(), "no output links")
            if p.is_file():
                result[p.relative_to(base).as_posix()] = sha(p)
        return result
    records = files(actual)
    need(records and records == files(expected), "independent rescore mismatch")
    return records


def _scoring_inputs(job, seal=None, pilot=False):
    if seal is not None:
        need(seal["binding"] == job.binding, "wrong producer")
        for name, pin in seal["receipts"].items():
            need(sha(job.receipts / name) == pin, f"receipt mismatch {name}")
    job.preparation()
    if seal is not None:
        need(job.input_sha == seal["inputs"], "changed inputs")
    ids = partition(job.reg)
    for s in job.domains:
        prep = read(job.receipts / f"shard-{s}.json")
        need(prep["order"] == digest(encode(ids[s])), "source order")
    blocks = []
    for args in _tasks(job, pilot):
        rec = job.record(*args)
        folder = job.folder(*args)
        need(sha(folder / "cost.jsonl") == rec["ledger"], "cost ledger mismatch")
        if len(args) == 3:
            file = folder / "block.gz"
            need(sha(file) == rec["sha256"], "changed predictions")
            need(sha(folder / "model.pt") == rec["model"], "changed deployment")
            neg = job.neg_record(*args)
            need(sha(folder / "negative.gz") == neg["sha256"], "changed controls")
            blocks.append((args, file, rec["sha256"], neg))
        else:
            need(sha(folder / "source.pt") == rec["sha256"], "changed producer checkpoint")
    # Production groups work by source checkpoint. Scoring is direction-major.
    return ids, sorted(blocks, key=lambda item: (item[0][0], item[0][2], item[0][1]))


def verify_blocks(job, ids, blocks):
    from v251_block import validate, load_block, validate_neg
    for (s, seed, t), file, pin, neg in blocks:
        block = load_block(file)
        validate(block, job.cfg, job.grid, job.identity(s, seed, t), ids[t])
        validate_neg(load_block(file.parent / "negative.gz"), job.cfg,
                     job.identity(s, seed, t), ids[t], neg["parents"])
        del block


def preseal(card, job, pilot):
    """Read only blind artifacts; refuse any missing or corrupt file before a seal exists."""
    audit = guard(job.tu, [job.receipts, job.blocks, job.fits, *job.indices], [],
                  [job.label, job.shards / "0/y", job.graphs / "0"])
    ids, blocks = _scoring_inputs(job, pilot=pilot)
    verify_blocks(job, ids, blocks)
    print("CHECKED BLIND FILES", job.d, len(blocks), audit, flush=True)


def score_child(job, global_record, out, use_labels=False):
    """Each invocation starts with zero imported scoring state. No previous scores mounted."""
    from v251_block import load_block
    from v251_metrics import report
    seal = check_receipt(job.base / "unit.json", global_record["original_seals"][job.d])
    ids, blocks = _scoring_inputs(job, seal)
    if not use_labels:
        verify_blocks(job, ids, blocks)
        return

    def cases():
        import numpy as np
        for (s, seed, t), file, pin, neg in blocks:
            need(sha(file) == pin, "changed after verification")
            block = load_block(file)
            other = file.parent / "negative.gz"
            need(sha(other) == neg["sha256"], "changed control after verification")
            block["wrong"] = load_block(other)["wrong"]
            shard = ordered_labels(job.tu, job.input, ids[t])
            need(digest(encode(shard)) == job.inputs["shards"][str(t)], "changed category source")
            yield s, t, seed, np.asarray(shard["y"], dtype=np.int64), block

    report(out, cases(), job.cfg, job.grid)


def scoring_phase(card, job, global_record, out, use_labels):
    allow = [job.base / "unit.json", job.receipts, job.blocks, job.fits, *job.indices]
    denied = [job.shards / "0/y", job.graphs / "0"]
    if use_labels:
        allow.append(job.label)
    else:
        denied.append(job.label)
    audit = guard(job.tu, allow, [out] if use_labels else [], denied)
    print("SCORER" if use_labels else "FROZEN CHECK", audit, flush=True)
    score_child(job, global_record, out, use_labels)


def rescore(job, release, out, verify):
    out.mkdir(mode=0o700, exist_ok=False)
    dispatch(scoring_phase, [(job, release, out, False)])
    dispatch(scoring_phase, [(job, release, out, True)])
    if verify:
        return compare_outputs(out, job.base / "score")
