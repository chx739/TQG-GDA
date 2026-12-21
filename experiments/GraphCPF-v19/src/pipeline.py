"""A data-blind scheduler. Fresh, separately sandboxed siblings perform each sensitive step."""
from multiprocessing import forkserver, get_context
import json
from pathlib import Path
import os
import shutil
import tempfile
import time

from approval import approve, custody, binding, code_files, snapshot
from config import ROOT, require
from data import label_path
from dependencies import cache_policy
from eval_metrics import check_blind
from hardware import select_gpu
from landlock import denied, restrict, single_thread
from ledger import ROLES, anchor, check_anchor, check_classes, check_receipts, inputs, jobs
from roles import check_sentinels, gpu_check, perform, role_request, score_request, scoring, unlabeled_check
from storage import digest, encode, read_json, record

CTX = get_context('forkserver')


def start(fn, args):
    process = CTX.Process(target=fn, args=args)
    process.start()
    return process


def wait(processes):
    for process in processes:
        process.join()
    codes = [p.exitcode for p in processes]
    require(not any(codes), f'child failure {codes}, downstream frozen')


def dispatch_ticket(req, identity):
    receiver, sender = CTX.Pipe(duplex=False)
    with sender:
        sender.send_bytes(encode(dict(scheduler=os.getpid(), request=req, identity=identity)))
    return receiver


def score_job(pipe, *args):
    with pipe:
        pipe.send_bytes(encode(scoring(*args)))


def collect_stage(plan, frozen, stage, identity, log):
    verify = stage == 'verify'
    ticket = dispatch_ticket(score_request(plan, frozen, verify), identity)
    recv, send = CTX.Pipe(duplex=False)
    proc = start(score_job, (send, plan, frozen, verify, ticket))
    send.close()
    ticket.close()
    wait([proc])
    with recv:
        receipt = json.loads(recv.recv_bytes(4096))
    require(receipt['stage'] == stage and receipt['blind_sha256'] == frozen
            and set(receipt['units']) == set(plan.units)
            and all(v['rescored'] is verify for v in receipt['units'].values()), 'bad scoring receipt')
    receipt.update(identity=identity, pid=proc.pid, exit_code=proc.exitcode)
    value = record(plan.receipts / 'audit' / f'{stage}.json', receipt)
    for unit in plan.units:
        label = 'INDEPENDENT VERIFY rescored=True' if verify else 'SCORED'
        log(f'{label} unit={unit} receipt={value}')


def run_job(pipe, *args):
    with pipe:
        pipe.send_bytes(perform(*args).encode('ascii'))


def dispatch(batch, scratch, log, identity):
    active = []
    for job, refs, card in batch:
        receiver, sender = CTX.Pipe(duplex=False)
        tmp = Path(tempfile.mkdtemp(dir=scratch))
        req = role_request(job, refs, card, tmp if card else None)
        ticket = dispatch_ticket(req, identity)
        p = start(run_job, (sender, job, refs, card, tmp, ticket))
        ticket.close()
        sender.close()
        active.append((job, p, receiver, tmp))
    wait([p for _, p, _, _ in active])
    for job, p, receiver, tmp in active:
        expected = receiver.recv_bytes(64).decode('ascii')
        receiver.close()
        receipt = read_json(job.receipt, expected)
        require(receipt['job'] == job.key and receipt['unit'] == job.unit and receipt['denials'] > 0,
                'invalid production receipt')
        log(f"{job.unit} {job.key} exit={p.exitcode} seconds={receipt['seconds']:.3f} "
            f"Landlock_EACCES={receipt['denials']} sha256={expected}")
        shutil.rmtree(tmp)
        yield job, receipt, expected


def produce(plan, cards, identity, scratch, log, snap):
    results, hashes = {}, {}
    blind = {u: {} for u in plan.units}

    for role in ROLES:
        devices = cards if role in ('source', 'adapt') else [None]
        queue = list(jobs(plan, role))
        for i in range(0, len(queue), len(devices)):
            require(code_files() == snap['files'], 'code changed during production')
            require(binding(snap, approve(plan, snap, ['formal'])) == identity, 'approval changed')
            batch = [(job, inputs(job, results), gpu) for job, gpu in zip(queue[i:], devices)]
            for job, receipt, expected in dispatch(batch, scratch, log, identity):
                results[job] = receipt
                hashes[str(job.receipt.relative_to(plan.receipts))] = expected
                if role == 'adapt':
                    for file, value in receipt['outputs'].items():
                        blind[job.unit][f'{job.blind.name}/{file}'] = value
        if role == 'prepare-source':
            check_classes(results)
        if role == 'source':
            log('SOURCE READY')
    for unit, hashes_by_file in blind.items():
        check_blind(plan.work / unit / 'blind', hashes_by_file)
    require(snapshot(plan) == snap, 'changed execution snapshot')
    manifest = dict(identity=identity, receipts=hashes, blind=blind,
                    snapshot=digest(plan.receipts / 'snapshot.json'))
    check_receipts(plan, manifest, snap, identity)
    frozen = record(plan.receipts / 'freeze' / 'blind_manifest.json', manifest)
    value = record(plan.receipts / 'freeze/anchor.json', anchor(manifest, frozen))
    log('CUSTODY ANCHOR ' + value)
    log('BLIND FREEZE ' + frozen)
    return frozen


def initialize(plan, snap, formal):
    plan.out.mkdir(parents=True, exist_ok=True)
    require(not plan.work.exists() and not plan.receipts.exists(), 'RUN_ID already used')
    plan.receipts.mkdir(mode=0o700)
    plan.work.mkdir(mode=0o700)
    record(plan.receipts / 'snapshot.json', snap)
    if formal:
        (plan.receipts / 'freeze').mkdir(mode=0o700)
        (plan.receipts / 'audit').mkdir(mode=0o700)
        for role in ROLES:
            for job in jobs(plan, role):
                job.destination.mkdir(mode=0o700, parents=True)
                job.receipt.parent.mkdir(mode=0o700, parents=True)
        for unit in plan.units:
            (plan.work / unit / 'reports').mkdir(mode=0o700)


def execute(plan, snap, action):
    caps = single_thread()
    require(plan.run_id, 'set RUN_ID')
    preflight = action == 'preflight'
    making = action in ('all', 'run')
    actions = ('formal', 'score', 'verify') if action == 'all' else ('formal' if making else action,)
    identity = None if preflight else binding(snap, approve(plan, snap, actions))
    cards = select_gpu() if making or preflight else []
    if preflight or making:
        initialize(plan, snap, making)
    else:
        require(plan.work.resolve() == plan.work and plan.receipts.resolve() == plan.receipts,
                'redirected run')
        require(plan.work.is_dir() and plan.receipts.is_dir(), 'missing run')
    scratch = plan.receipts / ('scratch_' + action)
    scratch.mkdir(mode=0o700)
    # Keep the AF_UNIX forkserver socket short even with a long OUT/RUN_ID.
    os.chdir(scratch)
    tempfile.tempdir = '/proc/self/cwd'
    cache_policy()  # the fresh server and all its children inherit this launch policy
    forkserver.set_forkserver_preload([])
    forkserver.ensure_running()
    read = [plan.receipts, ROOT]
    write = []
    if not preflight:
        read.extend([custody(plan, 'approval.json'), custody(plan, 'grant.json'), *(plan.work / u / 'blind' for u in plan.units)])
        if making:
            write.append(plan.receipts / 'freeze')
        else:
            read.append(custody(plan, 'anchor.json'))
        if action != 'run':
            write.append(plan.receipts / 'audit')
    log_path = plan.work / ('run.log' if making or preflight else action + '.log')
    with log_path.open('x', buffering=1) as stream:
        def log(line):
            print(line, flush=True)
            print(line, file=stream)

        version = restrict(read, write, scratch, log_fd=stream.fileno())
        checks = denied(*(label_path(plan, u) for u in plan.units))
        log(f'scheduler Threads=1 CapEff={caps} seccomp=truncate Landlock={version} EACCES={checks} action={action} cards={cards}')
        start_time = time.monotonic()
        wait([start(unlabeled_check, (plan,))])
        log(f"code_sha256={snap['code_sha256']}")
        log(f"snapshot_sha256={snap['snapshot_sha256']}")
        log(f"data_index_sha256={snap['data_index_sha256']}")
        if preflight:
            temps = [Path(tempfile.mkdtemp(dir=scratch)) for _ in cards]
            wait([start(gpu_check, (card, tmp, snap['dependencies'])) for card, tmp in zip(cards, temps)])
            for tmp in temps:
                check_sentinels(tmp)
                shutil.rmtree(tmp)
            log(f'CUDA sentinel byte equality PASS cards={len(temps)}')
        else:
            manifest_path = plan.receipts / 'freeze' / 'blind_manifest.json'
            frozen = os.getenv('BLIND_SHA256')
            if making:
                frozen = produce(plan, cards, identity, scratch, log, snap)
            for stage in ('score', 'verify'):
                if stage in actions:
                    require(snapshot(plan) == snap, 'changed execution snapshot')
                    require(binding(snap, approve(plan, snap, [stage])) == identity, 'approval changed')
                    require(frozen and len(frozen) == 64, 'BLIND_SHA256 required')
                    manifest = read_json(manifest_path, frozen)
                    require(manifest['identity'] == identity, 'different plan or approval')
                    check_receipts(plan, manifest, snap, identity)
                    check_anchor(plan, manifest, frozen, action)
                    collect_stage(plan, frozen, stage, identity, log)
                    log(f'{stage} exit=0 {frozen}')
        require(code_files() == snap['files'], 'changed snapshot files')
        log(f'{action} PASS exit=0 seconds={time.monotonic() - start_time:.3f}')
