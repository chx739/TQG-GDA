"""Each entry runs in a fresh process. No role consumes a global preparation receipt."""
import threading
import mmap
import tempfile
import time

import numpy as np

from approval import authorize, custody, request
from config import COUNTS, Plan, SEEDS, require
from dependencies import verify_loaded
from ledger import Job, check_anchor, check_receipts, check_score, match_truth
from data import Raw, indices, label_path, parse, paths, pinned, split
from eval_metrics import REPORTS, rescore
from hardware import activate
from landlock import denied, probe_truncate, restrict
from storage import digest, encode, read_json, record, save, sha


def unlabeled_check(plan):
    files = {u: paths(plan, u) for u in plan.units}
    version = restrict([p for inputs in files.values() for p in inputs.values()])
    for unit, inputs in files.items():
        denied(label_path(plan, unit))
        ds = unit.split('_')[0]
        groups = indices(inputs, ds)
        records = parse(inputs, ds)
        require(all(records[i].gid == i for group in groups for i in group), 'split identity')
        print(f'{unit} graphs={len(records)} partitions={list(map(len, groups))} '
              f'Landlock={version} graph_labels=EACCES PASS', flush=True)


def role_request(job, refs, card, scratch):
    return request(job.plan, job.role, job.unit, job.source, job.target,
                   [refs, card, str(scratch)])


def prepare_graphs(job, ticket=None):
    require(job.role == 'prepare-graphs', 'wrong role')
    _, identity, _ = authorize(job.plan, role_request(job, None, None, None), ticket)
    files = paths(job.plan, job.unit)
    restrict(files.values(), [job.destination, job.receipt.parent])
    checks = denied(label_path(job.plan, job.unit))
    ds = job.unit.split('_')[0]
    groups = indices(files, ds)
    raw = parse(files, ds)
    hashes = [record(job.graph(i), split(raw, group)) for i, group in enumerate(groups)]
    return dict(identity=identity, denials=checks, graphs=hashes)


def private_classes(stream, group, count):
    """Only materialize requested rows. Locate delimiters without decoding other values."""
    selected = set(group)
    values = {}
    with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as text:
        start = 0
        for i in range(count):
            require(start < len(text), 'short class file')
            end = text.find(b'\n', start)
            if end < 0:
                end = len(text)
            if i in selected:
                values[i] = int(text[start:end])
            start = end + 1
        require(start >= len(text), 'long class file')
    classes = sorted(set(values.values()))
    require(len(classes) == 2 and len(values) == len(group), 'invalid binary classes')
    return np.asarray([int(values[i] == classes[1]) for i in group], dtype=np.int64), classes


def prepare_source(job, graph_hash, ticket=None):
    require(job.role == 'prepare-source', 'wrong role')
    _, identity, _ = authorize(job.plan, role_request(job, graph_hash, None, None), ticket)
    s, ds = job.source, job.unit.split('_')[0]
    label = label_path(job.plan, job.unit)
    index = paths(job.plan, job.unit)[s]
    restrict([label, index, job.graph(s)], [job.destination, job.receipt.parent])
    checks = denied(*(job.graph(i) for i in range(4) if i != s))
    ids = np.load(pinned(index), allow_pickle=False).tolist()
    require([g['gid'] for g in read_json(job.graph(s), graph_hash)] == ids, 'wrong source IDs')
    with label.open('rb') as stream:
        y, classes = private_classes(stream, ids, COUNTS[ds])
    value = record(job.shard(s), y.tolist())
    return dict(identity=identity, denials=checks, graph=graph_hash, ids=sha(encode(ids)),
                shard=value, classes=sha(encode(classes)))


def training_access(job, scratch, card=None):
    s, t = job.source, job.target
    read = [job.graph(s), job.shard(s)]
    if t >= 0:
        read += [job.graph(t), *(job.model / f'{seed}.npz' for seed in SEEDS)]
    restrict(read, [job.destination, job.receipt.parent], scratch, card)
    return denied(*forbidden_paths(job))


def forbidden_paths(job):
    s, t = job.source, job.target
    forbidden = [label_path(job.plan, job.unit)]
    for i in range(4):
        if i != s:
            forbidden.extend([job.shard(i), Job(job.plan, job.unit, 'prepare-source', i).receipt])
        if i not in (s, t):
            forbidden.append(job.graph(i))
    forbidden.extend(job.unit_dir / 'source' / f's{i}' for i in range(4) if i != s)
    forbidden.append(job.unit_dir / 'reports')
    for unit in job.plan.units:
        if unit != job.unit:
            forbidden.extend([job.plan.work / unit, job.plan.receipts / unit])
    return forbidden


def train(job, refs, card, scratch, ticket=None):
    require(job.role in ('source', 'adapt'), 'wrong role')
    snap, identity, _ = authorize(job.plan, role_request(job, refs, card, scratch), ticket)
    require(scratch.resolve() == scratch and scratch.parent.parent == job.plan.receipts
            and scratch.parent.name in ('scratch_all', 'scratch_run'), 'invalid private scratch')
    tempfile.tempdir = str(scratch)
    checks = training_access(job, scratch, card)
    activate(card)
    from features import structure
    from models import Frozen
    from diagnostics import validate_fit
    from v19 import adapt
    verify_loaded(snap['dependencies'])

    def load(i, expected):
        return [structure(Raw(**x)) for x in read_json(job.graph(i), expected)]

    source = load(job.source, refs['graph'])
    require(sha(encode([g.graph.gid for g in source])) == refs['ids'], 'source order')
    y = np.array(read_json(job.shard(job.source), refs['shard']), dtype=np.int64)
    require(y.shape == (len(source),) and np.isin(y, [0, 1]).all(), 'private source shard')
    outputs, fits = {}, {}
    if job.role == 'source':
        for seed in SEEDS:
            model, stats = Frozen.fit(source, y, seed, 'cuda')
            name = f'{seed}.npz'
            outputs[name] = model.save(job.model / name)
            for k, row in enumerate(stats):
                fit_id = job.fit_id(seed, f'fold{k}')
                row.update(role=job.role, fit_id=fit_id)
                validate_fit(row, 'source', fit_id)
            fits[str(seed)] = dict(folds=stats, calibrators=3, views=2)
    else:
        target = load(job.target, refs['target_graph'])
        for seed in SEEDS:
            name = f'{seed}.npz'
            frozen = Frozen.load(job.model / name, refs['models'][name])
            pred = adapt(frozen, source, target, y, seed, job.plan.profile, 'cuda')
            pred.update(unit=job.unit, source=job.source, target=job.target)
            for key, row in pred['methods'].items():
                fit_id = job.fit_id(seed, key)
                row['diagnostics'].update(role=job.role, fit_id=fit_id)
                validate_fit(row['diagnostics'], key, fit_id)
            name = f'{seed}.json'
            outputs[name] = record(job.blind / name, pred)
            fits[str(seed)] = {k: v['diagnostics'] for k, v in pred['methods'].items()}
    return dict(identity=identity, denials=checks, inputs=refs, outputs=outputs, fits=fits, gpu=card,
                libraries=verify_loaded(snap['dependencies']))


def perform(job, refs, card, scratch, ticket=None):
    start = time.monotonic()
    if job.role == 'prepare-graphs':
        result = prepare_graphs(job, ticket)
    elif job.role == 'prepare-source':
        result = prepare_source(job, refs, ticket)
    else:
        result = train(job, refs, card, scratch, ticket)
    return record(job.receipt, dict(unit=job.unit, job=job.key, seconds=time.monotonic() - start, **result))


SENTINELS = {0: b'READ-ONLY', 3: b'FORBIDDEN'}


def check_sentinels(scratch):
    graphs = scratch / 'synthetic/out/sentinel/NCI1_node/graphs'
    for i, expected in SENTINELS.items():
        require((graphs / f'd{i}.json').read_bytes() == expected, 'changed CUDA sentinel')


def gpu_check(card, scratch, deps=None):
    """Exercise the actual adaptation ACL using isolated synthetic sentinels."""
    root = scratch / 'synthetic'
    plan = Plan(root / 'repo', root / 'raw', root / 'out', 'sentinel', 'quick', ('NCI1_node', 'NCI1_edge'))
    job = Job(plan, plan.units[0], 'adapt', 0, 1)
    for unit in plan.units:
        for directory in [plan.work / unit, plan.receipts / unit]:
            directory.mkdir(parents=True)
    for directory in [job.destination, job.receipt.parent, job.unit_dir / 'reports', root / 'tmp']:
        directory.mkdir(parents=True)
    label = label_path(plan, job.unit)
    for i in range(4):
        (job.unit_dir / 'source' / f's{i}').mkdir(parents=True)
        for p in (job.graph(i), job.shard(i), Job(plan, job.unit, 'prepare-source', i).receipt):
            p.parent.mkdir(exist_ok=True, parents=True)
            if p == job.graph(i) and i in SENTINELS:
                save(p, SENTINELS[i])
            else:
                record(p, [i])
    label.parent.mkdir(parents=True)
    record(label, ['synthetic'])
    for seed in SEEDS:
        record(job.model / f'{seed}.npz', ['synthetic'])
    tmp = root / 'tmp'
    tempfile.tempdir = str(tmp)
    checks = training_access(job, tmp, card)
    trunc = probe_truncate(job.graph(0), job.graph(3))
    activate(card)
    import torch
    from models import Batch, GINE, logistic
    from features import SourceEncoder, structure
    from v19 import reference, sketch, joint, profiled

    graphs = [structure(Raw(i, [1, 2, i % 3], [[0, 1], [1, 0]], None, [i, i + 1, i + 2])) for i in range(12)]
    enc = SourceEncoder.fit(graphs)
    packed = Batch.pack(list(map(enc.transform, graphs)), 'cuda')
    net = GINE(enc.sizes, 64).cuda()
    optim = torch.optim.AdamW(net.parameters())
    direction = torch.linspace(-.125,.125,64,device='cuda')
    u = net(packed).reshape(-1,3,64) @ direction
    r = reference(net, packed).reshape(-1,3,64) @ direction
    k = joint(sketch(r), sketch(u), 'v19')
    loss, _ = profiled(k.mean(0), k[0].detach()*.5, k[-1].detach()*.7, None)
    loss.backward()
    require(torch.isfinite(loss) and net.attr.weight.grad.norm() > 0, 'CUDA backward failed')
    optim.step()
    logistic([[0], [1]], [0, 1], .1)
    blocked = forbidden_paths(job)
    denied(*blocked)
    results = []
    thread = threading.Thread(target=lambda: results.append(denied(*blocked)))
    thread.start()
    thread.join()
    require(results == [len(blocked)], 'unrestricted descendant thread')
    loaded = verify_loaded(deps) if deps else []
    print(f"CUDA {card['pci']} {card['uuid']} Landlock-first GINE+paired backward PASS "
          f"EACCES={checks}/{len(blocked)}/{len(blocked)} trunc_EACCES={trunc} libraries={len(loaded)}", flush=True)


def score_request(plan, frozen, verify):
    return request(plan, 'verify' if verify else 'score', plan.units[0], -1, -1, frozen)


def scoring(plan, frozen, verify, ticket=None):
    snap, identity, command = authorize(plan, score_request(plan, frozen, verify), ticket)
    manifest_path = plan.receipts / 'freeze/blind_manifest.json'
    folders = [plan.work / u for u in plan.units]
    reports = [p / 'reports' for p in folders]
    indices_by_unit = {u: paths(plan, u) for u in plan.units}
    allowed = [plan.receipts, *(p / 'blind' for p in folders)]
    if command != 'all':
        allowed.append(custody(plan, 'anchor.json'))
    for unit in plan.units:
        allowed.extend([label_path(plan, unit), *(indices_by_unit[unit][i] for i in range(4))])
    restrict(allowed + (reports if verify else []), [] if verify else reports)
    denied(*(p / 'private' / f's{i}' / 'y.json' for p in folders for i in range(4)))
    manifest = read_json(manifest_path, frozen)
    check_anchor(plan, manifest, frozen, command)
    prepared = check_receipts(plan, manifest, snap, identity)
    previous = check_score(plan, frozen, identity) if verify else None
    # No report is opened for writing until every unit's truth and metrics are validated.
    payloads = {}
    for unit, path in zip(plan.units, folders):
        ds = unit.split('_')[0]
        groups = indices(indices_by_unit[unit], ds)
        truth = []
        with label_path(plan, unit).open('rb') as stream:
            for i, ids in enumerate(groups):
                y, classes = private_classes(stream, ids, COUNTS[ds])
                match_truth(prepared[unit][i], ids, y, classes)
                truth.append(y)
        payloads[unit] = rescore(path, unit, plan.profile, groups, truth, manifest['blind'][unit], verify)
    verify_loaded(snap['dependencies'])
    units = {}
    for unit, path in zip(plan.units, folders):
        if not verify:
            for name, raw in payloads[unit].items():
                save(path / 'reports' / name, raw)
        hashes = {name: digest(path / 'reports' / name) for name in REPORTS}
        require(hashes == {k: sha(v) for k, v in payloads[unit].items()}, 'report mismatch')
        units[unit] = dict(reports=hashes, rescored=verify)
    return dict(blind_sha256=frozen, stage='verify' if verify else 'score',
                units=units, score_receipt=previous)
