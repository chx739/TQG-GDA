"""Reviewed Linux entry. Launcher schedules fresh restricted children, never loads tensors."""
import argparse
from contextlib import closing
import itertools
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

from v221_approval import (DEPS, DISK, REPO, ROOT, approved, digest, encode, external,
                           need, protected, put, read, released, sha, snapshot)
from v221_role import indices, label_path, restrict, split_graphs, split_labels
import v221_run as run
import v221_producer as producer
import v221_cost as cost

sys.path.append(str(DEPS))
PLAN = read(ROOT / 'configs/plan.json')
REG = {d: read(ROOT / 'datasets' / d / 'plan.json') for d in PLAN['datasets']}
LABELS = {d: label_path(r['inputs']) for d, r in REG.items()}
INDEX = {d: sorted(REPO / k for k in r['pins'] if k.endswith('.npy')) for d, r in REG.items()}


def gpu(index, idle=True):
    def query(what):
        return subprocess.check_output(['nvidia-smi', '-i', str(index), '--query-' + what,
              '--format=csv,noheader,nounits'], text=True).strip()
    name, pci, uuid, total, used = map(str.strip, query(
        'gpu=name,pci.bus_id,uuid,memory.total,memory.used').split(','))
    # Driver-reserved memory is excluded from nvidia-smi's usable MiB.
    need(name == 'NVIDIA GeForce RTX 4080 SUPER' and int(total) >= 16376
         and (not idle or (int(used) < 512 and not query('compute-apps=pid'))), 'GPU unavailable')
    return dict(index=index, name=name, pci=pci, uuid=uuid, total_mib=int(total),
                used_mib=int(used), driver=query('gpu=driver_version'))


def child(fn, *args):
    sys.stdout.flush()
    pid = os.fork()
    if pid == 0:
        try:
            os.closerange(3, os.sysconf('SC_OPEN_MAX'))
            null = os.open('/dev/null', os.O_RDONLY)
            os.dup2(null, 0)
            os.close(null)
            fn(*args)
            sys.stdout.flush()
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    return pid


def schedule(fn, jobs, width=1):
    active = {}
    pending = iter(jobs)
    failed = False
    while True:
        while not failed and len(active) < width:
            args = next(pending, None)
            if args is None:
                break
            active[child(fn, *args)] = args
        if not active:
            break
        pid, status = os.wait()
        args = active.pop(pid)
        rc = os.waitstatus_to_exitcode(status)
        print(fn.__name__, args if fn.__name__ == 'compute' else '', 'pid', pid, 'exit', rc, flush=True)
        failed |= rc != 0
    need(not failed, 'failed role, preserve run and stop')


def raw_files(reg):
    spec = reg['inputs']
    return [Path(spec['raw_root']) / f for f in spec['raw_sha256']]


def preflight(dataset):
    reg = REG[dataset]
    audit = restrict(INDEX[dataset] + raw_files(reg), [], [LABELS[dataset]])
    split_graphs(reg['inputs'], indices(reg))
    print('preflight', dataset, audit)


def copy_checked(src, dest, pin):
    need(src.resolve(strict=True) == src and sha(src) == pin, f'changed {src}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with src.open('rb') as f, dest.open('xb') as out:
        shutil.copyfileobj(f, out)
    need(sha(dest) == pin, f'copy {src}')


class _Unit:
    def __init__(self, base, dataset, binding, card, workers):
        self.d, self.binding, self.card, self.workers = dataset, binding, card, workers
        self.reg = REG[dataset]
        self.spec = self.reg['inputs']
        self.base = base
        self.private = base / 'private' / dataset
        self.export = base / 'exports' / dataset
        self.prep = self.private / 'preparation'
        self.public = self.private / 'graphs'
        self.labels = self.private / 'shards'
        self.sources = self.private / 'fits'
        self.targets = self.private / 'directions'
        self.domains = PLAN['domains']
        self.jobs = list(itertools.product(self.domains, PLAN['seeds']))
        self.first = (*self.jobs[0], self.domains[1])
        self.pilot_fit = self.private / 'pilot-fit'
        self.fragment = self.private / 'pilot-direction'
        self.recipes = list(range(len(list(run.recipes(PLAN)))))

    def graphs(self):
        start = time.monotonic()
        audit = restrict(INDEX[self.d] + raw_files(self.reg), [self.public, self.prep],
                         [LABELS[self.d]])
        result = split_graphs(self.spec, indices(self.reg))
        pins = {}
        for d, graphs in result.items():
            path = self.public / str(d)
            put(path, graphs)
            pins[str(d)] = sha(path)
        put(self.prep / 'graphs.json', dict(pins=pins, audit=audit, seconds=time.monotonic()-start))

    def prepare_source(self, s):
        dst = self.labels / str(s)
        audit = restrict([LABELS[self.d], INDEX[self.d][s]], [dst], [self.public / str(s)])
        import numpy as np
        path = INDEX[self.d][s]
        need(sha(path) == self.reg['pins'][str(path.relative_to(REPO))], 'source index')
        ids = sorted(np.load(path, allow_pickle=False).tolist())
        shard = split_labels(LABELS[self.d], ids, self.spec['graphs'])
        put(dst / 'y', shard)
        put(dst / 'receipt', dict(source=s, ids_sha256=digest(encode(ids)),
                                  sha256=sha(dst / 'y'), audit=audit))

    def attempt(self, folder, s, seed, t, pilot):
        def token(run_id):
            return producer.attempt_id(run_id, self.d, s, seed, t, pilot)
        prior = self.binding.get('prior_run_id')
        previous = None
        if prior:
            # A failed prior queue may never have reached this particular job.
            old = self.base.parent / prior / folder.relative_to(self.base) / 'ledger'
            if (old / (token(prior) + '.jsonl')).is_file():
                previous = token(prior)
        return dict(run_id=self.binding['run_id'], dataset=self.d, source=s, seed=seed,
                    target=t, attempt_id=token(self.binding['run_id']),
                    prior_attempt=previous, ledger_dir=folder / 'ledger')

    def compute(self, s, seed, t=None, pilot=False):
        start = time.monotonic()
        first_fit = (s, seed) == self.jobs[0]
        reuse = not pilot and first_fit and t in (None, self.first[2])
        selected = [0] if pilot else self.recipes[1:] if reuse else self.recipes
        fit = self.pilot_fit if pilot else self.sources / f'{s}-{seed}'
        direction = self.fragment if pilot else self.targets / f'{s}-{t}-{seed}'
        folder = fit if t is None else direction
        folder.mkdir()
        scratch = folder / 'scratch'
        scratch.mkdir()
        attempt = self.attempt(folder, s, seed, t, pilot)
        attempt['ledger_dir'].mkdir()
        os.environ.update(CUDA_VISIBLE_DEVICES=self.card['uuid'] if self.card else '', TMPDIR=str(scratch),
                          HOME=str(scratch), XDG_CACHE_HOME=str(scratch))
        source = self.labels / str(s) / 'y'
        allowed = [source, self.public / str(s)]
        if t is not None:
            allowed += [fit, self.public / str(t)]
        if reuse:
            allowed.append(self.pilot_fit if t is None else self.fragment)
        denied = producer.denied(self.private, LABELS[self.d], self.domains, s, t)
        audit = restrict(allowed, [folder, scratch], denied, self.card, scratch)
        device = 'cuda:0' if self.card else 'cpu'
        with cost.stage(attempt, 'job', device, recipe_indices=selected, pilot=pilot) as counts:
            import torch
            if self.card:
                need(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == self.card['name'],
                     'GPU binding')
                props = torch.cuda.get_device_properties(0)
                need(str(props.uuid).removeprefix('GPU-').lower() ==
                     self.card['uuid'].removeprefix('GPU-').lower(), 'physical GPU mismatch')
            for i in (s,) if t is None else (s, t):
                need(sha(self.public / str(i)) == self.receipts['graphs']['pins'][str(i)], 'graph pin')
            need(sha(source) == self.receipts['labels'][str(s)]['sha256'], 'shard pin')
            graphs, shard = read(self.public / str(s)), read(source)
            need([g['gid'] for g in graphs] == shard['gids'], 'graph alignment')
            if t is None:
                result = self.train(fit, graphs, shard['y'], seed, device, selected, attempt, reuse)
            else:
                result = self.predict(fit, direction, graphs, shard['y'], read(self.public / str(t)),
                                      device, selected, attempt, reuse)
            counts['peak_bytes'] = torch.cuda.max_memory_allocated() if self.card else 0
            counts['disk_bytes'] = sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())
        result.update(audit=audit, source=s, seed=seed, target=t, card=self.card or dict(device="cpu"),
                      elapsed=time.monotonic()-start, cost=cost.summary(attempt))
        put(folder / 'receipt', result)

    def train(self, folder, graphs, y, seed, device, selected, attempt, reuse):
        # Immutable pilot files remain outside the writable bulk directory.
        if reuse:
            file = self.pilot_fit / 'receipt'
            need(sha(file) == self.anchor['fit'], 'pilot fit changed')
            first = read(file)
            default = first['fits'][0]
            files = {f'0-{e}.pt': pin for e, pin in default['weights'].items()}
            files['h.json'] = default['h']['sha256']
            for name, pin in files.items():
                copy_checked(self.pilot_fit / name, folder / name, pin)
        if selected:
            result = run.fit(PLAN, self.d, graphs, y, seed, device, folder,
                             recipe_indices=selected, attempt=attempt)
        else:
            result = dict(fits=[], cv=None, seconds=0.)
        if reuse:
            result['fits'].insert(0, default)
            result.update(cv=first['cv'], reused_fit=self.anchor['fit'])
        return result

    def predict(self, fit, folder, graphs, y, target, device, selected, attempt, reuse):
        import v221_evidence as ev
        s, seed, t = (attempt[k] for k in ('source', 'seed', 'target'))
        pin = self.fit_pins[s, seed]
        need(sha(fit / 'receipt') == pin, 'source receipt')
        fits = read(fit / 'receipt')['fits']
        epoch = fits[0]['selected']
        unit = self.d, s, t, seed
        gids = [g['gid'] for g in target]

        def rows():
            if reuse:
                _, choice, items, z = ev._read(self.fragment, unit, gids, self.anchor['block'])
                need(choice == epoch, 'pilot epoch drift')
                for key, (slot, diag) in items.items():
                    yield key, z[slot], diag
            if selected:
                yield from run.predictions(PLAN, graphs, y, target, seed, device, fit,
                                           [fits[i] for i in selected], recipe_indices=selected,
                                           attempt=attempt)

        with closing(rows()) as stream, cost.stage(attempt, 'write') as counts:
            block = ev.write_block(folder, *unit, gids, stream, selected_epoch=epoch)
            counts['block_bytes'] = ev.block_path(folder, *unit).stat().st_size
        return dict(block=block, fit_sha256=pin, selected=epoch, reused_block=self.anchor['block']
                    if reuse else None, weights_sha256=digest(encode(producer.checkpoint_map(fits))))

    def seal_pilot(self, prep_seconds):
        start = time.monotonic()
        fit_path = self.pilot_fit / 'receipt'
        audit = restrict(INDEX[self.d] + [self.fragment, fit_path], [self.prep],
                         [LABELS[self.d]] + [self.labels / str(i) / 'y' for i in self.domains])
        import v221_evidence as ev
        s, seed, t = self.first
        ids = indices(self.reg)
        fit = read(fit_path)
        info = read(self.fragment / 'receipt')
        need(info['fit_sha256'] == sha(fit_path) == self.fit_pins[s, seed], 'pilot source')
        _, epoch, rows, z = ev._read(self.fragment, (self.d, s, t, seed), ids[t], info['block'])
        default = fit['fits'][0]
        need(epoch == default['selected'] and rows['H'][1]['source_control_sha256'] ==
             default['h']['sha256'], 'pilot CV/H')
        grid = dict(PLAN['grid'])
        grid.update({k: [v] for k, v in default['recipe'].items()})
        pairs = ev.expected_grid(dict(PLAN, grid=grid))
        ev._coverage(PLAN, self.d, ev.expected_core(PLAN, self.d), pairs, epoch, rows, z)
        times = dict(preparation_seconds=prep_seconds, fit_seconds=fit['elapsed'],
                     direction_seconds=info['elapsed'], seal_seconds=time.monotonic()-start,
                     write_seconds=info['cost']['stages']['write']['wall_seconds'],
                     stages=cost.aggregate([fit['cost'], info['cost']], {})['stages'])
        put(self.prep / 'pilot-seal', dict(sha256=sha(fit_path), direction=sha(self.fragment / 'receipt'),
            block=info['block'], timings=times, audit=audit, grid=len(pairs), core=len(rows)-len(pairs)))

    def seal(self):
        start = time.monotonic()
        reads = INDEX[self.d] + [self.pilot_fit / 'receipt', self.fragment / 'receipt']
        for s, seed in self.jobs:
            reads.append(self.sources / f'{s}-{seed}' / 'receipt')
            for t in self.domains:
                if s != t:
                    direction = self.targets / f'{s}-{t}-{seed}'
                    reads += [direction / 'receipt', direction / self.d / 'blocks']
        audit = restrict(reads, [self.export], [LABELS[self.d]] +
                         [self.labels / str(s) / 'y' for s in self.domains])
        import v221_evidence as ev
        ids = indices(self.reg)
        pairs, core = ev.expected_grid(PLAN), ev.expected_core(PLAN, self.d)
        fits, blocks, curves, summaries = {}, {}, [], []
        for folder, key in [(self.pilot_fit, 'fit'), (self.fragment, 'direction')]:
            need(sha(folder / 'receipt') == self.anchor[key], 'pilot receipt')
            summaries.append(read(folder / 'receipt')['cost'])
        for s, seed in self.jobs:
            fit_file = self.sources / f'{s}-{seed}' / 'receipt'
            pin = self.fit_pins[s, seed]
            need(sha(fit_file) == pin, 'fit changed')
            job = read(fit_file)
            curves.append((s, seed, job))
            summaries.append(job['cost'])
            default = job['fits'][0]
            weights = producer.checkpoint_map(job['fits'])
            fits[f'{s}-{seed}'] = dict(sha256=pin, weights=weights, h_checkpoint=default['h']['checkpoint'],
                h_sha256=default['h']['sha256'], audit=job['audit'], selected=default['selected'],
                cost_sha256=job['cost']['sha256'])
            for t in self.domains:
                if s == t:
                    continue
                folder = self.targets / f'{s}-{t}-{seed}'
                info = read(folder / 'receipt')
                unit = (self.d, s, t, seed)
                need(info['fit_sha256'] == pin, 'producer mismatch')
                _, epoch, rows, z = ev._read(folder, unit, ids[t], info['block'])
                need(epoch == default['selected'], 'choice mismatch')
                need(rows['H'][1]['source_control_sha256'] == default['h']['sha256'], 'H reference')
                ev._coverage(PLAN, self.d, core, pairs, epoch, rows, z)
                path = ev.block_path(folder, *unit)
                copy_checked(path, self.export / 'blocks' / path.name, info['block'])
                block = {k: info[k] for k in ('block', 'fit_sha256', 'weights_sha256', 'selected', 'audit')}
                blocks[path.name] = dict(block, receipt_sha256=sha(folder / 'receipt'),
                                         cost_sha256=info['cost']['sha256'])
                summaries.append(info['cost'])
        run.curves(self.export / 'source_curves.csv', self.d, curves)
        totals = cost.aggregate(summaries, self.anchor['timings'])
        stages = totals['stages']
        need(totals['h_fits'] == len(self.jobs) and stages['fit']['completed'] ==
             len(self.jobs)*len(self.recipes) and stages['fold']['completed'] ==
             len(self.jobs)*PLAN['epoch_diagnostic']['folds'] and
             all(not (v['failed'] or v['open']) for v in stages.values()), 'attempt coverage')
        put(self.export / 'costs.json', totals)
        unit = dict(binding=self.binding, dataset=self.d, card=self.card or dict(device="cpu"), device_id=self.base.stat().st_dev,
            host=socket.gethostname(), workers=self.workers, audit=audit, preparation=self.receipts,
            fits=fits, blocks=blocks, source_curves=sha(self.export / 'source_curves.csv'),
            seal_seconds=time.monotonic()-start, costs=sha(self.export / 'costs.json'),
            source_ready=producer.source_ready(self.fit_pins), pilot_sha256=self.pilot_pin)
        producer.validate(unit, self.d, PLAN, self.reg, self.binding, self.base, ids)
        put(self.export / 'unit.json', unit)
        print('UNIT SEALED', self.d, sha(self.export / 'unit.json'))

    def pilot(self):
        start = time.monotonic()
        for path in (self.private, self.prep, self.public, self.labels, self.sources, self.targets):
            external(path).mkdir(parents=True)
        for s in self.domains:
            (self.labels / str(s)).mkdir()
        schedule(self.graphs, [()])
        schedule(self.prepare_source, [(s,) for s in self.domains])
        self.receipts = dict(graphs=read(self.prep / 'graphs.json'),
                             labels={str(s): read(self.labels / str(s) / 'receipt') for s in self.domains})
        prep_seconds = time.monotonic()-start
        s, seed, t = self.first
        schedule(self.compute, [(s, seed, None, True)])
        self.fit_pins = {(s, seed): sha(self.pilot_fit / 'receipt')}
        schedule(self.compute, [(s, seed, t, True)])
        schedule(self.seal_pilot, [(prep_seconds,)])
        seal = read(self.prep / 'pilot-seal')
        put(self.private / 'pilot.json', dict(binding=self.binding, dataset=self.d, host=socket.gethostname(),
            card=self.card or dict(device="cpu"), preparation=self.receipts, fit=seal.pop('sha256'), **seal))
        pin = sha(self.private / 'pilot.json')
        print('PILOT SEALED', self.d, pin, seal['timings'], flush=True)
        return pin

    def blind(self, pilot_pin):
        path = self.private / 'pilot.json'
        need(sha(path) == pilot_pin, 'wrong pilot digest')
        self.anchor, self.pilot_pin = read(path), pilot_pin
        need(self.anchor['binding'] == self.binding and self.anchor['dataset'] == self.d
             and self.anchor['host'] == socket.gethostname(), 'pilot scope')
        if self.card:
            need(all(self.anchor['card'][k] == self.card[k] for k in self.card if k != 'used_mib'),
                 'pilot device mismatch')
        self.receipts = self.anchor['preparation']
        external(self.export).mkdir(parents=True)
        schedule(self.compute, self.jobs, self.workers)
        self.fit_pins = {(s, seed): sha(self.sources / f'{s}-{seed}' / 'receipt')
                         for s, seed in self.jobs}
        ready = producer.source_ready(self.fit_pins)
        put(self.private / 'ready.json', ready)
        print('SOURCE READY', ready, flush=True)
        schedule(self.compute, [(s, seed, t) for s, seed in self.jobs for t in self.domains if s != t],
                 self.workers)
        schedule(self.seal, [()])


def local_receipts(base, d):
    private = base / 'private' / d
    yield private / 'ready.json'
    yield private / 'pilot.json'
    yield private / 'pilot-fit/receipt'
    yield private / 'pilot-direction/receipt'
    for s, seed in itertools.product(PLAN['domains'], PLAN['seeds']):
        yield private / 'fits' / f'{s}-{seed}' / 'receipt'
        for t in PLAN['domains']:
            if s != t:
                yield private / 'directions' / f'{s}-{t}-{seed}' / 'receipt'


def _global_role(action, base, binding, slot, release, expected=None):
    """Strictly local six-unit seal and fresh, separately authorized score roles."""
    blind = base / 'freeze' / 'blind'
    scores = base / 'score' / 'out'
    exports = base / 'exports'
    index_files = sum(INDEX.values(), [])
    if action == 'freeze':
        reads = index_files + [exports] + [p for d in REG for p in local_receipts(base, d)]
        audit = restrict(reads, [slot], sorted(set(LABELS.values())))
        producer.inventory(exports, REG)
    else:
        reads = index_files + [blind, base / 'freeze' / 'receipt'] + list(LABELS.values())
        reads += [exports / d / 'unit.json' for d in REG]
        if action == 'verify':
            reads += [scores, base / 'score' / 'receipt']
        audit = restrict(reads, [slot], [raw_files(r)[0] for r in REG.values()])
    import v221_evidence as ev
    index = {d: indices(r) for d, r in REG.items()}
    seals, units = {}, {}
    for d in REG:
        file = exports / d / 'unit.json'
        seals[d] = sha(file)
        need(seals[d] == release['freezes'][d], 'untrusted original seal')
        unit = units[d] = read(file)
        producer.validate(unit, d, PLAN, REG[d], binding, base, index[d])
        if action == 'freeze':
            producer.check_local(base, d, seals[d], unit, PLAN)
            need(len(unit['blocks']) == REG[d]['units'], 'block count')
            for s, t in itertools.permutations(PLAN['domains'], 2):
                for seed in PLAN['seeds']:
                    dest = ev.block_path(blind, d, s, t, seed)
                    copy_checked(file.parent / 'blocks' / dest.name, dest,
                                 unit['blocks'][dest.name]['block'])
    evidence = dict(binding, units=seals)
    if action == 'freeze':
        pin = ev.freeze(blind, PLAN, index, evidence)
        put(slot / 'receipt', dict(freeze=pin, evidence=evidence, audit=audit))
        print('GLOBAL FREEZE', pin, 'units', seals)
        return
    pin = sha(blind / 'freeze.json')
    frozen = read(base / 'freeze' / 'receipt')
    need(pin == frozen['freeze'] == release['global_sha256'] and evidence == frozen['evidence']
         and seals == release['freezes'], 'global anchor mismatch')
    if expected:
        d, core_pin = expected
        need(sha(blind / d / 'core/blind_manifest.json') == core_pin, 'wrong core manifest')

    def labels(d, source, target, gids):
        need(gids == index[d][target], 'wrong target order')
        def domain(i):
            shard = split_labels(LABELS[d], index[d][i], REG[d]['inputs']['graphs'])
            need(digest(encode(shard)) == units[d]['preparation']['labels'][str(i)]['sha256'],
                 'changed source identity or labels')
            return shard
        src, tgt = domain(source), domain(target)
        need(src['classes'] == tgt['classes'], 'inconsistent frozen class encoding')
        return tgt['y']

    if action == 'verify':
        original = read(base / 'score' / 'receipt')['result']
        need(read(base / 'score' / 'receipt')['release_sha256'] == digest(encode(release))
             and original['freeze'] == pin and original['score_sha256'] == sha(scores / 'score_manifest.json'),
             'score receipt')
    result = getattr(ev, action)(blind, scores, PLAN, index, evidence, pin, labels)
    need(result['rescored'] is (action == 'verify') and len(result['families']) == 2 * len(REG), 'receipt')
    if action == 'verify':
        for rel, obj in result['families'].items():
            path = slot / rel
            path.parent.mkdir(parents=True)
            put(path, obj)
    put(slot / 'receipt', dict(result=result, audit=audit, release_sha256=digest(encode(release))))
    print(action, pin, 'rescored=' + str(result['rescored']))


def milestone(d, pin):
    reg = REG[d]
    return f"{pin} units={reg['units']} predictions={reg['units'] * reg['outputs_per_unit']}"


def project(base, d, slot, binding, release):
    """Common formal handoff only after independent global verification."""
    scores = base / 'score/out'
    blind = base / 'freeze/blind'
    reports, logs = ROOT / 'reports' / d, ROOT / 'logs' / d
    for path in (reports, logs):
        need(path.resolve() == path, 'unsafe report destination')
        path.mkdir(parents=True, exist_ok=True)
    local = base / 'exports' / d
    approval = external(Path(os.environ['APPROVAL_JSON']))
    audit = restrict([scores, blind, base / 'score/receipt', base / 'verify', approval,
                      ROOT / 'configs/plan.json', local / 'unit.json', local / 'costs.json',
                      local / 'source_curves.csv'], [reports, logs, slot], [LABELS[d]])
    import v221_archive
    result = v221_archive.project(ROOT, base, d, binding, release, approval)
    put(slot / 'receipt', dict(audit=audit, result=result, binding=binding))


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['snapshot', 'preflight', 'pilot', 'blind', 'freeze',
                                          'score', 'verify', 'automatic'])
    parser.add_argument('--dataset', default=os.getenv('GRAPHCPF_DATASET'), choices=list(REG))
    parser.add_argument('--snapshot')
    parser.add_argument('--digest-dir', type=Path)
    parser.add_argument('--blind-sha256')
    parser.add_argument('--pilot-sha256')
    parser.add_argument('--gpu-index', type=int)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    spec = snapshot(PLAN)
    a, d = args.action, args.dataset
    if a == 'snapshot':
        print(encode(spec).decode())
        return
    need(d in REG, 'select a dataset')
    if a == 'preflight':
        schedule(preflight, [(d,)])
        return
    need(args.snapshot == spec['snapshot'] and all(r['status'] == 'ready' for r in REG.values()),
         'snapshot or status')
    need(all(os.environ.get(k + '_NUM_THREADS') == '1' for k in ('OMP', 'OPENBLAS', 'MKL', 'NUMEXPR'))
         and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
         and sys.dont_write_bytecode, 'use scripts/pipeline.sh')
    doc, approval_pin = protected('APPROVAL_JSON')
    approved(doc, spec, d, a, os.environ['V221_SESSION'])
    need(doc['run_id'] == os.environ['RUN_ID'], 'wrong run ID')
    binding = dict(run_id=doc['run_id'], snapshot=spec['snapshot'], approval_sha256=approval_pin,
                   coordinator_signoff=doc['coordinator_signoff'], versions=spec['versions'],
                   approval_id=doc['approval_id'], runner_session=doc['runner_session'])
    need(doc['host'] == socket.gethostname(), 'wrong production host')
    binding['host'] = doc['host']
    if 'prior_run_id' in doc:
        from v221_approval import NAME
        prior = doc['prior_run_id']
        need(NAME.fullmatch(prior) and prior != doc['run_id'] and
             external(DISK / 'v221-runs' / prior).is_dir(), 'missing previous run')
        binding['prior_run_id'] = prior
    base = external(DISK / 'v221-runs' / doc['run_id'])
    if a in ('pilot', 'blind', 'freeze', 'score'):
        need(not args.digest_dir and not args.blind_sha256, 'unexpected receipt arguments')
    if a in ('pilot', 'blind'):
        need(not (base / 'exports' / d).exists()
             and not (base / 'freeze').exists(), 'duplicate or frozen run')
        need(args.gpu_index in (0, 1) and 1 <= args.workers <= 12,
             'explicit GPU and worker count')
        card = gpu(args.gpu_index)
        print('GPU', card, flush=True)
        unit = _Unit(base, d, binding, card, args.workers)
        if a == 'pilot':
            need(not args.pilot_sha256, 'unexpected pilot digest')
            unit.pilot()
        else:
            need(args.pilot_sha256, 'original pilot digest required')
            unit.blind(args.pilot_sha256)
        return
    release, _ = protected('ORIGINALS_JSON' if a == 'freeze' else 'RELEASE_JSON')
    fields = {'run_id', 'snapshot', 'approval_sha256', 'coordinator_signoff', 'freezes'}
    producer.exact(release, fields if a == 'freeze' else fields | {'global_sha256'}, 'controller pins')
    released(release, binding, REG, d, sha(base / 'exports' / d / 'unit.json'))
    if a == 'freeze':
        # Enumerate the local inventory independently, before the label-denied freeze role.
        devices = {i: gpu(i, idle=False) for i in (0, 1)}
        for name in REG:
            file = base / 'exports' / name / 'unit.json'
            need(sha(file) == release['freezes'][name], 'original producer digest')
            card = read(file)['card']
            producer.hardware(card)
            need(card['index'] in devices and all(card[k] == devices[card['index']][k]
                 for k in card if k != 'used_mib'), 'foreign device')
    if a == 'automatic' or args.digest_dir:
        need(a in ('automatic', 'verify') and args.digest_dir == base / 'common' / d,
             'common receipt path')
        if a == 'automatic':
            external(args.digest_dir).mkdir(parents=True)
            schedule(project, [(base, d, args.digest_dir, binding, release)])
            return
        need(args.blind_sha256 and read(args.digest_dir / 'receipt')['binding'] == binding,
             'common verification inputs')
        slot = args.digest_dir / 'recheck'
        expected = (d, args.blind_sha256)
    else:
        slot, expected = base / a, None
    external(slot).mkdir(parents=True)
    schedule(_global_role, [(a, base, binding, slot, release, expected)])
    if expected:
        print('INDEPENDENT VERIFY', milestone(*expected), 'rescored=True')


def run_blind(dataset, snapshot_sha256, gpu_index, workers=4, *, pilot_sha256):
    """Callable entry for external schedulers. Always cross the same approval boundary."""
    subprocess.run(['bash', str(ROOT / 'scripts/pipeline.sh'), 'blind', '--dataset', dataset,
                    '--snapshot', snapshot_sha256, '--gpu-index', str(gpu_index),
                    '--workers', str(workers), '--pilot-sha256', pilot_sha256], check=True)


if __name__ == '__main__':
    main()
