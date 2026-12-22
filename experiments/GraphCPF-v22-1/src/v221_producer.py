"""Closed local producer schema and links from source receipts to direction blocks."""
import itertools
import math
import re
import socket

from v221_approval import SHA, digest, encode, need, read, sha
from v221_role import label_path
import v221_run as run
import v221_cost as cost


def exact(obj, names, what):
    need(type(obj) is dict and set(obj) == set(names), f'{what} inventory')


def inventory(root, expected):
    need(root.resolve(strict=True) == root and root.is_dir(), 'local directory')
    names = set()
    for p in root.iterdir():
        need(not p.is_symlink() and (p.is_dir() or p.is_file()), 'unexpected local entry')
        names.add(p.name)
    need(names == set(expected), f'local inventory {root}')


def audit(record, denied):
    exact(record, ('pid', 'abi', 'denied'), 'role audit')
    need(all(type(record[k]) is int and record[k] > 0 for k in ('abi', 'pid'))
         and record['denied'] == list(map(str, denied)), 'role denial evidence')


def hardware(card):
    exact(card, ('index', 'name', 'pci', 'uuid', 'total_mib', 'used_mib', 'driver'), 'GPU')
    need(card['name'] == 'NVIDIA GeForce RTX 4080 SUPER'
         and all(type(card[k]) is int for k in ('index', 'total_mib', 'used_mib'))
         and card['index'] >= 0 and card['total_mib'] >= 16376 and 0 <= card['used_mib'] < 512
         and re.fullmatch(r'GPU-[0-9a-fA-F-]{36}', card['uuid'])
         and re.fullmatch(r'[0-9a-fA-F]{8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.\d', card['pci'])
         and re.fullmatch(r'[0-9.]+', card['driver']), 'physical GPU')


def source_ready(pins):
    return digest(encode(sorted(pins.items())))


def denied(private, label, domains, s, t):
    return ([label] + [private / 'shards' / str(i) / 'y' for i in domains if i != s]
            + [private / 'graphs' / str(i) for i in domains if i not in (s, t)])


def attempt_id(run_id, dataset, s, seed, t, pilot):
    return digest(encode([run_id, dataset, s, seed, t, pilot]))


def checkpoint_map(fits):
    return {str(i): cfg['weights'] for i, cfg in enumerate(fits)}


def checkpoints(plan, dataset, record):
    configs = list(run.recipes(plan))
    exact(record['weights'], map(str, range(len(configs))), 'recipe')
    for i in range(len(configs)):
        epochs = set(plan['grid']['epoch'])
        if i == 0 and dataset in plan['epoch_diagnostic']['units']:
            epochs.update(plan['epoch_diagnostic']['epochs'])
        weights = record['weights'][str(i)]
        exact(weights, map(str, epochs), 'checkpoint')
        need(all(SHA.fullmatch(pin) for pin in weights.values()), 'weight hash')
    choice = record['selected']
    if dataset in plan['epoch_diagnostic']['units']:
        need(type(choice) is int and choice in plan['epoch_diagnostic']['epochs'], 'selection')
    else:
        need(choice is None, 'unregistered selection')
    need(record['h_checkpoint'] == record['weights']['0'][str(plan['defaults']['epoch'])]
         and SHA.fullmatch(record['h_sha256']), 'source H checkpoint')


def validate(unit, dataset, plan, reg, binding, base, ids):
    """Run before accepting a seal, even when its trusted external hash matches."""
    exact(unit, ('binding', 'dataset', 'card', 'host', 'workers', 'audit', 'preparation',
                 'fits', 'blocks', 'source_curves', 'seal_seconds', 'costs', 'source_ready',
                 'pilot_sha256', 'device_id'), 'producer')
    private = base / 'private' / dataset
    need(unit['binding'] == binding and unit['dataset'] == dataset
         and unit['host'] == socket.gethostname() == binding['host']
         and unit['device_id'] == base.stat().st_dev
         and type(unit['workers']) is int and 1 <= unit['workers'] <= 12, 'producer identity')
    hardware(unit['card'])
    need(all(SHA.fullmatch(unit[k]) for k in ('source_curves', 'costs', 'pilot_sha256'))
         and math.isfinite(unit['seal_seconds']) and unit['seal_seconds'] >= 0, 'producer seals')
    domains = plan['domains']
    label = label_path(reg['inputs'])
    audit(unit['audit'], [label] + [private / 'shards' / str(i) / 'y' for i in domains])
    prep = unit['preparation']
    exact(prep, ('graphs', 'labels'), 'preparation')
    exact(prep['graphs'], ('pins', 'audit', 'seconds'), 'splitter')
    exact(prep['graphs']['pins'], map(str, domains), 'graphs')
    exact(prep['labels'], map(str, domains), 'shards')
    audit(prep['graphs']['audit'], [label])
    need(math.isfinite(prep['graphs']['seconds']) and prep['graphs']['seconds'] >= 0, 'split time')
    for i in domains:
        shard = prep['labels'][str(i)]
        exact(shard, ('ids_sha256', 'sha256', 'source', 'audit'), 'shard')
        audit(shard['audit'], [private / 'graphs' / str(i)])
        need(shard['source'] == i and shard['ids_sha256'] == digest(encode(ids[i]))
             and SHA.fullmatch(shard['sha256']) and SHA.fullmatch(prep['graphs']['pins'][str(i)]),
             'source identity')

    jobs = list(itertools.product(domains, plan['seeds']))
    exact(unit['fits'], [f'{s}-{seed}' for s, seed in jobs], 'source fits')
    exact(unit['blocks'], [f'{s}-{t}-{seed}.bin' for s, seed in jobs for t in domains if t != s],
          'direction blocks')
    pins = {}
    for s, seed in jobs:
        fit = unit['fits'][f'{s}-{seed}']
        exact(fit, ('sha256', 'weights', 'selected', 'h_checkpoint', 'h_sha256', 'audit',
                    'cost_sha256'), 'source')
        audit(fit['audit'], denied(private, label, domains, s, None))
        checkpoints(plan, dataset, fit)
        need(SHA.fullmatch(fit['sha256']) and SHA.fullmatch(fit['cost_sha256']), 'fit hash')
        pins[s, seed] = fit['sha256']
        for t in domains:
            if t == s:
                continue
            block = unit['blocks'][f'{s}-{t}-{seed}.bin']
            exact(block, ('block', 'fit_sha256', 'weights_sha256', 'selected', 'audit',
                          'cost_sha256', 'receipt_sha256'), 'direction')
            audit(block['audit'], denied(private, label, domains, s, t))
            need(block['fit_sha256'] == fit['sha256'] and block['selected'] == fit['selected']
                 and block['weights_sha256'] == digest(encode(fit['weights']))
                 and all(SHA.fullmatch(block[k]) for k in ('block', 'cost_sha256', 'receipt_sha256')),
                 'direction to source link')
    need(source_ready(pins) == unit['source_ready'], 'SOURCE READY mismatch')


def check_local(base, dataset, expected, unit, plan):
    """The freeze reader has access to original receipts only, never to weights or shards."""
    folder = base / 'exports' / dataset
    inventory(folder, ['unit.json', 'blocks', 'source_curves.csv', 'costs.json'])
    inventory(folder / 'blocks', unit['blocks'])
    need(sha(folder / 'unit.json') == expected and folder.stat().st_dev == unit['device_id'],
         'original unit seal')
    for key, rel in [('source_curves', 'source_curves.csv'), ('costs', 'costs.json')]:
        need(sha(folder / rel) == unit[key], rel)
    private = base / 'private' / dataset
    need(sha(private / 'pilot.json') == unit['pilot_sha256'], 'original pilot')
    need(read(private / 'ready.json') == unit['source_ready'], 'original source milestone')
    pilot = read(private / 'pilot.json')
    need(pilot['binding'] == unit['binding'] and pilot['dataset'] == dataset
         and pilot['host'] == unit['host'] and pilot['preparation'] == unit['preparation']
         and {k: v for k, v in pilot['card'].items() if k != 'used_mib'} ==
             {k: v for k, v in unit['card'].items() if k != 'used_mib'}, 'pilot identity')
    audit(pilot['audit'], [unit['audit']['denied'][0]] + [
        private / 'shards' / str(i) / 'y' for i in plan['domains']])
    first_s, first_t = plan['domains'][:2]
    first_seed = plan['seeds'][0]
    summaries = []
    def include(row, s, seed, t, pilot_phase):
        entry = row['cost']
        need(entry['attempt_id'] == attempt_id(unit['binding']['run_id'], dataset, s, seed, t,
                                              pilot_phase), 'attempt mismatch')
        summaries.append(entry)
    for role, t in [('fit', None), ('direction', first_t)]:
        file = private / ('pilot-' + role) / 'receipt'
        need(sha(file) == pilot[role], 'pilot receipt')
        row = read(file)
        audit(row['audit'], denied(private, unit['audit']['denied'][0], plan['domains'], first_s, t))
        include(row, first_s, first_seed, t, True)
        if t is None:
            default = row['fits'][0]
        else:
            need(row['block'] == pilot['block'] and row['fit_sha256'] == pilot['fit'],
                 'pilot block link')
    for s, seed in itertools.product(plan['domains'], plan['seeds']):
        stem = f'{s}-{seed}'
        fit = unit['fits'][stem]
        file = private / 'fits' / stem / 'receipt'
        need(sha(file) == fit['sha256'], 'original source receipt')
        job = read(file)
        include(job, s, seed, None, False)
        if (s, seed) == (first_s, first_seed):
            need(job['reused_fit'] == pilot['fit'] and job['fits'][0] == default, 'pilot fit reuse')
        need(job['source'] == s and job['seed'] == seed and job['target'] is None
             and job['card'] == unit['card'] and job['audit'] == fit['audit']
             and job['cost']['sha256'] == fit['cost_sha256']
             and [r['recipe'] for r in job['fits']] == list(run.recipes(plan))
             and checkpoint_map(job['fits']) == fit['weights']
             and job['fits'][0]['selected'] == fit['selected']
             and job['fits'][0]['h']['sha256'] == fit['h_sha256']
             and job['fits'][0]['h']['checkpoint'] == fit['h_checkpoint'], 'original fit links')
        for t in plan['domains']:
            if t == s:
                continue
            key = f'{s}-{t}-{seed}'
            info = unit['blocks'][key + '.bin']
            path = private / 'directions' / key / 'receipt'
            need(sha(path) == info['receipt_sha256'], 'original direction receipt')
            row = read(path)
            include(row, s, seed, t, False)
            if (s, seed, t) == (first_s, first_seed, first_t):
                need(row['reused_block'] == pilot['block'], 'pilot prediction reuse')
            need((row['source'], row['target'], row['seed']) == (s, t, seed)
                 and row['card'] == unit['card'] and row['cost']['sha256'] == info['cost_sha256']
                 and all(row[k] == info[k] for k in ('block', 'fit_sha256', 'weights_sha256',
                                                     'selected', 'audit')), 'original block links')
    need(cost.aggregate(summaries, pilot['timings']) == read(folder / 'costs.json'),
         'aggregate costs differ from original jobs')
