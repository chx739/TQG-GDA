"""V22.1 independent closeout. Trust roots are controller-held external SHA256 pins."""
import argparse
import csv
import math
import os
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
import v221_pipeline as p
from v221_approval import SHA, NAME, digest, encode, external, need, put, read, sha
from v221_producer import exact

PARENT = '88138cfa79756c424273af880d74c2f9508fe31e3e37925e277461fe815f8dc2'
GROUPS = dict(single=['Mutagenicity_edge', 'Mutagenicity_node'],
              dual=['NCI1_edge', 'NCI1_node', 'PROTEINS_edge', 'PROTEINS_node'])
ALL = sum(GROUPS.values(), [])
# Controller launch history only. Never used for computation or scheduling.
WORKERS = dict(Mutagenicity_edge=12, Mutagenicity_node=12, NCI1_edge=4,
               NCI1_node=12, PROTEINS_edge=12, PROTEINS_node=4)


def pin(obj):
    return digest(encode(obj))


def trusted(key):
    obj, h = p.protected(key)
    need(pin(obj) == h, 'noncanonical or duplicate keys ' + key)
    return obj


def distinct(values):
    values = list(values)
    need(all(type(v) is str and SHA.fullmatch(v) for v in values)
         and len(set(values)) == len(values), 'invalid or repeated digest')


def approval(a, spec):
    exact(a, ['code', 'snapshot', 'authors', 'reviewer', 'controller', 'review',
              'verdict', 'authorized', 'origins'], 'independent approval')
    need(a['code'] == sha(Path(__file__)) and a['snapshot'] == spec['snapshot'] == PARENT
         and a['authorized'] is True and a['verdict'] == 'PASS' and SHA.fullmatch(a['review'])
         and spec['datasets'] == ALL and p.PLAN['K'] == 0, 'closeout scope')
    exact(a['origins'], GROUPS, 'hosts')
    need(type(a['authors']) is list and a['authors'], 'authors')
    roles = a['authors'] + [a['reviewer'], a['controller']]
    for o in a['origins'].values():
        exact(o, ['host', 'run', 'approval', 'runner', 'scorer', 'verifier'], 'origin')
        need(NAME.fullmatch(o['host']) and NAME.fullmatch(o['run']), 'origin identity')
        roles.extend(o[k] for k in ('runner', 'scorer', 'verifier'))
    for k in ('host', 'run', 'approval'):
        need(len({o[k] for o in a['origins'].values()}) == 2, 'shared ' + k)
    distinct(o['approval'] for o in a['origins'].values())
    need(all(type(r) is str and r.strip() == r and r for r in roles)
         and len(set(r.casefold() for r in roles)) == len(roles), 'role conflict')


def originals(a, record):
    exact(record, ['approval', 'units'], 'originals')
    need(record['approval'] == pin(a), 'wrong approval')
    exact(record['units'], ALL, 'units')
    fields = ('seal', 'pilot', 'ready')
    for d, u in record['units'].items():
        exact(u, [*fields, 'workers'], 'original pins')
        need(type(u['workers']) is int and u['workers'] == WORKERS[d], 'launch schedule')
    distinct(u[k] for u in record['units'].values() for k in fields)


def attest(side, original, out):
    blind = out / 'freeze/blind'
    seal = read(blind / 'freeze.json')
    receipt = read(out / 'freeze/receipt')
    need(receipt['freeze'] == sha(blind / 'freeze.json') and
         receipt['evidence'] == seal['binding'], 'local freeze')
    families = {f'{d}/{f}': sha(blind / d / f / 'blind_manifest.json')
                for d in GROUPS[side] for f in ('core', 'grid')}
    need(seal['manifests'] == {k+'/blind_manifest.json': h for k, h in families.items()}
         and seal['binding']['units'] == seals(original, side), 'local families')
    return dict(side=side, originals=pin(original), freeze=receipt['freeze'], families=families)


def joint(original, records, pins):
    exact(records, GROUPS, 'attestations')
    exact(pins, GROUPS, 'independent pins')
    hashes = []
    for side, names in GROUPS.items():
        r = records[side]
        exact(r, ['originals', 'side', 'freeze', 'families'], 'attestation')
        need(r['side'] == side and r['originals'] == pin(original)
             and pin(r) == pins[side], 'foreign attestation')
        exact(r['families'], [f'{d}/{f}' for d in names for f in ('core', 'grid')], 'families')
        hashes.extend([r['freeze'], *r['families'].values()])
    distinct(hashes)
    return dict(originals=pin(original), hosts=records)


def release_ok(a, frozen, release):
    need(encode(release) == encode(dict(global_sha256=pin(frozen), authorize='score+verify',
                                       controller=a['controller'])), 'score release')


def seals(original, side):
    return {d: original['units'][d]['seal'] for d in GROUPS[side]}


class Paths:
    """Original absolute producer paths remain binding. Writes go only to closeout."""
    def __init__(self, base, out):
        self.base, self.out = base, out

    def stat(self):
        return self.base.stat()

    def __truediv__(self, key):
        need(key in ('private', 'exports', 'freeze', 'score', 'verify'), 'unknown path')
        return (self.base if key in ('private', 'exports') else self.out) / key


def device(unit, side):
    card = unit['card']
    p.producer.hardware(card)
    i = card['index']
    need(i in range(2 if side == 'dual' else 1), 'device index')
    live = p.gpu(i, idle=False)
    need(all(v == live[k] for k, v in card.items() if k != 'used_mib'), 'device identity')


def audit_local(paths, side, binding, original, archived=False):
    names = GROUPS[side]
    exports = paths / 'exports'
    reads = [exports]
    for d in names:
        private = paths / 'private' / d
        reads.extend(p.INDEX[d])
        reads.append(private / 'preparation/graphs.json')
        reads.extend(private / 'shards' / str(i) / 'receipt' for i in p.PLAN['domains'])
        for path in p.local_receipts(paths, d):
            reads.append(path)
            if path.name == 'receipt':
                reads.append(path.parent / 'ledger')
    if archived:
        reads.append(paths / 'freeze' / 'blind')
    p.restrict(reads, [], sorted(set(p.LABELS.values())))
    p.producer.inventory(exports, names)
    for d in names:
        h = original['units'][d]
        file = exports / d / 'unit.json'
        need(sha(file) == h['seal'], 'changed unit')
        unit = read(file)
        need(type(unit['workers']) is int and unit['workers'] == h['workers'],
             'sealed worker count mismatch')
        need(unit['pilot_sha256'] == h['pilot']
             and unit['source_ready'] == h['ready'], 'milestone')
        p.producer.validate(unit, d, p.PLAN, p.REG[d], binding, paths, p.indices(p.REG[d]))
        p.producer.check_local(paths, d, h['seal'], unit, p.PLAN)
        if archived:
            blind = paths / 'freeze' / 'blind' / d
            manifest = read(blind / 'core/blind_manifest.json')
            need(sha(blind / 'adapt_curves.csv') == manifest['adapt_curves_sha256']
                 and all(sha(blind / 'blocks' / name) == sha(file.parent / 'blocks' / name)
                         == entry['block'] for name, entry in unit['blocks'].items()),
                 'local archived blocks')
        private = paths / 'private' / d
        prep = unit['preparation']
        need(read(private / 'preparation/graphs.json') == prep['graphs'], 'graph receipt')
        for i, shard in prep['labels'].items():
            need(read(private / 'shards' / i / 'receipt') == shard, 'shard receipt')
        for path in p.local_receipts(paths, d):
            if path.name != 'receipt':
                continue
            cost = read(path)['cost']
            ledger = path.parent / 'ledger'
            p.producer.inventory(ledger, [cost['attempt_id']+'.jsonl'])
            need(p.cost.summary(dict(cost, ledger_dir=ledger)) == cost, 'ledger mismatch')


def restricted(action, paths, side, binding, local):
    # Only in this disposable fork. Require the complete registered plan and allow
    # exactly one projection of its dataset iteration, preserving all other fields.
    import v221_evidence as ev
    full = p.PLAN
    registered = ev._registered
    registered(full)
    names = GROUPS[side]
    def projected(plan):
        registered(full)
        need(encode(plan) == encode(dict(full, datasets=names)), 'projection')
    ev._registered = projected
    p.PLAN = dict(full, datasets=names)
    p.REG, p.INDEX, p.LABELS = [{d: mapping[d] for d in names}
                                for mapping in (p.REG, p.INDEX, p.LABELS)]
    if action == 'freeze':
        print('HOST-LOCAL ONLY. Parent GLOBAL FREEZE below cannot authorize scoring.', flush=True)
    p._global_role(action, paths, binding, paths / action, local)


def local_action(action, paths, side, binding, original, frozen=None, release=None):
    for d in GROUPS[side]:
        file = paths / 'exports' / d / 'unit.json'
        need(sha(file) == original['units'][d]['seal'], 'original seal')
        device(read(file), side)
    local = dict(freezes=seals(original, side), originals=pin(original))
    if action != 'freeze':
        need(frozen and release and release.get('global_sha256') == pin(frozen)
             and frozen['originals'] == pin(original), 'joint release required')
        need(attest(side, original, paths.out) == frozen['hosts'][side], 'foreign freeze')
        local.update(global_sha256=frozen['hosts'][side]['freeze'], joint=pin(frozen),
                     release=pin(release))
    p.schedule(audit_local, [(paths, side, binding, original)])
    external(paths / action).mkdir(parents=True)
    p.schedule(restricted, [(action, paths, side, binding, local)])
    if action == 'freeze':
        return attest(side, original, paths.out)
    if action == 'verify':
        return aggregate(paths, side, frozen, release)

def candidates():
    import v221_evidence as ev
    return [k for k, v in ev.expected_grid(p.PLAN).items() if k != v]


def validate_report(report, side, frozen, release):
    exact(report, ['side', 'joint', 'release', 'archive', 'results', 'rescored'], 'aggregate')
    need(report['side'] == side and report['joint'] == pin(frozen)
         and report['release'] == pin(release) and report['rescored'] is True, 'report scope')
    distinct([report['archive']])
    exact(report['results'], GROUPS[side], 'results')
    n = len(candidates())
    for row in report['results'].values():
        exact(row, ['A_ACC', 'C_ACC', 'delta_ACC', 'grid'], 'aggregate row')
        need(type(row['grid']) is list and len(row['grid']) == n, 'grid coverage')
        need(all(type(v) is float and math.isfinite(v) and abs(v) <= 100.00000001
                 for v in [row['A_ACC'], row['C_ACC'], row['delta_ACC'], *row['grid']])
             and min(row['A_ACC'], row['C_ACC']) >= 0
             and abs(row['C_ACC']-row['A_ACC']-row['delta_ACC']) < 1e-8, 'aggregate values')


def aggregate(paths, side, frozen, release):
    import v221_evidence as ev
    scores = paths / 'score' / 'out'
    score = read(paths / 'score' / 'receipt')
    verify = read(paths / 'verify' / 'receipt')
    result = verify['result']
    host = frozen['hosts'][side]
    local = dict(freezes=read(paths / 'freeze' / 'receipt')['evidence']['units'],
                 originals=frozen['originals'], global_sha256=host['freeze'],
                 joint=pin(frozen), release=pin(release))
    need(score['release_sha256'] == pin(local), 'local release binding')
    need(result['rescored'] is True and score['result']['rescored'] is False
         and verify['audit']['pid'] != score['audit']['pid']
         and verify['release_sha256'] == score['release_sha256']
         and result['freeze'] == host['freeze']
         and result['score_sha256'] == sha(scores / 'score_manifest.json')
         == score['result']['score_sha256'], 'independent verification')
    exact(result['families'], [k+'/verify_receipt.json' for k in host['families']], 'verified')
    for rel, obj in result['families'].items():
        need(read(paths / 'verify' / rel) == obj and obj['rescored'] is True
             and obj['blind_manifest_sha256'] == host['families'][rel.rsplit('/', 1)[0]],
             'family receipt')
    files = read(scores / 'score_manifest.json')['files']
    need(ev._inventory(scores) == set(files) | {'score_manifest.json'}
         and all(sha(scores / rel) == h for rel, h in files.items()), 'archive integrity')
    results = {}
    for d in GROUPS[side]:
        obj = read(scores / d / 'results_aggregate.json')
        results[d] = dict(A_ACC=obj['A_ACC'], C_ACC=obj['C_ACC'],
                          delta_ACC=obj['delta'][0], grid=[])
    with (scores / 'grid_deltas.csv').open(newline='') as stream:
        rows = csv.reader(stream)
        need(next(rows) == ['key', *GROUPS[side]], 'grid header')
        for key, row in zip(candidates(), rows, strict=True):
            need(row[0] == key, 'candidate')
            for d, val in zip(GROUPS[side], row[1:], strict=True):
                results[d]['grid'].append(float(val))
    report = dict(side=side, joint=pin(frozen), release=pin(release), rescored=True,
                  archive=pin([read(paths / 'freeze' / 'receipt'), score, verify]), results=results)
    validate_report(report, side, frozen, release)
    return report


def merge(reports, frozen, release, out):
    import v221_evidence as ev
    exact(reports, GROUPS, 'reports')
    for side, report in reports.items():
        validate_report(report, side, frozen, release)
    distinct(r['archive'] for r in reports.values())
    results = {d: row for r in reports.values() for d, row in r['results'].items()}
    grid = list(zip(*(results[d]['grid'] for d in ALL), strict=True))
    output = ev._Output(out, False)
    output.table('grid_deltas.csv', ['key', *ALL],
                 ([key, *row] for key, row in zip(candidates(), grid, strict=True)))
    output.json('common_improvement.json', dict(attempts=len(grid),
                all_positive=sum(min(row) > 0 for row in grid)))
    output.json('archive.json', dict(global_sha256=pin(frozen), release=pin(release),
                reports={s: pin(r) for s, r in reports.items()}, files=output.hashes,
                primary={d: {k: v for k, v in row.items() if k != 'grid'}
                         for d, row in results.items()}))


def analysis_record(paths, side, report):
    files = {}
    for d in GROUPS[side]:
        path = external(paths.out / 'analysis' / d / 'ANALYSIS.md')
        need(path.is_file() and path.read_text(encoding='utf-8').strip(), 'analysis')
        files[d] = sha(path)
    return dict(verified_report=pin(report), analysis=files)


def binding_for(a, side, spec):
    origin = a['origins'][side]
    doc, h = p.protected('APPROVAL_JSON')
    need(h == origin['approval'] and doc['host'] == socket.gethostname() == origin['host']
         and doc['run_id'] == origin['run'] and doc['runner_session'] == origin['runner'],
         'production identity')
    for d in GROUPS[side]:
        p.approved(doc, spec, d, 'blind', origin['runner'])
    forbidden = doc['author_sessions'] + [doc['runner_session'], doc['coordinator_signoff']]
    need(all(origin[k].casefold() not in {r.strip().casefold() for r in forbidden}
             for k in ('scorer', 'verifier')), 'producer role conflict')
    binding = {k: doc[k] for k in ('run_id', 'snapshot', 'coordinator_signoff', 'versions',
                                   'approval_id', 'runner_session', 'host')}
    if 'prior_run_id' in doc:
        prior = doc['prior_run_id']
        need(NAME.fullmatch(prior) and prior != doc['run_id'] and
             external(p.DISK / 'v221-runs' / prior).is_dir(), 'prior run')
        binding['prior_run_id'] = prior
    return dict(binding, approval_sha256=h)


def authorize(a, action, side, session):
    if action in ('join', 'merge'):
        need(side is None and session == a['controller'], 'controller only')
    else:
        role = dict(freeze='runner', score='scorer', verify='verifier', check='verifier', archive='verifier')[action]
        need(side in GROUPS and session == a['origins'][side][role], 'local role')


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['freeze', 'join', 'score', 'verify', 'archive', 'check', 'merge'])
    parser.add_argument('side', nargs='?', choices=GROUPS)
    args = parser.parse_args()
    action, side = args.action, args.side
    need(sys.dont_write_bytecode and sys.flags.isolated and
         all(os.environ.get(k+'_NUM_THREADS') == '1' for k in ('OMP','MKL','OPENBLAS','NUMEXPR'))
         and all(r['status'] == 'ready' for r in p.REG.values()), 'runtime')
    spec = p.snapshot(p.PLAN)
    a, original = trusted('CLOSEOUT'), trusted('ORIGINALS')
    approval(a, spec)
    originals(a, original)
    authorize(a, action, side, os.environ['V221_SESSION'])
    root = external(p.DISK / 'v221-closeout' / pin(original))
    frozen = release = None
    if action != 'freeze':
        pins = trusted('HOST_PINS')
        if action == 'join':
            frozen = joint(original, {s: trusted(s.upper()) for s in GROUPS}, pins)
            root.mkdir(parents=True, exist_ok=True)
            return publish(root / 'joint.json', frozen)
        frozen = trusted('JOINT')
        need(frozen == joint(original, frozen['hosts'], pins), 'joint mismatch')
        release = trusted('RELEASE')
        release_ok(a, frozen, release)
        if action == 'merge':
            reports = {s: trusted(s.upper()+'_REPORT') for s in GROUPS}
            merge(reports, frozen, release, root / 'merged')
            print('archive', sha(root / 'merged/archive.json'))
            return
    binding = binding_for(a, side, spec)
    paths = Paths(external(p.DISK / 'v221-runs' / binding['run_id']), root / side)
    if action in ('archive', 'check'):
        need(attest(side, original, paths.out) == frozen['hosts'][side], 'archive freeze')
        p.schedule(audit_local, [(paths, side, binding, original, True)])
        report = aggregate(paths, side, frozen, release)
        need(report == trusted(side.upper()+'_REPORT'), 'archive report')
        record = analysis_record(paths, side, report)
        if action == 'archive':
            return publish(paths.out / 'archive.json', record)
        need(record == trusted(side.upper()+'_ARCHIVE'), 'analysis archive')
        print('archive checked', pin(record))
        return
    obj = local_action(action, paths, side, binding, original, frozen, release)
    if obj is not None:
        publish(paths.out / (action+'.json'), obj)


def publish(path, obj):
    put(path, obj)
    print(path, sha(path))


if __name__ == '__main__':
    main()
