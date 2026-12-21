"""Verify the entire preparation, source, adaptation and scoring ledger by identity."""
from dataclasses import dataclass
import json
import re

from approval import custody, trusted_bytes, unique
from config import DIRECTIONS, FOLDS, FROZEN, SEEDS, keys, require
from diagnostics import validate_fit, validate_inputs
from eval_metrics import REPORTS, check_blind, filename
from storage import digest, encode, read_json, sha


@dataclass(frozen=True)
class Job:
    plan: object
    unit: str
    role: str
    source: int = -1
    target: int = -1

    @property
    def unit_dir(self):
        return self.plan.work / self.unit

    @property
    def key(self):
        name = self.role
        if self.source >= 0:
            name += f'_s{self.source}'
        if self.target >= 0:
            name += f'_t{self.target}'
        return name

    @property
    def receipt(self):
        return self.plan.receipts / self.unit / self.key / 'receipt.json'

    def fit_id(self, seed, component):
        return f'{self.unit}/{self.key}/{seed}/{component}'

    def graph(self, domain):
        return self.unit_dir / 'graphs' / f'd{domain}.json'

    def shard(self, domain):
        return self.unit_dir / 'private' / f's{domain}' / 'y.json'

    @property
    def model(self):
        return self.unit_dir / 'source' / f's{self.source}'

    @property
    def blind(self):
        return self.unit_dir / 'blind' / f's{self.source}_t{self.target}'

    @property
    def destination(self):
        return {'prepare-graphs': self.unit_dir / 'graphs',
                'prepare-source': self.shard(self.source).parent,
                'source': self.model, 'adapt': self.blind}[self.role]


def jobs(plan, role):
    for unit in plan.units:
        if role == 'prepare-graphs':
            yield Job(plan, unit, role)
        elif role == 'adapt':
            for s, t in DIRECTIONS:
                yield Job(plan, unit, role, s, t)
        else:
            for s in range(4):
                yield Job(plan, unit, role, s)


ROLES = ('prepare-graphs', 'prepare-source', 'source', 'adapt')


def inputs(job, rows):
    u, s, t = job.unit, job.source, job.target
    if job.role == 'prepare-graphs':
        return None
    graphs = rows[Job(job.plan, u, 'prepare-graphs')]['graphs']
    if job.role == 'prepare-source':
        return graphs[s]
    prepared = rows[Job(job.plan, u, 'prepare-source', s)]
    refs = {k: prepared[k] for k in ('graph', 'ids', 'shard')}
    require(refs['graph'] == graphs[s], 'bad source preparation')
    if t >= 0:
        refs.update(target_graph=graphs[t], models=rows[Job(job.plan, u, 'source', s)]['outputs'])
    return refs


def check_classes(rows):
    by_dataset = {}
    for job, row in rows.items():
        if job.role == 'prepare-source':
            ds = job.unit.split('_')[0]
            require(by_dataset.setdefault(ds, row['classes']) == row['classes'], 'inconsistent raw classes')


def valid_hashes(values):
    require(all(isinstance(x, str) and re.fullmatch('[0-9a-f]{64}', x) for x in values), 'invalid SHA-256')


def check_fits(job, seed, fits, seen, source=None, target_count=None):
    def check(row, key, component):
        expected = job.fit_id(seed, component)
        validate_fit(row, key, expected)
        require(expected not in seen, 'duplicate fit identity')
        seen.add(expected)

    require(isinstance(fits, dict) and fits, 'empty fit ledger')
    if job.role == 'source':
        require(set(fits) == {'folds', 'calibrators', 'views'} and fits['calibrators'] == 3
                and fits['views'] == 2 and isinstance(fits['folds'], list)
                and len(fits['folds']) == FOLDS, 'incomplete source fits')
        for k, fold in enumerate(fits['folds']):
            check(fold, 'source', f'fold{k}')
        count = sum(f['held_out']['graphs'] for f in fits['folds'])
        require(all(f['graphs'] + f['held_out']['graphs'] == count for f in fits['folds']),
                'inconsistent fold counts')
        return
    require(set(fits) == set(keys(job.plan.profile)), 'incomplete method fits')
    count = sum(f['held_out']['graphs'] for f in source['folds'])
    for name, row in fits.items():
        check(row, name, name)
    for name, row in fits.items():
        if name in FROZEN:
            require(row['folds'] == fits['anchor']['folds'], 'divergent shared replay')
            for query, fold in zip(row['folds'], source['folds'], strict=True):
                validate_inputs(query, fold, target_count)
        else:
            for i,(update,fold) in enumerate(zip(row['updates'],source['folds'],strict=True)):
                require(update['held']['graphs']==fold['held_out']['graphs']
                        and update['held']['input_table_rows']==fold['input_table_rows']
                        and update['query']['graphs']==target_count
                        and update['query']['input_table_rows']==fold['input_table_rows']
                        and update['held']['kernel_views']==fold['held_out']['kernel_views']
                        and update['query']['kernel_views']==fits['anchor']['folds'][i]['kernel_views'],
                        'unmatched fold inputs')
                fid=job.fit_id(seed, name+f'_fold{i}')
                require(fid not in seen,'duplicate fold update')
                seen.add(fid)


def check_receipts(plan, manifest, snap, identity):
    require(manifest['identity'] == identity and set(manifest['blind']) == set(plan.units), 'wrong freeze')
    expected = sha(encode(snap))
    require(digest(plan.receipts / 'snapshot.json') == manifest['snapshot'] == expected, 'changed snapshot receipt')
    seen = set()
    rows, names, prepared = {}, set(), {u: {} for u in plan.units}
    for role in ROLES:
        for job in jobs(plan, role):
            rel = str(job.receipt.relative_to(plan.receipts))
            names.add(rel)
            value = manifest['receipts'].get(rel)
            valid_hashes([value])
            row = read_json(job.receipt, value)
            require(sha(encode(row)) == value, 'noncanonical or duplicate receipt field')
            require((row['unit'], row['job'], row['identity']) == (job.unit, job.key, identity)
                    and row['denials'] > 0, 'wrong receipt identity')
            refs = inputs(job, rows)
            if role == 'prepare-graphs':
                require(len(row['graphs']) == 4, 'missing graph partition')
                valid_hashes(row['graphs'])
            elif role == 'prepare-source':
                require(row['graph'] == refs, 'wrong prepared source')
                valid_hashes([row['ids'], row['shard'], row['classes']])
                prepared[job.unit][job.source] = row
            else:
                require(row['inputs'] == refs, 'broken production inputs')
                ext = 'npz' if role == 'source' else 'json'
                require(set(row['outputs']) == {f'{seed}.{ext}' for seed in SEEDS}
                        and set(row['fits']) == set(map(str, SEEDS)), 'incomplete seed ledger')
                valid_hashes(row['outputs'].values())
                if role == 'source':
                    for seed in SEEDS:
                        check_fits(job, seed, row['fits'][str(seed)], seen)
                else:
                    source = rows[Job(plan, job.unit, 'source', job.source)]['fits']
                    for seed in SEEDS:
                        name = filename(job.source, job.target, seed)
                        ref = manifest['blind'][job.unit].get(name)
                        require(ref == row['outputs'][f'{seed}.json'], 'blind / receipt mismatch')
                        pred = read_json(job.unit_dir / 'blind' / name, ref)
                        require(sha(encode(pred)) == ref, 'noncanonical or duplicate blind field')
                        require((pred['unit'], pred['source'], pred['target'], pred['seed']) ==
                                (job.unit, job.source, job.target, seed)
                                and set(pred['methods']) == set(keys(plan.profile))
                                and sha(encode(pred['ids'])) == prepared[job.unit][job.target]['ids'],
                                'crossed direction or ID order')
                        check_fits(job, seed, row['fits'][str(seed)], seen, source[str(seed)], len(pred['ids']))
                        require({k: v['diagnostics'] for k, v in pred['methods'].items()} ==
                                row['fits'][str(seed)], 'blind diagnostics mismatch')
            rows[job] = row
    check_classes(rows)
    require(set(manifest['receipts']) == names, 'wrong production ledger')
    for unit in plan.units:
        check_blind(plan.work / unit / 'blind', manifest['blind'][unit])
    return prepared


def anchor(manifest, frozen):
    require(sha(encode(manifest)) == frozen, 'wrong blind digest')
    return dict(identity=manifest['identity'], blind_sha256=frozen,
                snapshot_receipt=manifest['snapshot'], production=sha(encode(manifest['receipts'])))


def check_anchor(plan, manifest, frozen, command):
    wanted = anchor(manifest, frozen)
    require(read_json(plan.receipts / 'freeze' / 'anchor.json') == wanted, 'wrong freeze record')
    if command != 'all':
        # The independently held copy is mandatory in addition to the user-supplied digest.
        original = json.loads(trusted_bytes(custody(plan, 'anchor.json')), object_pairs_hook=unique)
        require(original == wanted, 'wrong independent anchor')


def match_truth(prepared, ids, y, classes):
    require(sha(encode(ids)) == prepared['ids'], 'changed target IDs')
    require(sha(encode(y.tolist())) == prepared['shard'], 'changed target labels')
    require(sha(encode(classes)) == prepared['classes'], 'changed class coding')


def check_score(plan, frozen, identity):
    path = plan.receipts / 'audit/score.json'
    require(path.is_file(), 'missing score receipt')
    scores = read_json(path)
    require(scores.get('identity') == identity and type(scores.get('exit_code')) is int
            and scores['exit_code'] == 0 and all(u.get('rescored') is False for u in scores['units'].values()),
            'invalid score metadata')
    require(scores['blind_sha256'] == frozen and scores['stage'] == 'score'
            and set(scores['units']) == set(plan.units), 'stale score receipt')
    for unit in plan.units:
        reports = plan.work / unit / 'reports'
        require(set(p.name for p in reports.iterdir()) == set(REPORTS), 'missing score reports')
        require({k: digest(reports / k) for k in REPORTS} == scores['units'][unit]['reports'],
                'score report digest mismatch')
    return digest(path)
