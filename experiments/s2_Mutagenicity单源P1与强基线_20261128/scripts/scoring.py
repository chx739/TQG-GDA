"""Seal the complete P1 matrix before granting the independent scorer access to H labels."""
from contextvars import ContextVar
from itertools import combinations, product
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from cela.artifacts import digest, output_file, read_json, write_json
from cela.pipeline import Settings
from legacy.s2_20261126.scripts import fixed_score_tables as tables
from legacy.s2_20261126.scripts.full_score_verify import UNIT, _index
from legacy.s2_20261126.scripts.score import write_csv
from legacy.s2_20261126.scripts.warm_score import require
from . import inputs, units
from .protocol import APPROVED_SHA, BASELINES, lock


OUTPUTS = ('metrics.csv', 'paired.csv', 'summary.csv', 'effects.csv', 'fits.csv', 'receipt.json', 'report.md')
EXTRA_COUNTS = ('left_positives', 'right_positives', 'changed', 'same_changed', 'same_swaps')
COUNTS = (*tables.COUNTS, *EXTRA_COUNTS)
# Only score() opens this scope, between its two whole-matrix authentications.
_label_scope = ContextVar('p1_verified_label_scope', default=None)


def _collect(run, plan):
    require(read_json(run / 'config.json') == plan and plan['plan_sha256'] == APPROVED_SHA,
            'runtime plan differs from registered P1 configuration')
    inputs.verify(run, plan)
    frozen = dict(kind='p1-global-freeze', protocol=plan['protocol'], config_sha256=digest(run / 'config.json'),
                  protocol_sha256=digest(run / 'protocol.json'), inputs_sha256=digest(run / 'inputs/inputs.json'),
                  methods=plan['methods'], pairs=list(map(list, combinations(plan['methods'], 2))),
                  A={}, H={}, class_values={}, sources={}, directions={}, applications=[])
    arrays = {}
    for setting, seed in product(plan['settings'], plan['seeds']):
        cfg, source, root = units.verified_source(run, plan, setting, seed)
        classes = source['class_values']
        require(len(classes) == 2 and all(type(x) is int for x in classes) and classes == sorted(set(classes))
                and frozen['class_values'].setdefault(setting, classes) == classes, 'inconsistent P1 binary class mapping')
        frozen['sources'][f'{setting}/P1-seed{seed}'] = digest(root / 'SOURCE.json')
        opts = Settings(**cfg['settings'])
        for domain in plan['targets']:
            _, target = units.deployment_identity(run, plan, setting, seed, domain, source, root)
            out = units.direction_dir(run, setting, seed, domain)
            scores, fit = units.verified_direction(out, target, opts)
            key = f'{setting}/t{domain}'
            a, h = ([int(x) for x in target[k]] for k in ('ids', 'prediction_ids'))
            require(frozen['A'].setdefault(key, a) == a and frozen['H'].setdefault(key, h) == h,
                    'A/H roster changed across seeds')
            unit = {k: target[k] for k in UNIT}
            frozen['directions'][target['fit_id']] = digest(out / 'DIRECTION.json')
            missing = {}
            for method in plan['methods']:
                direct = method in (*BASELINES, 'zero')
                status = 'source_only' if direct else fit['mode_status'][method]
                term = 'structure' if method in ('structural_only', 'v2_global') else method
                solver = '' if direct else fit['diagnostics'][term]['status']
                if status == 'fit_failed':
                    missing[method] = f'{status} ({solver})'
                frozen['applications'].append(dict(unit, protocol=tables.PROTOCOL, method=method,
                    fit_id=target['fit_id'], status=status, solver_status=solver,
                    n_pool=len(a), n_target_fit=0 if direct else len(a), n_predict=len(h)))
            require(set(scores) == set(plan['methods']) - set(missing), 'incorrect published method availability')
            arrays[setting, domain, seed] = scores, missing
    held = [{g for t in plan['targets'] for g in frozen['H'][f'{s}/t{t}']} for s in plan['settings']]
    slots = sum(map(len, frozen['H'].values()))
    frozen.update(units=len(arrays), fits=len(frozen['directions']), setting_heldout_graphs=slots,
                  unique_heldout_graphs=len(set.union(*held)), overlap_heldout_graphs=len(set.intersection(*held)),
                  evaluation_slots=slots * len(plan['seeds']), bootstrap_samples=plan['score_bootstrap_samples'])
    if plan['profile'] == 'formal':
        require((len(frozen['sources']), frozen['units'], frozen['fits'], slots, frozen['unique_heldout_graphs'],
                 frozen['overlap_heldout_graphs'], frozen['evaluation_slots']) == (10,30,30,1952,1683,269,9760),
                'registered formal P1 coverage differs')
    return frozen, arrays


def freeze(run, plan):
    """Publish all fitted source/target identities, rosters, availability and sealed predictions."""
    run = Path(run).resolve()
    with lock(run / '.scoring.lock'):
        frozen, _ = _collect(run, plan)
        path = run / 'FROZEN.json'
        if path.exists():
            require(read_json(path) == frozen, 'global freeze differs from reconstructed P1 matrix')
        else:
            write_json(path, frozen)
        return dict(freeze_sha256=digest(path), units=frozen['units'], evaluation_slots=frozen['evaluation_slots'])


def _authenticated(run, plan, sha):
    path = run / 'FROZEN.json'
    require(isinstance(sha, str) and len(sha) == 64 and digest(path) == sha, 'unrecognized global freeze digest')
    reconstructed, arrays = _collect(run, plan)
    require(read_json(path) == reconstructed and digest(path) == sha, 'global freeze differs from current P1 matrix')
    return reconstructed, arrays


def check_freeze(run, plan, freeze_sha):
    run = Path(run).resolve()
    cached = _label_scope.get()
    if cached is not None and cached[:3] == (run, id(plan), freeze_sha):
        require(digest(run / 'FROZEN.json') == freeze_sha, 'global freeze changed during H label access')
        return cached[3]
    return _authenticated(run, plan, freeze_sha)[0]


def granted_freeze(run, plan, sha):
    """Grant H label access only within an authenticated score transaction."""
    scope = _label_scope.get()
    if scope is None or scope[:3] != (Path(run).resolve(), id(plan), sha):
        raise PermissionError('H labels require an active independent scoring transaction')
    return check_freeze(run, plan, sha)


def _evaluate(plan, frozen, arrays, labels):
    methods, pairs = frozen['methods'], frozen['pairs']
    metrics_rows, paired = [], []
    for (setting, domain, seed), (scores, missing) in arrays.items():
        grant = f'{setting}/t{domain}'
        unit = dict(setting=setting, source=plan['source'], target=domain, seed=seed)
        rows, contrasts = tables.evaluate_direction(unit, frozen['H'][grant], np.asarray(labels[grant]),
            scores, missing, plan['score_bootstrap_samples'], methods=methods, pairs=pairs)
        observed = {r['method']: r for r in rows}
        for row in contrasts:
            counts = dict.fromkeys(EXTRA_COUNTS)
            if row['status'] == 'complete':
                changes = row['same_corrected'] + row['same_harmed']
                counts.update(left_positives=observed[row['left']]['positives'],
                              right_positives=observed[row['right']]['positives'],
                              changed=row['corrected'] + row['harmed'], same_changed=changes, same_swaps=changes // 2)
            row.update(counts)
        metrics_rows.extend(rows)
        paired.extend(contrasts)
    return metrics_rows, paired


def _table_plan(plan):
    return dict(plan, directions_per_seed=len(plan['targets']))


def _verify_tables(stage, plan, frozen):
    measured = tables.verify_tables(stage, _table_plan(plan), frozen, method_names=plan['methods'],
        contrasts=frozen['pairs'], directions=[(plan['source'], t) for t in plan['targets']],
        source_only=(*BASELINES, 'zero'), fit_template='{setting}/P{source}-P{target}/seed{seed}', extra_counts=EXTRA_COUNTS)
    observed = _index(stage / 'metrics.csv', UNIT + tables.METRIC_KEYS)
    for key, row in _index(stage / 'paired.csv', UNIT + tables.PAIR_KEYS).items():
        if row['status'] != 'complete':
            continue
        base = key[:len(UNIT)]
        left, right = (observed[base + (tables.PROTOCOL, row[k])] for k in ('left', 'right'))
        natural = int(row['corrected']) + int(row['harmed'])
        equal = int(row['same_corrected']) + int(row['same_harmed'])
        require(row['left_positives'] == left['positives'] and row['right_positives'] == right['positives']
                and int(row['changed']) == natural and int(row['same_changed']) == equal == 2 * int(row['same_swaps']),
                'positive counts or number of exchanged H graphs differ')
    return measured


def _receipt(sha, frozen):
    return dict(freeze_sha256=sha, grants=frozen['H'], class_values=frozen['class_values'],
                units=frozen['units'], evaluation_slots=frozen['evaluation_slots'], label_reader='inputs.held_labels')


def _members(stage):
    return {name: digest(stage / name) for name in OUTPUTS}


def _publish(run, sha, frozen, plan):
    pending = read_json(run / '.score-commit.json')
    name = pending['staging']
    require(isinstance(name, str) and name.startswith('.p1-score-') and Path(name).name == name
            and pending['freeze_sha256'] == sha, 'invalid pending P1 score publication')
    target = run / 'score'
    stage = target if target.exists() else run / name
    require(pending['members'] == _members(stage) and read_json(stage / 'receipt.json') == _receipt(sha, frozen),
            'staged or published score digest differs')
    measured = _verify_tables(stage, plan, frozen)
    if stage != target:
        stage.rename(target)
    report = run / 'report.md'
    if not report.exists():
        with output_file(report) as tmp:
            tmp.write_bytes((target / 'report.md').read_bytes())
    require(digest(report) == pending['members']['report.md'], 'root report differs from score report')
    seal = dict(freeze_sha256=sha, members={'score/' + k:v for k,v in pending['members'].items()},
                report_sha256=digest(report))
    final = run / 'FINAL.json'
    if final.exists():
        require(read_json(final) == seal, 'final score seal differs')
    else:
        write_json(final, seal)
    return dict(measured, freeze_sha256=sha, final_sha256=digest(final), evaluation_slots=frozen['evaluation_slots'])


def score(run, plan, freeze_sha):
    """Read the six frozen H grants once, score each seed, verify, and publish atomically."""
    from .p1_report import report_text

    run = Path(run).resolve()
    with lock(run / '.scoring.lock'):
        frozen, arrays = _authenticated(run, plan, freeze_sha)
        pending = run / '.score-commit.json'
        if not pending.exists():
            require(not (run / 'score').exists() and not (run / 'FINAL.json').exists(), 'unregistered score output')
            scope = _label_scope.set((run, id(plan), freeze_sha, frozen))
            try:
                labels = {f'{s}/t{t}':inputs.held_labels(run, plan, s, t, freeze_sha)
                          for s,t in product(plan['settings'], plan['targets'])}
            finally:
                _label_scope.reset(scope)
            rows, pairs = _evaluate(plan, frozen, arrays, labels)
            summary = tables.summarize(rows, tables.METRIC_KEYS, tables.METRICS, _table_plan(plan))
            effects = tables.summarize(pairs, tables.PAIR_KEYS, (*tables.DELTA, *COUNTS), _table_plan(plan))
            stage = Path(mkdtemp(dir=run, prefix='.p1-score-'))
            for name, records in zip(OUTPUTS[:5], (rows, pairs, summary, effects, frozen['applications']), strict=True):
                write_csv(stage / name, records)
            _verify_tables(stage, plan, frozen)
            write_json(stage / 'receipt.json', _receipt(freeze_sha, frozen))
            (stage / 'report.md').write_text(report_text(run, plan, frozen, freeze_sha, summary, effects), encoding='utf-8')
            check_freeze(run, plan, freeze_sha)
            write_json(pending, dict(staging=stage.name, freeze_sha256=freeze_sha, members=_members(stage)))
        return _publish(run, freeze_sha, frozen, plan)


def verify(run, plan, freeze_sha=None):
    """Reconstruct the freeze and verify committed score tables; accesses no H labels."""
    run = Path(run).resolve()
    with lock(run / '.scoring.lock'):
        sha = freeze_sha if freeze_sha is not None else digest(run / 'FROZEN.json')
        frozen = check_freeze(run, plan, sha)
        require(all((run / name).is_file() for name in ('FINAL.json', 'report.md', '.score-commit.json')),
                'P1 scores have not been published')
        return _publish(run, sha, frozen, plan)
