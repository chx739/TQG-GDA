"""Freeze every fixed A/H prediction before independently scoring the registered H grants."""
import argparse
import fcntl
from itertools import product
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from cela.artifacts import digest, output_file, read_json, write_json
from cela.pipeline import Settings
from . import fixed_inputs, fixed_protocol, fixed_run, native_diagnostics
from .fixed_score_tables import (COUNTS, DELTA, METHODS, METRICS, METRIC_KEYS, PAIRS, PAIR_KEYS, PROTOCOL,
                                 evaluate_direction, report_text, summarize, verify_tables)
from .full_score import OUTPUTS, role_manifest, unique_ids
from .score import write_csv
from .warm_score import fields, predictions, require


def target_roles(run, config, plan, seal):
    pools = {}
    for setting in plan['settings']:
        path = run/'inputs'/setting/'domains.json'
        seal(path)
        domains, seen = read_json(path), set()
        require(set(domains) == set(map(str, plan['domains'])), 'incorrect original domain roster')
        for target in plan['domains']:
            ids = unique_ids(domains[str(target)], f'{setting}/M{target}')
            require(not seen.intersection(ids), 'overlapping original target domains')
            seen.update(ids)
            manifest, record = role_manifest(fixed_inputs.target_config(run, config, setting, target))
            roles = record['roles']
            require(roles.keys() == {'A', 'H'}, 'fixed target requires exactly A and H')
            a, h = (unique_ids(roles[k], manifest) for k in ('A', 'H'))
            require(set(a).isdisjoint(h) and set(a+h) == set(ids)
                    and h == fixed_inputs.target_ids(run, setting, target), 'fixed roles differ from original target')
            pools[setting, target] = a, h, seal(manifest)
    return pools


def read_direction(root, identity, a, h, role_sha, opts, seal, order_hashes):
    unit = {k:identity[k] for k in ('setting', 'source', 'target', 'seed')}
    fit_id = '{setting}/s{source}-t{target}/seed-{seed}/fixed'.format(**unit)
    shared = dict(identity, fit_id=fit_id, version=1, protocol=PROTOCOL, role_sha256=role_sha,
                  ids=list(map(str, a)), prediction_ids=list(map(str, h)), adapt_orders=opts.adapt_orders,
                  inference_orders=opts.inference_orders, graph_bootstrap_samples=opts.bootstrap_samples)
    adapt_hash = seal(root/'adaptation.json')
    pred_hash = seal(root/'predictions.json')
    seal(root/'direction.json')
    seal(root/'adaptation-freeze.json')
    require(read_json(root/'adaptation-freeze.json') == dict(kind='s2-fixed-fit-freeze', version=1,
            fit_id=fit_id, role_sha256=role_sha, adaptation_sha256=adapt_hash), 'fixed adaptation freeze differs')
    fields(read_json(root/'direction.json'), shared | dict(kind='s2-fixed-direction',
           adaptation_sha256=adapt_hash, predictions_sha256=pred_hash), fit_id)
    fit, pred = (read_json(root/file) for file in ('adaptation.json', 'predictions.json'))
    fields(fit, shared | dict(kind='s2-fixed-adaptation'), fit_id)
    # Authenticates fitted parameters, failed/available modes, and all A bootstrap outcomes.
    modes = fixed_run.available_modes(fit, opts)
    mode_status = fit['diagnostics']['mode_status']
    require(mode_status.keys() == set(METHODS[1:]) and fit['mode_status'] == mode_status
            and set(modes) == {m for m, status in mode_status.items() if status != 'fit_failed'},
            'inconsistent fitted modes')
    fields(pred, shared | dict(kind='s2-fixed-predictions', adaptation_sha256=adapt_hash, mode_status=mode_status), fit_id)
    scores = predictions(pred, h, modes)
    errors = []
    for row in pred['records']:
        fields(row, dict(fit_id=fit_id), fit_id)
        native_diagnostics.validate_sensitivity(row, modes, len(identity['class_values']))
        error = row['native_zero_max_abs_logp_difference']
        require(type(error) in (int, float) and 0 <= error <= 1e-10, 'native zero prediction differs')
        errors.append(error)
        key = unit['setting'], unit['target'], unit['seed'], row['id']
        sha = row['order_sha256']
        require(isinstance(sha, str) and len(sha) == 64 and all(ch in '0123456789abcdef' for ch in sha)
                and order_hashes.setdefault(key, sha) == sha, 'incorrect H permutation digest')
    require(type(pred['native_zero_checked']) is int and pred['native_zero_checked'] == len(h)
            and pred['native_zero_max_abs_logp_difference'] == max(errors), 'incomplete native zero checks')

    missing, statuses = {}, []
    for method in METHODS:
        direct = method in ('gin_ce', 'zero')
        outcome = 'source_only' if direct else mode_status[method]
        solver = ''
        if not direct:
            group = 'structure' if method in ('structural_only', 'v2_global') else method
            solver = fit['diagnostics'][group]['status']
        if outcome == 'fit_failed':
            missing[method] = f'{outcome} ({solver})'
        statuses.append(dict(unit, protocol=PROTOCOL, fit_id=fit_id, method=method, status=outcome,
                             solver_status=solver, n_pool=len(a), n_target_fit=0 if direct else len(a), n_predict=len(h)))
    return (scores, missing), statuses


def collect(run, config, plan):
    """Reconstruct the complete matrix using source evidence, A fits and label-free H predictions."""
    run = Path(run).resolve()
    fixed_inputs.verify_inputs(run, config)
    members = {}

    def seal(path):
        path = Path(path)
        require(path.resolve(strict=True).is_relative_to(run), f'file outside run {path}')
        name = str(path.relative_to(run))
        if name not in members:
            members[name] = digest(path)
        return members[name]

    common = dict(config_sha256=digest(config), protocol_sha256=seal(run/'protocol.json'),
                  inputs_sha256=seal(run/'inputs/inputs.json'))
    pools = target_roles(run, config, plan, seal)
    directions, statuses, classes, order_hashes = {}, [], {}, {}
    for setting, source, seed in product(plan['settings'], plan['domains'], plan['seeds']):
        src = fixed_run.verify_source(run, config, setting, source, seed)
        cfg = fixed_inputs.source_config(run, config, setting, source, seed, source_labels=False)
        path, record = role_manifest(cfg)
        roles = record['roles']
        require(roles.keys() == {'train', 'val'}, 'incorrect source role roster')
        train, val = (unique_ids(roles[k], path) for k in ('train', 'val'))
        a, h, _ = pools[setting, source]
        require(set(train).isdisjoint(val) and set(train+val) == set(a+h), 'incorrect source train/val partition')
        values = record['class_values']
        require(len(values) == 2 and all(type(i) is int for i in values) and values == sorted(set(values))
                and classes.setdefault(setting, values) == values, 'incorrect source class orientation')
        base = fixed_run.source_dir(run, setting, source, seed)
        sources = {method:seal(base/method/'source.pt') for method in ('gin_ce', 'cela')}
        histories = {method:seal(base/method/'history.json') for method in sources}
        seal(base/'cela/latest.pt')
        ident = dict(common, setting=setting, source=source, seed=seed, source_manifest_sha256=seal(path),
                     train_ids=list(map(str, train)), val_ids=list(map(str, val)), class_values=values,
                     sources=sources, history_sha256=histories, lineage_sha256=seal(base/'lineage.json'))
        fields(src, ident, str(base))
        opts = Settings(**(plan['cela'] | dict(seed=seed)))
        spec = plan['settings'][setting]
        for target in plan['domains']:
            if target == source:
                continue
            unit = setting, source, target, seed
            root = fixed_run.direction_dir(run, *unit)
            identity = dict(ident, dataset=spec['dataset'], split=spec['split'], target=target)
            directions[unit], application = read_direction(root, identity, *pools[setting, target], opts, seal, order_hashes)
            statuses.extend(application)
    expected = len(plan['settings'])*len(plan['domains'])*(len(plan['domains'])-1)*len(plan['seeds'])
    require(len(directions) == expected and len(statuses) == expected*len(METHODS), 'incomplete fixed A/H matrix')
    grants = {f'{setting}/t{t}':h for (setting, t), (_, h, _) in pools.items()}
    fits = {f'{setting}/t{t}':a for (setting, t), (a, _, _) in pools.items()}
    frozen = dict(common, kind='s2-fixed-freeze', version=1, protocol=plan['protocol'], methods=list(METHODS),
                  pairs=[list(pair) for pair in PAIRS], H=grants, A=fits, class_values=classes, members=members,
                  units=expected, fits=expected, applications=statuses, bootstrap_samples=plan['score_bootstrap_samples'],
                  unique_heldout_graphs=len({(plan['settings'][s]['dataset'], gid) for (s, _), (_, ids, _) in pools.items() for gid in ids}),
                  setting_heldout_graphs=sum(map(len, grants.values())),
                  evaluation_slots=sum(len(pools[s,t][1]) for s,_,t,_seed in directions))
    return frozen, directions, statuses


def evaluate(plan, frozen, directions, labels):
    truth = {}
    for setting, target in product(plan['settings'], plan['domains']):
        ids = frozen['H'][f'{setting}/t{target}']
        truth[setting, target] = np.asarray(labels(setting, target, ids, frozen['class_values'][setting]))
    rows, pairs = [], []
    for (setting, src, target, seed), (scores, missing) in directions.items():
        identity = dict(setting=setting, source=src, target=target, seed=seed)
        measurements, contrasts = evaluate_direction(identity, frozen['H'][f'{setting}/t{target}'],
            truth[setting, target], scores, missing, plan['score_bootstrap_samples'])
        rows.extend(measurements)
        pairs.extend(contrasts)
    return rows, pairs


def expected_receipt(sha, frozen):
    return dict(freeze_sha256=sha, grants=frozen['H'], class_values=frozen['class_values'], units=frozen['units'],
                unique_heldout_graphs=frozen['unique_heldout_graphs'], setting_heldout_graphs=frozen['setting_heldout_graphs'],
                evaluation_slots=frozen['evaluation_slots'],
                label_reader='fixed_inputs.evaluation_reader')


def verify_members(run, config, frozen):
    require(digest(config) == frozen['config_sha256'], 'configuration changed after freeze')
    fixed_inputs.verify_inputs(run, config)
    for name, checksum in frozen['members'].items():
        path = run/name
        require(path.resolve(strict=True).is_relative_to(run) and digest(path) == checksum, f'frozen artifact changed {name}')


def publish(run, sha):
    commit = read_json(run/'.score-commit.json')
    name = commit['staging']
    require(sha == commit['freeze_sha256'] and Path(name).name == name and name.startswith('.fixed-score-')
            and set(commit['members']) == set(OUTPUTS), 'invalid pending score commit')
    target = run/'score'
    stage = target if target.exists() else run/name
    for file, checksum in commit['members'].items():
        require(digest(stage/file) == checksum, f'staged score changed {file}')
    if stage != target:
        stage.rename(target)
    write_json(run/'FINAL.json', dict(freeze_sha256=sha, members={f'score/{k}':v for k,v in commit['members'].items()}))


def verify_final(run, sha, frozen, plan):
    final, commit = read_json(run/'FINAL.json'), read_json(run/'.score-commit.json')
    expected = {n:digest(run/'score'/n) for n in OUTPUTS}
    require(final == dict(freeze_sha256=sha, members={f'score/{n}':v for n,v in expected.items()})
            and commit['freeze_sha256'] == sha and commit['members'] == expected, 'score output changed')
    require(read_json(run/'score/receipt.json') == expected_receipt(sha, frozen), 'H authorization receipt changed')
    if (run/'report.md').exists():
        require(digest(run/'report.md') == expected['report.md'], 'published report changed')
    return dict(verify_tables(run/'score', plan, frozen), evaluation_slots=frozen['evaluation_slots'],
                unique_heldout_graphs=frozen['unique_heldout_graphs'], setting_heldout_graphs=frozen['setting_heldout_graphs'],
                freeze_sha256=sha, final_sha256=digest(run/'FINAL.json'))


def execute(phase, run, config, freeze_sha=None):
    run, config = Path(run).resolve(), Path(config).resolve()
    require(phase in ('freeze', 'score', 'verify', 'report'), 'unknown score phase')
    require(phase != 'score' or bool(freeze_sha), 'score requires an explicit freeze digest')
    with (run/'.fixed-score.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = fixed_protocol.check(run, config)
        freeze = run/'FROZEN.json'
        if phase == 'freeze' and not freeze.exists():
            frozen, _, _ = collect(run, config, plan)
            verify_members(run, config, frozen)
            write_json(freeze, frozen)
            return digest(freeze)
        sha = digest(freeze)
        require(freeze_sha is None or freeze_sha == sha, 'unrecognized freeze digest')
        frozen = read_json(freeze)
        if phase == 'score' and not (run/'FINAL.json').exists() and not (run/'.score-commit.json').exists():
            require(not (run/'score').exists(), 'uncommitted score directory')
            with fixed_inputs.evaluation_reader(run, config, sha) as (labels, directions, statuses):
                rows, pairs = evaluate(plan, frozen, directions, labels)
            summary = summarize(rows, METRIC_KEYS, METRICS, plan)
            effects = summarize(pairs, PAIR_KEYS, (*DELTA, *COUNTS), plan)
            stage = Path(mkdtemp(dir=run, prefix='.fixed-score-'))
            for name, records in zip(OUTPUTS[:5], (rows, pairs, summary, effects, statuses), strict=True):
                write_csv(stage/name, records)
            verify_tables(stage, plan, frozen)
            write_json(stage/'receipt.json', expected_receipt(sha, frozen))
            (stage/'report.md').write_text(report_text(plan, frozen, sha, summary, effects), encoding='utf-8')
            verify_members(run, config, frozen)
            require(digest(freeze) == sha, 'freeze changed while scoring')
            write_json(run/'.score-commit.json', dict(staging=stage.name, freeze_sha256=sha,
                       members={n:digest(stage/n) for n in OUTPUTS}))
        else:
            verify_members(run, config, frozen)
        if phase == 'freeze':
            return sha
        if phase == 'score' and not (run/'FINAL.json').exists():
            publish(run, sha)
        result = verify_final(run, sha, frozen, plan)
        if phase == 'report' and not (run/'report.md').exists():
            with output_file(run/'report.md') as tmp:
                tmp.write_bytes((run/'score/report.md').read_bytes())
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=('freeze', 'score', 'verify', 'report'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--freeze-sha256')
    args = parser.parse_args()
    print(args.phase.upper(), execute(args.phase, args.run, args.config, args.freeze_sha256), flush=True)


if __name__ == '__main__':
    main()
