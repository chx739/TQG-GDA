"""Freeze the entire S2 matrix, grant target labels independently, score and verify it."""
import argparse
import fcntl
from itertools import product
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from cela.artifacts import digest, output_file, read_json, write_json
from cela.pipeline import Settings
from . import full_inputs, full_protocol, full_run, native_diagnostics
from .full_score_tables import (COUNTS, DELTA, METRICS, METRIC_KEYS, PAIR_KEYS, PAIRS, PROTOCOLS, evaluate_direction,
                                report_text, summarize)
from .full_score_verify import verify_tables
from .score import write_csv
from .warm_score import METHODS, fields, predictions, require


OUTPUTS = ('metrics.csv', 'paired.csv', 'summary.csv', 'effects.csv', 'fits.csv', 'receipt.json', 'report.md')


def role_manifest(cfg):
    path = Path(cfg['data']['manifest'])
    return path, read_json(path)


def unique_ids(ids, context):
    require(isinstance(ids, list) and ids and all(type(i) is int and i >= 0 for i in ids)
            and len(ids) == len(set(ids)), f'invalid graph IDs in {context}')
    return ids


def target_plans(run, config, plan, seal):
    result = {}
    for setting in plan['settings']:
        seen = set()
        for target in plan['domains']:
            ids = unique_ids(full_inputs.target_ids(run, setting, target), f'{setting}/{target}')
            whole = set(ids)
            require(not seen.intersection(whole), 'target domains overlap within setting')
            seen.update(whole)
            folds, membership = {}, {}
            for fold in range(plan['folds']):
                path, manifest = role_manifest(full_inputs.target_config(run, config, setting, target, fold))
                roles = manifest['roles']
                require(set(roles) == {'A', 'H'}, 'incorrect fold roles')
                fit = unique_ids(roles['A'], path)
                held = unique_ids(roles['H'], path)
                require(set(held).isdisjoint(fit) and set(held).union(fit) == whole
                        and set(held).isdisjoint(membership), 'invalid crossfit partition')
                membership.update(dict.fromkeys(held, fold))
                folds[f'fold-{fold}'] = ('crossfit', fold, seal(path), fit, held)
            sizes = [len(v[-1]) for v in folds.values()]
            require(set(membership) == whole and max(sizes)-min(sizes) <= 1, 'incomplete or unbalanced target folds')
            path, manifest = role_manifest(full_inputs.target_config(run, config, setting, target, 'full'))
            require(manifest['roles'] == {'A': ids}, 'invalid whole-target fit pool')
            folds['full'] = ('transductive', None, seal(path), ids, ids)
            result[setting,target] = ids, membership, folds
    return result


def read_direction(run, plan, setting, source, target, seed, registered, source_info, identity, seal):
    ids, membership, folds = registered
    root = full_run.direction_dir(run, setting, source, target, seed)
    ck = read_json(root/'direction.json')
    seal(root/'direction.json')
    fields(ck, identity | dict(kind='s2-full-direction', version=1, target_ids=list(map(str, ids))), str(root))
    require(set(ck['fits']) == set(folds), 'incorrect direction fit roster')
    opts = Settings(**(plan['cela'] | dict(seed=seed)))
    assembled = {p: {} for p in PROTOCOLS}
    statuses, missing, order_hashes = [], {}, {}
    for tag, (protocol, fold, role_sha, a, held) in folds.items():
        fit_dir = root/tag
        fid = f'{setting}/s{source}-t{target}/seed-{seed}/{tag}'
        adaptation = fit_dir/'adaptation.json'
        pred_file = fit_dir/'predictions.json'
        adapt_sha, pred_sha = seal(adaptation), seal(pred_file)
        fields(ck['fits'][tag], dict(fit_id=fid, adaptation_sha256=adapt_sha, predictions_sha256=pred_sha), fid)
        fit, pred = read_json(adaptation), read_json(pred_file)
        shared = identity | dict(fit_id=fid, role_sha256=role_sha, protocol=protocol, fold=fold,
                                 prediction_ids=list(map(str,held)), class_values=source_info['class_values'],
                                 adapt_orders=opts.adapt_orders, inference_orders=opts.inference_orders,
                                 graph_bootstrap_samples=opts.bootstrap_samples)
        shared.update(version=1, ids=list(map(str,a)))
        fields(fit, shared | dict(kind='s2-full-adaptation'), fid)
        modes = full_run.available_modes(fit, opts)
        status = fit['diagnostics']['mode_status']
        require(set(status) == set(METHODS[1:]) and fit['mode_status'] == status
                and set(modes) == {m for m,s in status.items() if s != 'fit_failed'}, f'invalid mode status in {fid}')
        fields(pred, shared | dict(kind='s2-full-predictions', mode_status=status, adaptation_sha256=adapt_sha), fid)
        err = pred['native_zero_max_abs_logp_difference']
        require(type(pred['native_zero_checked']) is int and pred['native_zero_checked'] == len(held)
                and type(err) in (int,float) and 0 <= err <= 1e-10, f'native zero posterior differs in {fid}')
        row_errors = []
        for row in pred['records']:
            fields(row, dict(fit_id=fid, fold=fold, heldout_fold=membership[int(row['id'])]), fid)
            checksum = row['order_sha256']
            require(isinstance(checksum, str) and len(checksum) == 64 and all(c in '0123456789abcdef' for c in checksum)
                    and order_hashes.setdefault(row['id'], checksum) == checksum, f'predict permutations differ in {fid}')
            error = row['native_zero_max_abs_logp_difference']
            require(type(error) in (int, float) and 0 <= error <= 1e-10, 'invalid graph-level native zero check')
            row_errors.append(error)
            # Full protocol uses version 1 and always registers permutation sensitivity.
            native_diagnostics.validate_sensitivity(row, modes, len(shared['class_values']))
        require(row_errors and max(row_errors) == err, 'inconsistent graph-level native zero checks')
        matrices = predictions(pred, held, modes)
        for method in METHODS:
            outcome = 'source_only' if method in ('gin_ce', 'zero') else status[method]
            solver_status = ''
            if method in ('structural_only', 'v2_global'):
                solver_status = fit['diagnostics']['structure']['status']
            elif method in ('prior_only', 'prior_calibrated'):
                solver_status = fit['diagnostics'][method]['status']
            statuses.append(dict(setting=setting, source=source, target=target, seed=seed, protocol=protocol,
                                 fold=fold, fit_id=fid, method=method, status=outcome, solver_status=solver_status,
                                 n_pool=len(a), n_target_fit=0 if outcome == 'source_only' else len(a), n_predict=len(held)))
            if method not in matrices:
                missing.setdefault((protocol, method), []).append(f'{tag} {outcome} ({solver_status})')
            else:
                assembled[protocol].setdefault(method, []).append((held, matrices[method]))
    # Reassemble by original TSBA graph ID before making any paired comparison.
    matrices = {}
    for protocol, method in product(PROTOCOLS, METHODS):
        key = (protocol, method)
        if key in missing:
            continue
        parts = assembled[protocol][method]
        positions = {gid: i for i, gid in enumerate(g for held,_ in parts for g in held)}
        require(len(positions) == sum(len(held) for held,_ in parts) == len(ids)
                and set(positions) == set(ids), 'incomplete paired target roster')
        matrices[key] = np.concatenate([z for _,z in parts])[[positions[i] for i in ids]]
    for method in ('gin_ce', 'zero'):
        left, right = (matrices[p,method] for p in PROTOCOLS)
        require(np.array_equal(left, right),
                f'{method} protocol predictions differ for {root}')
    return matrices, {key:', '.join(tags) for key,tags in missing.items()}, statuses


def collect(run, config, plan):
    full_inputs.verify_inputs(run, config)
    members = {}

    def seal(path):
        path = Path(path)
        require(path.resolve().is_relative_to(run), f'file outside run {path}')
        key = str(path.relative_to(run))
        if key not in members:
            members[key] = digest(path)
        return members[key]

    common = dict(config_sha256=digest(config), protocol_sha256=seal(run/'protocol.json'),
                  inputs_sha256=seal(run/'inputs/inputs.json'))
    registered = target_plans(run, config, plan, seal)
    grants = {f'{s}/t{t}': ids for (s,t),(ids,_,_) in registered.items()}
    directions, statuses, classes = {}, [], {}
    for setting, source, seed in product(plan['settings'], plan['domains'], plan['seeds']):
        src = full_run.verify_source(run, config, setting, source, seed)
        cfg = full_inputs.source_config(run, config, setting, source, seed, source_labels=False)
        path, manifest = role_manifest(cfg)
        roles = manifest['roles']
        train, val = (unique_ids(roles[r], r) for r in ('train', 'val'))
        require(set(train).isdisjoint(val) and set(train+val) == set(registered[setting,source][0]),
                'source training and validation roles must partition the source domain')
        fields(src, dict(train_ids=list(map(str,train)), val_ids=list(map(str,val)), class_values=manifest['class_values']),
               str(path))
        require(len(src['class_values']) == 2 and src['class_values'] == sorted(set(src['class_values'])),
                'invalid source class orientation')
        require(classes.setdefault(setting, src['class_values']) == src['class_values'], 'source class mapping differs')
        base = full_run.source_dir(run, setting, source, seed)
        seal(base/'cela/latest.pt')
        sources = {m:seal(base/m/'source.pt') for m in ('gin_ce','cela')}
        histories = {m:seal(base/m/'history.json') for m in sources}
        source_ident = common | dict(setting=setting, source=source, seed=seed, sources=sources, history_sha256=histories,
                                    source_manifest_sha256=seal(path), train_ids=list(map(str,train)),
                                    val_ids=list(map(str,val)), class_values=src['class_values'])
        fields(src, source_ident, str(base))
        for target in plan['domains']:
            if target == source:
                continue
            spec = plan['settings'][setting]
            ident = source_ident | dict(target=target, dataset=spec['dataset'], split=spec['split'])
            matrices, missing, fit_status = read_direction(run, plan, setting, source, target, seed,
                                                          registered[setting,target], src, ident, seal)
            directions[setting,source,target,seed] = matrices, missing
            statuses.extend(fit_status)
    per_protocol = sum(len(grants[f'{setting}/t{target}']) for setting,_,target,_seed in directions)
    coverage = dict(unique_setting_target_graphs=sum(map(len,grants.values())),
                    evaluation_slots_per_protocol=per_protocol, evaluation_slots_both_protocols=2*per_protocol)
    frozen = common | coverage | dict(kind='s2-full-freeze', version=1, methods=list(METHODS), protocols=list(PROTOCOLS),
                           pairs=[list(p) for p in PAIRS], H=grants, class_values=classes, members=members,
                           units=len(directions), fits=len(statuses)//len(METHODS),
                           bootstrap_samples=plan['score_bootstrap_samples'])
    return frozen, directions, statuses


def evaluate(plan, frozen, directions, labels):
    rows, pairs = [], []
    truth = {}
    for setting, target in product(plan['settings'], plan['domains']):
        grant = f'{setting}/t{target}'
        ids = frozen['H'][grant]
        truth[grant] = np.asarray(labels(setting, target, ids, frozen['class_values'][setting]))
    for (setting, source, target, seed), (scores, missing) in directions.items():
        grant = f'{setting}/t{target}'
        ids = frozen['H'][grant]
        identity = dict(setting=setting, source=source, target=target, seed=seed)
        metrics_rows, pair_rows = evaluate_direction(identity, ids, truth[grant], scores, missing,
                                                      plan['score_bootstrap_samples'])
        rows.extend(metrics_rows)
        pairs.extend(pair_rows)
    require(set(truth) == set(frozen['H']), 'unused or incomplete scoring grant')
    return rows, pairs


COVERAGE = ('unique_setting_target_graphs', 'evaluation_slots_per_protocol', 'evaluation_slots_both_protocols')


def expected_receipt(sha, frozen):
    return dict(freeze_sha256=sha, grants=frozen['H'], units=frozen['units'], fits=frozen['fits'],
                class_values=frozen['class_values'], label_reader='full_inputs.evaluation_reader',
                **{k:frozen[k] for k in COVERAGE})


def verify_members(run, config, frozen):
    require(digest(config) == frozen['config_sha256'], 'configuration changed after freeze')
    full_inputs.verify_inputs(run, config)
    for name, checksum in frozen['members'].items():
        path = run/name
        require(path.resolve().is_relative_to(run) and digest(path) == checksum, f'frozen artifact changed {name}')


def publish(run, sha):
    commit = read_json(run/'.score-commit.json')
    name = commit['staging']
    require(sha == commit['freeze_sha256'] and Path(name).name == name and name.startswith('.full-score-')
            and set(commit['members']) == set(OUTPUTS), 'invalid pending score commit')
    target = run/'score'
    stage = target if target.exists() else run/name
    for name, checksum in commit['members'].items():
        require(digest(stage/name) == checksum, f'staged score changed {name}')
    if stage != target:
        stage.rename(target)
    write_json(run/'FINAL.json', dict(freeze_sha256=sha, members={f'score/{k}':v for k,v in commit['members'].items()}))


def verify_final(run, sha, frozen, plan):
    commit, final = (read_json(run/n) for n in ('.score-commit.json', 'FINAL.json'))
    expected = {f'score/{n}': digest(run/'score'/n) for n in OUTPUTS}
    require(final == dict(freeze_sha256=sha, members=expected) and commit['freeze_sha256'] == sha
            and commit['members'] == {n:expected[f'score/{n}'] for n in OUTPUTS}, 'score output changed')
    require(read_json(run/'score/receipt.json') == expected_receipt(sha, frozen), 'target authorization receipt changed')
    if (run/'report.md').exists():
        require(digest(run/'report.md') == expected['score/report.md'], 'published report changed')
    observed = verify_tables(run/'score', plan, frozen)
    return dict(**observed,
                **{k:frozen[k] for k in COVERAGE}, freeze_sha256=sha, final_sha256=digest(run/'FINAL.json'))


def execute(phase, run, config, freeze_sha=None):
    run, config = Path(run).resolve(), Path(config).resolve()
    require(phase in ('freeze','score','verify','report'), 'unknown score phase')
    require(phase != 'score' or bool(freeze_sha), 'score requires an explicit freeze digest')
    with (run/'.full-score.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = full_protocol.check(run, config)
        freeze = run/'FROZEN.json'
        if phase == 'freeze' and not freeze.exists():
            frozen, _, _statuses = collect(run, config, plan)
            verify_members(run, config, frozen)
            write_json(freeze, frozen)
            return digest(freeze)
        sha = digest(freeze)
        require(freeze_sha is None or freeze_sha == sha, 'unrecognized freeze digest')
        frozen = read_json(freeze)
        if phase == 'score' and not (run/'FINAL.json').exists() and not (run/'.score-commit.json').exists():
            require(not (run/'score').exists(), 'uncommitted score directory')
            with full_inputs.evaluation_reader(run, config, sha) as (labels, directions, statuses):
                rows, pairs = evaluate(plan, frozen, directions, labels)
            summary = summarize(rows, METRIC_KEYS, METRICS, plan)
            effects = summarize(pairs, PAIR_KEYS, (*DELTA, *COUNTS), plan)
            stage = Path(mkdtemp(dir=run, prefix='.full-score-'))
            for name, records in zip(OUTPUTS[:5], (rows, pairs, summary, effects, statuses), strict=True):
                write_csv(stage/name, records)
            verify_tables(stage, plan, frozen)
            write_json(stage/'receipt.json', expected_receipt(sha, frozen))
            (stage/'report.md').write_text(report_text(plan, summary, effects, statuses, sha, frozen), encoding='utf-8')
            verify_members(run, config, frozen)
            require(digest(freeze) == sha, 'freeze changed during scoring')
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
    parser.add_argument('--phase', required=True, choices=('freeze','score','verify','report'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--freeze-sha256')
    args = parser.parse_args()
    print(args.phase.upper(), execute(args.phase, args.run, args.config, args.freeze_sha256), flush=True)


if __name__ == '__main__':
    main()
