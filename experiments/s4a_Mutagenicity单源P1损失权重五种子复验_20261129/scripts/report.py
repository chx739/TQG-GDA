"""Freeze the source decision, then summarize the registered unlabelled A cells."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import sys
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from experiments.s4a_Mutagenicity单源P1损失权重五种子复验_20261129.scripts import protocol
else:
    from . import protocol

from cela.artifacts import digest, output_file, read_json


BASE = 'cela_lambda1'
GINE = 'gine_meanmax'
WL = 'wl_svm'
PREFERENCE = ('cela_lambda01', 'cela_lambda0')
CLASS_METRICS = ('accuracy', 'balanced_accuracy', 'auroc', 'classification_nll')
STRUCT_METRICS = ('edge_nll_per_graph', 'token_nll_per_graph', 'edge_nll_per_step', 'token_nll_per_step')
SOURCE_METRICS = CLASS_METRICS + STRUCT_METRICS
FIT_METRICS = ('L', 'effective_dimension', 'eta_l2', 'conditional_nll_zero', 'conditional_nll_fitted',
               'nll_reduction_nat_per_graph', 'valid_bootstraps')
GRADIENTS = ('b_l2', 'abs_cos_b_eta')
STATISTICS = ('mean', 'median', 'valid_count', 'total_count')
A_METRICS = FIT_METRICS + tuple(f'{name}_{stat}' for name in GRADIENTS for stat in STATISTICS)
NAMES = {'cela_lambda0': 'λg=0', 'cela_lambda01': 'λg=0.1', BASE: 'λg=1', GINE: 'GINE-meanmax', WL: 'WL-SVM',
         'mutagenicity_node': '节点数', 'mutagenicity_edge': '边数', 'five': '五种子', 'four': '3406–3409'}


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, lo=None, hi=None):
    return (type(value) in (float, int) and math.isfinite(value)
            and (lo is None or lo <= value) and (hi is None or value <= hi))


def _int(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def _sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _close(x, y):
    return math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-8)


def _diff(x, y):
    return None if x is None or y is None else x - y


def _csv(rows, fields=None):
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=fields or list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def _json(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n'


def _hashes(files):
    return {name: hashlib.sha256(data.encode('utf-8')).hexdigest() for name, data in files.items()}


def _persist(run, files, *, check_only):
    for name, value in files.items():
        path = run / name
        data = value.encode('utf-8')
        if not check_only and not path.exists():
            try:
                with output_file(path) as tmp:
                    tmp.write_bytes(data)
            except FileExistsError:
                pass  # A concurrent writer may have published identical bytes.
        _check(path.is_file() and path.read_bytes() == data, f'Missing or changed report artifact: {path}')


def _cohorts(plan):
    return {'five': plan['design']['seeds'], 'four': plan['design']['replication_subset']}


def _summary(cohort, seeds, values, prefix, metric):
    valid = [x for x in values if x is not None]
    return {**prefix, 'cohort': cohort, 'metric': metric, 'seeds_valid': len(valid), 'seeds_total': len(seeds),
            'mean': statistics.mean(valid) if valid else None,
            'sample_sd': statistics.stdev(valid) if len(valid) > 1 else None,
            **{f'seed{s}': x for s, x in zip(seeds, values, strict=True)}}


def _summaries(plan, records, group_fields, metrics):
    groups = {}
    for row in records:
        key = tuple(row[field] for field in group_fields)
        groups.setdefault(key, {})[row['seed']] = row
    result = []
    for key, group in groups.items():
        prefix = dict(zip(group_fields, key, strict=True))
        for cohort, seeds in _cohorts(plan).items():
            for metric in metrics:
                result.append(_summary(cohort, seeds, [group[seed][metric] for seed in seeds], prefix, metric))
    return result


def _source_rows(run, plan):
    design = plan['design']
    reg_sha = digest(run / 'registration.json')
    expected_train, expected_val = design['source_train'], design['source_validation']
    structures = set(plan['source_validation']['structure_methods'])
    receipts, rows, records = {}, [], {}
    for setting in design['settings']:
        for seed in design['seeds']:
            identity, edge_count, order_records = None, None, None
            for arm in plan['arms']:
                method = arm['id']
                path = protocol.source_dir(run, setting, seed, method) / 'receipt.json'
                row = read_json(path)
                place = str(path.relative_to(run))
                receipts[place] = digest(path)
                records[(setting, seed, method)] = row
                origin = 'new' if seed in arm['new_seeds'] else ('s3' if method == 'cela_lambda0' else 's2')
                _check((row['setting'], row['seed'], row['arm'], row['origin']) == (setting, seed, method, origin)
                       and row['role'] == 'source_validation' and row['registration_sha256'] == reg_sha
                       and _sha(row['checkpoint_sha256']),
                       f'Incorrect source receipt identity or origin: {place}')
                ids = row['source_identity']
                train, val = ids['train_ids'], ids['val_ids']
                _check((ids['setting'], ids['seed'], ids['source']) == (setting, seed, design['source_domain'])
                       and len(train) == len(set(train)) == expected_train and len(val) == len(set(val)) == expected_val
                       and set(train).isdisjoint(val) and (identity is None or ids == identity),
                       f'Source membership or identity mismatch: {place}')
                identity = ids
                cl = {k: row['classification'][k] for k in CLASS_METRICS}
                _check(all(_number(cl[k], 0, 1) for k in CLASS_METRICS[:3]) and _number(cl['classification_nll'], 0),
                       f'Invalid classification metric: {place}')
                struct = row['structure']
                sm = dict.fromkeys(STRUCT_METRICS)
                if method in structures:
                    _check(isinstance(struct, dict) and struct['graph_count'] == expected_val
                           and row['validation_orders'] == {'phase': 'validation', 'count': plan['source_validation']['orders']},
                           f'Incorrect source replay coverage: {place}')
                    edges = struct['edge_count']
                    _check(type(edges) is int and edges >= 0 and edge_count in (None, edges),
                           f'Inconsistent edge count: {place}')
                    edge_count = edges
                    replay = row['graphs']
                    _check([g['id'] for g in replay] == val and all(_sha(g['order_sha256']) and
                           type(g['edges']) is int and g['edges'] >= 0 for g in replay)
                           and sum(g['edges'] for g in replay) == edges, f'Incorrect source replay roster: {place}')
                    orders = [(g['edges'], g['order_sha256']) for g in replay]
                    _check(order_records is None or orders == order_records, f'Source replay orders differ: {place}')
                    order_records = orders
                    for name in ('edge_nll', 'token_nll'):
                        _check(all(_number(g[name], -1e-10) for g in replay)
                               and _close(struct[name + '_per_graph'], statistics.mean(g[name] for g in replay)),
                               f'Inconsistent graph-level source replay: {place}')
                    sm = {k: struct[k] for k in STRUCT_METRICS}
                    for graph_key, step_key in zip(STRUCT_METRICS[:2], STRUCT_METRICS[2:], strict=True):
                        val_graph, val_step = sm[graph_key], sm[step_key]
                        _check(_number(val_graph, 0) and
                               ((_number(val_step, 0) and edges > 0 and _close(val_graph * expected_val / edges, val_step))
                                or (edges == 0 and val_step is None and val_graph == 0)),
                               f'Inconsistent source structure NLL units: {place}')
                    _check(sm['edge_nll_per_graph'] + 1e-7 >= sm['token_nll_per_graph'],
                           f'Edge versus token NLL mismatch: {place}')
                else:
                    _check(struct is None, f'Unexpected structure result: {place}')
                rows.append(dict(setting=setting, seed=seed, arm=method, origin=origin,
                                 validation_graphs=expected_val, validation_edges=struct['edge_count'] if struct else None,
                                 **cl, **sm))
    index = {(r['setting'], r['seed'], r['arm']): r for r in rows}
    for r in rows:
        unit = (r['setting'], r['seed'])
        ref = index[(*unit, BASE)]
        for metric in SOURCE_METRICS:
            r['delta_vs_lambda1_' + metric] = _diff(r[metric], ref[metric])
        for baseline in (GINE, WL):
            r['accuracy_delta_pp_vs_' + baseline] = 100 * (r['accuracy'] - index[(*unit, baseline)]['accuracy'])
    return receipts, records, rows


def _screen(plan, summary):
    means = {(r['setting'], r['cohort'], r['arm'], r['metric']): r['mean'] for r in summary}
    # Natural-argmax accuracy is a rational count. Distinct arrangements of an equal
    # correct total can produce adjacent floating-point means across the same seeds.
    n = plan['design']['source_validation']
    exact_accuracy = {}
    for r in summary:
        if r['metric'] == 'accuracy':
            seeds = _cohorts(plan)[r['cohort']]
            observed = [r[f'seed{seed}'] for seed in seeds]
            counts = [round(x * n) for x in observed]
            _check(all(math.isclose(x, k / n, rel_tol=0, abs_tol=1e-12) for x, k in zip(observed, counts, strict=True)),
                   'Source accuracy is inconsistent with an integer count on the registered validation roster')
            exact_accuracy[r['setting'], r['cohort'], r['arm']] = Fraction(sum(counts), n * len(seeds))
    limits = plan['decision']['descriptive_margins_pending_review']
    gine_margin = Fraction(str(limits['accuracy_min_delta_pp_vs_gine_meanmax'])) / 100
    base_margin = Fraction(str(limits['accuracy_min_delta_pp_vs_lambda1'])) / 100
    screens, choices, common = [], {}, {}
    for cohort in _cohorts(plan):
        chosen = {}
        for setting in plan['design']['settings']:
            def metric(arm, name):
                return means[setting, cohort, arm, name]
            quals = []
            base_acc = exact_accuracy[setting, cohort, BASE]
            gine_acc = exact_accuracy[setting, cohort, GINE]
            wl_acc = exact_accuracy[setting, cohort, WL]
            base_token = metric(BASE, 'token_nll_per_graph')
            for arm in PREFERENCE:
                acc, token = exact_accuracy[setting, cohort, arm], metric(arm, 'token_nll_per_graph')
                gates = dict(meets_gine=acc - gine_acc >= gine_margin, meets_lambda1=acc - base_acc >= base_margin,
                             meets_token=token <= base_token * limits['max_group_token_nll_ratio_to_lambda1'])
                eligible = all(gates.values())
                if eligible:
                    quals.append(arm)
                screens.append(dict(setting=setting, cohort=cohort, arm=arm, accuracy=float(acc),
                                    accuracy_delta_pp_vs_gine=float(100 * (acc-gine_acc)),
                                    accuracy_delta_pp_vs_lambda1=float(100 * (acc-base_acc)),
                                    accuracy_delta_pp_vs_wl=float(100 * (acc-wl_acc)),
                                    token_nll_per_graph=token, lambda1_token_nll_per_graph=base_token,
                                    token_ratio_vs_lambda1=token/base_token if base_token else None,
                                    edge_nll_delta_vs_lambda1=metric(arm, 'edge_nll_per_graph')-metric(BASE, 'edge_nll_per_graph'),
                                    **gates, eligible=eligible))
            chosen[setting] = quals[0] if quals else BASE
        choices[cohort] = chosen
        sels = set(chosen.values())
        common[cohort] = next(iter(sels)) if len(sels) == 1 and BASE not in sels else None
    sensitivity = {s: choices['five'][s] != choices['four'][s] for s in plan['design']['settings']}
    eligibility = {(r['cohort'], r['setting'], r['arm']): r['eligible'] for r in screens}
    for r in screens:
        s, a = r['setting'], r['arm']
        r['eligibility_seed_sensitive'] = eligibility['five', s, a] != eligibility['four', s, a]
    return screens, dict(selected=choices, common_candidate=common, seed_sensitive=sensitivity, margins=limits)


def _source_stage(run, plan, check_only):
    receipts, records, rows = _source_rows(run, plan)
    metrics = SOURCE_METRICS + tuple('delta_vs_lambda1_' + k for k in SOURCE_METRICS) + (
        'accuracy_delta_pp_vs_' + GINE, 'accuracy_delta_pp_vs_' + WL)
    summary = _summaries(plan, rows, ('setting', 'arm'), metrics)
    screens, decision = _screen(plan, summary)
    files = {'source-cells.csv': _csv(rows), 'source-summary.csv': _csv(summary), 'source-screen.csv': _csv(screens)}
    result = dict(protocol=plan['protocol'], registration_sha256=digest(run/'registration.json'), receipts=receipts,
                  tables=_hashes(files), **decision)
    files['source-decision.json'] = _json(result)
    _persist(run, files, check_only=check_only)
    return result, records, summary


def seal_sources(run):
    return _source_stage(Path(run), protocol.plan(), False)[0]


def _graphs(graphs, gradients, eta_norm, count, place):
    _check(isinstance(graphs, list) and len(graphs) == count, f'A graph count mismatch: {place}')
    ids, orders = [], []
    for row in graphs:
        gid, order = row['graph_id'], row['order_digest']
        norm, cosine = row['b_l2'], row['abs_cos_b_eta']
        _check(isinstance(gid, str) and gid.isdecimal() and _sha(order) and _number(norm, 0),
               f'Invalid graph identity, order or gradient: {place}')
        if eta_norm is None or eta_norm == 0 or norm == 0:
            _check(cosine is None, f'Undefined cosine must be null: {place}')
        else:
            _check(_number(cosine, 0, 1 + 1e-10), f'Invalid absolute cosine: {place}')
        ids.append(gid)
        orders.append(order)
    _check(len(set(ids)) == count, f'Duplicate A graph ID: {place}')
    flat = {}
    for name in GRADIENTS:
        values = [r[name] for r in graphs if r[name] is not None]
        stats = gradients[name]
        expected = {'mean': statistics.mean(values) if values else None,
                    'median': statistics.median(values) if values else None,
                    'valid_count': len(values), 'total_count': count}
        for k, value in expected.items():
            got = stats[k]
            if k in ('valid_count', 'total_count'):
                valid = type(got) is int and got == value
            elif value is None:
                valid = got is None
            else:
                valid = _number(got) and _close(value, got)
            _check(valid, f'Inconsistent graph summary {name}/{k}: {place}')
            flat[name + '_' + k] = got
    return tuple(ids), tuple(orders), flat


def _fit_metrics(row, plan, place):
    success = row['success']
    _check(type(success) is bool and isinstance(row['fit_status'], str) and row['fit_status'],
           f'Invalid solver status: {place}')
    m = {k: row['metrics'][k] for k in FIT_METRICS}
    tokens = plan['training']['tokens']
    samples = plan['A_structure']['graph_bootstrap_replicates_per_fit']
    _check(_int(m['L'], 1, tokens) and _int(m['effective_dimension'], 0, tokens-1)
           and m['effective_dimension'] == tokens - m['L'] and _number(m['conditional_nll_zero'], 0)
           and _int(m['valid_bootstraps'], 0, samples) and row['bootstrap_replicates'] == samples
           and row['gradient_orders'] == plan['A_classification_gradient']['orders']
           and row['fit_orders'] == plan['A_structure']['orders'], f'Invalid fit coverage or components: {place}')
    fitted = ('eta_l2', 'conditional_nll_fitted', 'nll_reduction_nat_per_graph')
    if success:
        _check(_number(m['eta_l2'], 0) and _number(m['conditional_nll_fitted'], 0)
               and _number(m['nll_reduction_nat_per_graph'])
               and _close(m['conditional_nll_zero'] - m['conditional_nll_fitted'], m['nll_reduction_nat_per_graph']),
               f'Inconsistent NLL reduction or parameter norm: {place}')
    else:
        _check(all(m[k] is None for k in fitted), f'Failed fit supplied fitted metrics: {place}')
    return m


def _target_rows(run, plan, source, records):
    design = plan['design']
    seal = digest(run / 'source-decision.json')
    inputs, rows, rosters, replay = {}, [], {}, {}
    for setting in design['settings']:
        for target in design['target_domains']:
            manifest = run / 'inputs' / setting / f'P{target}' / 'manifest.json'
            a_manifest_sha = digest(manifest)
            roles = read_json(manifest)['roles']
            _check(set(roles) == {'A'}, f'Invalid derived A-only manifest: {manifest}')
            roster = tuple(map(str, roles['A']))
            for seed in design['seeds']:
                for arm in plan['source_validation']['structure_methods']:
                    root = protocol.target_dir(run, setting, seed, arm, target)
                    path = root / 'receipt.json'
                    place = str(path.relative_to(run))
                    row = read_json(path)
                    source_path = protocol.source_dir(run, setting, seed, arm) / 'receipt.json'
                    srow = records[(setting, seed, arm)]
                    fit_origin = 's2' if arm == BASE else 'new'
                    _check((row['setting'], row['seed'], row['arm'], row['target']) == (setting, seed, arm, target)
                           and row['source_decision_sha256'] == seal
                           and row['source_receipt_sha256'] == source['receipts'][str(source_path.relative_to(run))]
                           and row['checkpoint_sha256'] == srow['checkpoint_sha256'] and row['fit_origin'] == fit_origin
                           and row['a_manifest_sha256'] == a_manifest_sha, f'Incorrect A source, target or origin: {place}')
                    inputs[place] = digest(path)
                    for name, field in [('fit.json', 'fit_sha256'), ('graphs.json', 'graphs_sha256'),
                                        ('fit-checkpoint/seal.json', 'fit_checkpoint_sha256')]:
                        _check(row[field] == digest(root/name), f'Incorrect {name} checksum: {place}')
                    fit_identity_keys = ('setting', 'seed', 'arm', 'target', 'fit_origin', 'source_decision_sha256',
                                         'source_receipt_sha256', 'checkpoint_sha256', 'a_manifest_sha256',
                                         'bootstrap_replicates', 'gradient_orders', 'fit_orders')
                    fit_identity = {k: row[k] for k in fit_identity_keys}
                    fit_seal = read_json(root/'fit-checkpoint/seal.json')
                    _check(fit_seal == dict(identity=fit_identity, fit_sha256=row['fit_sha256'])
                           and not (root/'fit-checkpoint/pending.json').exists(),
                           f'Fit checkpoint identity or payload differs from its seal: {place}')
                    fit = read_json(root/'fit.json')
                    _check(all(fit[k] == row[k] for k in (*fit_identity_keys, 'success', 'fit_status', 'metrics')),
                           f'Fit and A receipt disagree: {place}')
                    metrics = _fit_metrics(row, plan, place)
                    count = design['A_graphs_per_setting_target'][str(target)]
                    ids, orders, flat = _graphs(read_json(root/'graphs.json'), row['gradients'], metrics['eta_l2'], count, place)
                    membership = srow['source_identity']
                    _check(set(ids).isdisjoint(membership['train_ids']) and set(ids).isdisjoint(membership['val_ids'])
                           and ids == roster and rosters.setdefault((setting, target), ids) == ids,
                           f'Incorrect ordered A membership or source overlap: {place}')
                    control = (metrics['L'], orders)
                    _check(replay.setdefault((setting, target, seed), control) == control,
                           f'A component count or predict orders differ across weights: {place}')
                    rows.append(dict(setting=setting, target=target, seed=seed, arm=arm, fit_origin=fit_origin,
                                     fit_status=row['fit_status'], success=row['success'],
                                     bootstrap_replicates=row['bootstrap_replicates'], fit_orders=row['fit_orders'],
                                     gradient_orders=row['gradient_orders'], **metrics, **flat))
    for setting in design['settings']:
        for a, b in combinations(design['target_domains'], 2):
            _check(set(rosters[setting, a]).isdisjoint(rosters[setting, b]), f'Overlapping A target domains: {setting}')
    return inputs, rows


def _paired_target(plan, rows):
    index = {(r['setting'], r['target'], r['seed'], r['arm']): r for r in rows}
    paired = []
    for (setting, target, seed, arm), row in index.items():
        references = [BASE] if arm == 'cela_lambda0' else [BASE, 'cela_lambda0'] if arm == 'cela_lambda01' else []
        for reference in references:
            ref = index[(setting, target, seed, reference)]
            paired.append(dict(setting=setting, target=target, seed=seed, arm=arm, reference=reference,
                               both_fits_succeeded=row['success'] and ref['success'],
                               **{k: _diff(row[k], ref[k]) for k in A_METRICS}))
    return paired, _summaries(plan, paired, ('setting', 'target', 'arm', 'reference'), A_METRICS)


def _coverage(plan, records, rows):
    origins = Counter((r['arm'], r['origin']) for r in records.values())
    c = dict(source_units=len({(s, seed) for s, seed, _ in records}),
             new_zero_models=origins['cela_lambda0', 'new'], new_point_one_models=origins['cela_lambda01', 'new'],
             new_source_models=sum(r['origin'] == 'new' for r in records.values()),
             reused_zero_models=origins['cela_lambda0', 's3'], reused_one_models=origins[BASE, 's2'],
             reused_gine_results=origins[GINE, 's2'], reused_wl_results=origins[WL, 's2'],
             source_classification_rows=len(records),
             source_structure_rows_with_both_nlls=sum(r['structure'] is not None for r in records.values()),
             A_cells=len(rows), new_A_point_fits=sum(r['fit_origin'] == 'new' for r in rows),
             reused_A_point_fits=sum(r['fit_origin'] == 's2' for r in rows),
             new_A_bootstrap_refits=sum(r['bootstrap_replicates'] for r in rows if r['fit_origin'] == 'new'),
             A_graph_model_gradient_slots=sum(r['b_l2_valid_count'] for r in rows),
             gradient_order_traces=sum(r['gradient_orders'] * r['b_l2_valid_count'] for r in rows))
    # Counts describe the registered endpoints of this entry point, whose source roles and A manifests were checked.
    design = plan['design']
    _check(design['target_graph_input_role'] == 'A' and
           all(design[k] is False for k in ('target_label_access', 'H_inference', 'H_scoring', 'historical_H_predictions_or_scores')),
           'Coverage requires the approved unlabelled A-only target role')
    c.update(H_predictions=0, H_scores=0)
    _check(set(c) == set(plan['expected']), 'Coverage fields differ from the complete registered expected set')
    for k, n in c.items():
        _check(n == plan['expected'][k], f'Coverage mismatch for {k}: {n} vs {plan["expected"][k]}')
    c.update(fits_succeeded=sum(r['success'] for r in rows), fits_failed=sum(not r['success'] for r in rows),
             bootstrap_valid=sum(r['valid_bootstraps'] for r in rows),
             bootstrap_total=sum(r['bootstrap_replicates'] for r in rows),
             cosine_valid=sum(r['abs_cos_b_eta_valid_count'] for r in rows))
    return c


def _table(columns, rows):
    def line(values):
        return '| ' + ' | '.join(map(str, values)) + ' |'
    return '\n'.join([line(columns), line(['---'] * len(columns)), *(line(r) for r in rows)])


def _show(x, scale=1, digits=3):
    return 'NA' if x is None else f'{scale*x:.{digits}f}'


def _mean_sd(index, key, scale=1, digits=3):
    r = index[key]
    if r['mean'] is None:
        return 'NA'
    text = _show(r['mean'], scale, digits) + ' ± ' + _show(r['sample_sd'], scale, digits)
    return text if r['seeds_valid'] == r['seeds_total'] else f'{text} ({r["seeds_valid"]}/{r["seeds_total"]})'


def _markdown(plan, decision, summary, a_summary, failures, coverage):
    settings = plan['design']['settings']
    arms = plan['source_validation']['classification_methods']
    index = {(r['cohort'], r['setting'], r['arm'], r['metric']): r for r in summary}
    ai = {(r['cohort'], r['setting'], r['target'], r['arm'], r['metric']): r for r in a_summary}
    primary = decision['selected']['five']
    selection = '，'.join(f'{NAMES[s]}划域保留 {NAMES[primary[s]]}' for s in settings)
    common = decision['common_candidate']['five']
    sensitivity = [NAMES[s] for s in settings if decision['seed_sensitive'][s]]
    lines = ['# S4a · Mutagenicity P1 源损失权重复验', '', selection + '。' +
             (f'两套划域的共同候选为 {NAMES[common]}。' if common else '两套划域未选出共同的新权重。'),
             ('排除 3405 后，' + '、'.join(sensitivity) + '划域的选择发生变化。' if sensitivity
              else '排除 3405 后，两套划域的选择均保持一致。'),
             '', f'覆盖 {coverage["source_classification_rows"]} 个源分类端点、'
             f'{coverage["source_structure_rows_with_both_nlls"]} 个源结构端点和 {coverage["A_cells"]} 个 A 单元。'
             f'A 上共重放 {coverage["A_graph_model_gradient_slots"]:,} 个图×模型位置、'
             f'{coverage["gradient_order_traces"]:,} 个 predict 排列。', '',
             '## P1 源验证', '', '表中为种子等权均值 ± 种子间样本标准差。Accuracy 与 BA 以百分数表示，'
             'AUROC 为 0–1，分类和结构 NLL 均为 nat/图。GINE 和 WL 的结构列不适用。']
    for cohort in _cohorts(plan):
        lines.extend(['', '### ' + NAMES[cohort], ''])
        data = []
        for s in settings:
            for arm in arms:
                key = (cohort, s, arm)
                data.append([NAMES[s], NAMES[arm]] + [_mean_sd(index, (*key, m), scale, digits)
                            for m, scale, digits in [('accuracy', 100, 2), ('balanced_accuracy', 100, 2),
                            ('auroc', 1, 3), ('classification_nll', 1, 3),
                            ('edge_nll_per_graph', 1, 3), ('token_nll_per_graph', 1, 3)]])
        lines.append(_table(['划域', '方法', 'Accuracy %', 'BA %', 'AUROC', '分类 NLL', '全候选边 NLL', '组内词元 NLL'], data))
    lines += ['', '### 源端判据', '', '将每个划域的未舍入均值代入预登记判据。Accuracy 相对 GINE 至多低 1 个百分点、'
              '达到 λg=1 的 Accuracy、且词元 NLL 不超过 λg=1 的 1.05 倍时合格。先考虑 λg=0.1，再考虑 λg=0。'
              '表中 ΔAccuracy 为候选减去对照的百分点差，Δ边 NLL 单位为 nat/图。']
    screen_rows, _ = _screen(plan, summary)
    lines.extend(['', _table(['种子', '划域', '候选', 'ΔAccuracy/GINE', 'ΔAccuracy/λg=1', 'ΔAccuracy/WL', '词元 NLL 比', 'Δ边 NLL', '合格', '保留'],
        [[NAMES[r['cohort']], NAMES[r['setting']], NAMES[r['arm']], _show(r['accuracy_delta_pp_vs_gine']),
          _show(r['accuracy_delta_pp_vs_lambda1']), _show(r['accuracy_delta_pp_vs_wl']), _show(r['token_ratio_vs_lambda1']),
          _show(r['edge_nll_delta_vs_lambda1']), '是' if r['eligible'] else '否',
          NAMES[decision['selected'][r['cohort']][r['setting']]]] for r in screen_rows]), '',
        '逐种子分类、两种结构 NLL 的 nat/步换算和对照差见[源单元表](source-cells.csv)。'
        '[种子汇总](source-summary.csv)给出逐种子配对差、均值和样本标准差。'
        '[判据明细](source-screen.csv)保留三项门槛各自的判定及排除 3405 后的资格变化。', '',
        '## 无标签 A 的结构拟合与分类响应', '',
        '每个 P1→目标方向对各源种子等权。结构 NLL 降幅为同一 A 的零适配 NLL 减去拟合后 NLL，单位 nat/图。'
        '‖b‖ 和绝对余弦先在每个单元内按图求均值。零范数时排除未定义的余弦。'
        '绝对余弦量化预测敏感方向与 η 的重合程度，无法判断预测是否被改对。'])
    for cohort in _cohorts(plan):
        data = []
        for s in settings:
            for t in plan['design']['target_domains']:
                for arm in plan['source_validation']['structure_methods']:
                    key = (cohort, s, t, arm)
                    data.append([NAMES[s], f'P1→P{t}', NAMES[arm]] + [_mean_sd(ai, (*key, m)) for m in
                                ['L', 'eta_l2', 'nll_reduction_nat_per_graph', 'b_l2_mean', 'abs_cos_b_eta_mean']])
        lines.extend(['', '### ' + NAMES[cohort], '',
                      _table(['划域', '方向', '权重', '分量数 L', '‖η‖₂', 'NLL 降幅', '平均 ‖b‖₂', '平均绝对余弦'], data)])
    ranges = []
    for name, unit in [('eta_l2', '‖η‖₂'), ('nll_reduction_nat_per_graph', 'NLL 降幅（nat/图）'),
                       ('b_l2_mean', '图平均 ‖b‖₂'), ('abs_cos_b_eta_mean', '图平均绝对余弦')]:
        values = [v['mean'] for key, v in ai.items() if key[0] == 'five' and key[-1] == name
                  and v['seeds_valid'] == v['seeds_total']]
        if values:
            ranges.append(f'{unit}为 {_show(min(values))} 至 {_show(max(values))}')
    if ranges:
        lines.extend(['', '在五个种子均有该项有效数据的划域、方向和权重组合中，' + '，'.join(ranges) + '。'])
    lines.extend(['', f'主拟合成功 {coverage["fits_succeeded"]}/{coverage["A_cells"]}。bootstrap 有效 '
                  f'{coverage["bootstrap_valid"]:,}/{coverage["bootstrap_total"]:,}，含 {coverage["new_A_bootstrap_refits"]:,} '
                  f'次新增重拟合。绝对余弦有效 {coverage["cosine_valid"]:,}/{coverage["A_graph_model_gradient_slots"]:,}。'])
    if failures:
        lines.extend(['', _table(['划域', '方向', '种子', '权重', '求解器状态'],
                      [[NAMES[r['setting']], f'P1→P{r["target"]}', r['seed'], NAMES[r['arm']], r['fit_status']] for r in failures])])
    lines += ['', '[A 单元表](A-cells.csv)含两端 NLL、子空间维数、求解状态、bootstrap 计数和梯度的图级均值、中位数及分母。'
              '[A 汇总](A-summary.csv)列出每个统计量的种子分母；缺失值留空。'
              '[同种子配对差](A-paired.csv)和[配对汇总](A-paired-summary.csv)涵盖三个权重对。'
              '[失败位置](A-failures.csv)保留全部失败单元。', '',
              '源端决策先行封存。A 的 NLL 降幅衡量原 A 名单内的拟合情况。'
              '本轮不含目标标签、H 预测或评分，因此推断范围限于 P1 验证分类和 A 上的无标签诊断。', '']
    return '\n'.join(lines)


def _final_stage(run, check_only):
    run = Path(run)
    plan = protocol.plan()
    source, records, summary = _source_stage(run, plan, True)
    seal = digest(run/'source-decision.json')
    registration = digest(run/'registration.json')
    _check(read_json(run/'A-release.json') == dict(source_decision_sha256=seal, registration_sha256=registration),
           'A release does not match the registered source decision')
    inputs, rows = _target_rows(run, plan, source, records)
    coverage = _coverage(plan, records, rows)
    a_summary = _summaries(plan, rows, ('setting', 'target', 'arm'), A_METRICS)
    pairs, paired_summary = _paired_target(plan, rows)
    failures = [r for r in rows if not r['success']]
    files = {'A-cells.csv': _csv(rows), 'A-summary.csv': _csv(a_summary), 'A-paired.csv': _csv(pairs),
             'A-paired-summary.csv': _csv(paired_summary), 'A-failures.csv': _csv(failures, list(rows[0])),
             'report.md': _markdown(plan, source, summary, a_summary, failures, coverage)}
    final = dict(protocol=plan['protocol'], registration_sha256=registration, A_release_sha256=digest(run/'A-release.json'),
                 source_decision_sha256=seal, receipts=inputs, coverage=coverage,
                 status='complete_with_fit_failures' if failures else 'complete', files=_hashes(files))
    files['FINAL.json'] = _json(final)
    _persist(run, files, check_only=check_only)
    return final


def finalize(run):
    return _final_stage(run, False)


def verify(run):
    return _final_stage(run, True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['source', 'final', 'verify'])
    cli.add_argument('--run', type=Path, required=True)
    args = cli.parse_args()
    {'source': seal_sources, 'final': finalize, 'verify': verify}[args.stage](args.run)
