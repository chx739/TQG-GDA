"""Two-stage S8c execution and independent read-only verification."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import fcntl
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from s8c_assets import Assets, read_target_labels
from s8c_eval import ORACLE, blind_scores, diagnostic_oracle, physical, quintiles
from s8c_extract import feature_path
from s8c_io import EXP, REFERENCE, S8B, TORCH_PYTHON, check, encode, load, publish, save, save_npz
from s8c_probes import blind_model, corr, feature_roles, key_for, wl_roles
from s8c_report import summarize, render
from s8c_seal import blind_seal, diagnostic_seal, test_receipt


def run_tests(folder):
    with TemporaryDirectory(prefix='s8c-pytest-') as tmp:
        cmd = [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
               '--basetemp', tmp+'/fixtures', str(EXP/'tests')]
        out = subprocess.run(cmd, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(out.stdout.decode(), end='', flush=True)
    out.check_returncode()
    summary = re.search(rb'(?m)^([1-9][0-9]*) passed\b', out.stdout)
    if not summary:
        raise ValueError('Pytest did not report a passing test count')
    save(folder/'unit_tests.log', test_receipt(folder, int(summary[1])))


def prepare(folder, plan, jobs):
    commands = [[TORCH_PYTHON, '-B', '-u', str(EXP/'scripts/s8c_extract.py'), '--model', method, '--output', str(folder)]
                for method in plan['backbones']]
    commands.append([sys.executable, '-B', '-u', str(EXP/'scripts/s8c_wl.py'), '--output', str(folder)])
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for future in [pool.submit(subprocess.run, cmd, check=True) for cmd in commands]:
            future.result()


def blind_stage(folder, assets, plan):
    wl = wl_roles(folder)
    meta = dict(roles=assets.roles, models={}, source_prior=float(assets.source['train'].mean()),
                wl_receipt=load(folder/'results/wl_receipt.json'))
    scores = {}
    for model in plan['backbones']:
        data = feature_roles(folder, model)
        if any(row['ids'].tolist() != assets.roles[role] for role, row in data.items()):
            raise ValueError('GINE feature roster changed')
        receipt = load(feature_path(folder, model))
        meta['models'][model], output = blind_model(model, data, wl, receipt['roles'],
                                                     assets.source['train'], assets.source['val'], plan)
        meta['models'][model]['replay'] = {role: row['errors'] for role, row in receipt['roles'].items()}
        scores.update(output)
    save_npz(folder/'results/blind_predictions.npz', scores)
    save(folder/'results/blind_artifacts.json', meta)
    return blind_seal(folder, plan, assets)


def evaluate(folder, assets, plan, targets):
    blind = load(folder/'results/blind_artifacts.json')
    wl = wl_roles(folder)
    all_y = {**assets.source, **targets}
    pi = blind['source_prior']
    with np.load(folder/'results/blind_predictions.npz', allow_pickle=False) as frozen:
        predictions = dict(frozen)
    for model, artifact in blind['models'].items():
        data = feature_roles(folder, model)
        scores = blind_scores(model, artifact, predictions, all_y, assets.roles)
        oracle = {role: diagnostic_oracle(model, role, data, wl, artifact, predictions, targets[role], pi, plan)
                  for role in ('H0_H','H3_H')}
        del data
        counts = {role: physical(item['sizes'], all_y.get(role)) for role, item in wl.items()}
        physical_correlations = {}
        for role, reference in REFERENCE.items():
            for key in ('gine_raw', 'wl_raw', 'fixed_fusion_cal'):
                pred_key = key_for(model, role, key)
                for sample, issue in ((role,pred_key),(reference,f'{pred_key}__reference')):
                    size = np.log(wl[sample]['sizes'][:, 0])
                    physical_correlations.setdefault(sample, {})[key] = corr(predictions[issue], size)
        groups = {}
        oracle_groups = {}
        for role, y in targets.items():
            ids = np.asarray(assets.roles[role])
            sizes = wl[role]['sizes'][:, 0]
            margins = {key: predictions[key_for(model, role, key)] for key in (
                'gine_raw','wl_raw','fixed_fusion_cal')}
            groups[role] = quintiles(ids, sizes, y, margins)
            oracle_groups[role] = quintiles(ids, sizes, y, {'full_256_bias': oracle[role]['full_256_bias_oof']})
        save(folder/'results'/f'{model}_diagnostic.json',
             dict(model=model, scores=scores, oracle=oracle, physical=counts, size_correlations=physical_correlations,
                  quintiles=groups, oracle_quintiles=oracle_groups))
        print(ORACLE, model, flush=True)


def outputs(folder, plan, blind_sha):
    blind = load(folder/'results/blind_artifacts.json')
    rows = {name: load(folder/'results'/f'{name}_diagnostic.json') for name in plan['backbones']}
    cross_path = S8B/'results_aggregate.json'
    cross = load(check(cross_path, plan['s8b_aggregate_sha256']))['pooled']
    summary = dict(schema=1, independent_test=False, diagnostic_only=True, blind_sha256=blind_sha,
                   s6=plan['s6'], blind=blind, models=rows)
    aggregate = summarize(summary, cross, plan)
    return {'results_summary.json': encode(summary), 'results_aggregate.json': encode(aggregate),
            'REPORT.md': render(aggregate, plan).encode()}


def verify(folder, assets, plan):
    blind = blind_seal(folder, plan, assets, verify=True)
    diagnostic = diagnostic_seal(folder, plan, blind, verify=True)
    for name, value in outputs(folder, plan, blind).items():
        if (folder/name).read_bytes() != value:
            raise ValueError(f'Deterministic rebuild differs for {name}')
    return dict(blind_sha256=blind, diagnostic_sha256=diagnostic, s6=plan['s6'],
                units=len(plan['backbones'])*len(plan['targets']))


def all_phases(folder, assets, plan, jobs):
    run_tests(folder)
    if not (folder/'blind_manifest.json').exists():
        prepare(folder, plan, jobs)
        blind = blind_stage(folder, assets, plan)
    else:
        blind = blind_seal(folder, plan, assets, verify=True)
    print('BLIND FREEZE', blind, flush=True)
    if not (folder/'diagnostic_manifest.json').exists():
        evaluate(folder, assets, plan, read_target_labels(folder, plan, assets, blind))
        for filename, data in outputs(folder, plan, blind).items():
            publish(folder/filename, data)
        diagnostic_seal(folder, plan, blind)
    subprocess.run([sys.executable, '-B', '-u', __file__, 'verify'], check=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('all','verify'))
    cli.add_argument('--jobs', type=int, default=4)
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error('jobs must be positive')
    plan = load(EXP/'configs/plan.json')
    assets = Assets.open(plan)
    if args.phase == 'verify':
        print('INDEPENDENT VERIFY', verify(EXP, assets, plan), flush=True)
        return
    (EXP/'results').mkdir(exist_ok=True)
    with (EXP/'results/run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        all_phases(EXP, assets, plan, args.jobs)


if __name__ == '__main__':
    main()
