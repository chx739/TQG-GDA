"""Run registered source comparisons, select on P1, then fit on A only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import math
from pathlib import Path
import subprocess
import sys

from cela.artifacts import digest, read_json
from experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts.protocol import lock
from experiments.s4a_Mutagenicity单源P1损失权重五种子复验_20261129.scripts import protocol as s4a
from legacy.s2_20261126.scripts.warm_run import publish


HOME = Path(__file__).resolve().parents[1]
REPO = HOME.parents[1]
RUN = HOME / 'results' / 'capacity-001'
PLAN = HOME / 'configs' / 'plan.json'
PACKAGE = __package__


def register():
    plan = read_json(PLAN)
    if digest(s4a.FORMAL / 'FINAL.json') != plan['s4a_final_sha256']:
        raise ValueError('Historical S4a digest mismatch')
    old = read_json(s4a.FORMAL / 'FINAL.json')
    decision = s4a.FORMAL / 'source-decision.json'
    if digest(decision) != old['source_decision_sha256']:
        raise ValueError('Historical source selection digest mismatch')
    tables = {**read_json(decision)['tables'], **old['files']}
    for name in ('source-cells.csv', 'A-cells.csv'):
        if digest(s4a.FORMAL / name) != tables[name]:
            raise ValueError(f'Historical reference changed: {name}')
    scripts = [HOME/'scripts'/f'{name}.py' for name in ('source','target')]
    dependencies = [*(REPO/'cela'/f'{name}.py' for name in s4a.original.CORE),
                    *(s4a.EXPERIMENT / 'scripts' / f'{name}.py' for name in ('protocol','source','target')),
                    *(s4a.original.EXPERIMENT / 'scripts' / f'{name}.py' for name in ('protocol','neural','inputs','units')),
                    s4a.S3_SOURCE.parents[2]/'scripts/source_ablation.py',
                    *(REPO / 'legacy/s2_20261126/scripts' / f'{name}.py' for name in ('full_inputs','fixed_inputs','full_workers','source','warm_run'))]
    publish(RUN / 'registration.json', dict(plan=plan, plan_sha256=digest(PLAN),
            code={str(p.relative_to(REPO)):digest(p) for p in [*scripts, *dependencies, HOME/'run.sh']},
            s4a_final_sha256=plan['s4a_final_sha256']))
    return plan


def source_path(key):
    return RUN / 'sources' / key / 'receipt.json'


def choose(plan, scan):
    rows = []
    denominator = read_json(source_path('h128_b4_l1'))['structure']['token_nll_per_graph']
    for key in scan:
        receipt = read_json(source_path(key))
        token = receipt['structure']['token_nll_per_graph']
        row = dict(model=key, accuracy=receipt['classification']['accuracy'],
                   classification_nll=receipt['classification']['classification_nll'],
                   token_nll_per_graph=token, joint_weight=receipt['joint_weight'],
                   token_ratio=token/denominator, receipt_sha256=digest(source_path(key)))
        if not all(math.isfinite(row[k]) for k in ('accuracy','classification_nll','token_ratio')):
            raise ValueError('Nonfinite selection metric')
        row['eligible'] = row['token_ratio'] <= plan['selection']['token_ratio_max']
        rows.append(row)
    best = min((r for r in rows if r['eligible']), key=lambda r: (
        -r['accuracy'], r['classification_nll'], r['token_nll_per_graph'], -r['joint_weight']))
    chosen = best['model']
    return dict(rule=plan['selection'], candidates=rows, selected_model=chosen,
                simplified_model=chosen.replace('_b4_', '_b2_'))


def worker(workers, item):
    stage, model, *target = item
    label = '-'.join(map(str,item))
    log = RUN / 'logs' / f'{label}.log'
    cmd = [sys.executable, '-B','-u','-m',f'{PACKAGE}.{stage}', '--run',str(RUN),
           '--model',model,'--workers',str(workers)]
    if target:
        cmd.extend(['--target', str(target[0])])
    log.parent.mkdir(parents=True, exist_ok=True)
    print('START', label, flush=True)
    with log.open('a', buffering=1) as out:
        result = subprocess.run(cmd, cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
        print('END exit=', result.returncode, sep='', file=out)
    result.check_returncode()
    print('DONE', label, flush=True)


def jobs(items, args):
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(partial(worker, args.workers), items))


def check_outputs(plan, keys):
    expected = {source_path(k) for k in [*keys, plan['gine']]}
    if set((RUN/'sources').glob('*/receipt.json')) != expected:
        raise ValueError('Incomplete or unexpected source receipt set')
    shared_ids, initial_states = [], set()
    for key in [*keys, plan['gine']]:
        p = source_path(key)
        s = read_json(p)
        cp = Path(s['checkpoint'])
        sid = s['source_identity']
        shared_ids.append((sid['train_ids'],sid['val_ids']))
        if key != plan['gine']:
            initial_states.add(s['initial_model_sha256'])
        if (s['model'] != key or s['registration_sha256'] != digest(RUN/'registration.json')
                or len(s['history']) != plan['source']['epochs'] or s['hidden'] != plan['hidden']
                or s['source'] != plan['source_domain'] or s['seed'] != plan['seed']
                or s['selected_epoch'] != min(s['history'], key=lambda r:r['ce'])['epoch']
                or not cp.resolve().is_relative_to(p.parent.resolve()) or digest(cp) != s['checkpoint_sha256']
                or not math.isfinite(s['classification']['classification_nll'])
                or not 0 <= s['classification']['accuracy'] <= 1 or not s['epoch_seconds_mean'] > 0):
            raise ValueError(f'Invalid source metrics or checkpoint for {key}')
    if (any(x != shared_ids[0] for x in shared_ids) or len(initial_states) != 1
            or list(map(len, shared_ids[0])) != plan['source_graphs']):
        raise ValueError('Source comparisons must use matched graphs and matched CELA initialization')
    targets = {RUN/'targets'/key/f'P{t}.json' for key in keys for t in plan['target_domains']}
    if set((RUN/'targets').glob('*/*.json')) != targets:
        raise ValueError('Incomplete or unexpected A receipt set')
    for p in sorted(targets):
        row = read_json(p)
        v = row['metrics']
        src = source_path(p.parent.name)
        if (row['model'] != p.parent.name or row['target'] != int(p.stem[1:])
                or row['source_receipt_sha256'] != digest(src)
                or row['checkpoint_sha256'] != read_json(src)['checkpoint_sha256']
                or row['selection_sha256'] != digest(RUN/'selection.json')
                or row['graphs'] != plan['A_graphs_each'] or row['fit_orders'] != plan['target']['orders']
                or not 1 <= v['L'] <= 10 or not math.isfinite(v['conditional_nll_zero'])):
            raise ValueError(f'Invalid fit metrics for {p}')
        if row['success']:
            if (not math.isfinite(v['eta_l2'])
                    or not math.isclose(v['conditional_nll_zero'] - v['conditional_nll_fitted'],
                                        v['nll_reduction_nat_per_graph'], abs_tol=1e-10)
                    or v['nll_reduction_nat_per_graph'] < -1e-10):
                raise ValueError(f'Invalid converged fit for {p}')
        elif any(v[k] is not None for k in ('eta_l2','conditional_nll_fitted','nll_reduction_nat_per_graph')):
            raise ValueError(f'Unexpected fitted metrics for failed fit {p}')
    members = expected | targets | {RUN/'registration.json', RUN/'selection.json', RUN/'summary.csv', RUN/'report.md'}
    return dict(new_source_models=len(expected), new_A_fits=len(targets), historical_A_fits=3,
                workflow_sha256=digest(Path(__file__)), report_code_sha256=digest(HOME/'scripts/report.py'),
                source_validation_graphs=217, A_graphs_per_direction=759,
                files={str(p.relative_to(RUN)):digest(p) for p in sorted(members)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['all','verify'])
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--workers',type=int,default=16)
    args = parser.parse_args()
    if min(args.jobs, args.workers) < 1:
        parser.error('jobs and workers must be positive')
    if args.phase == 'verify' and not (RUN/'FINAL.json').is_file():
        raise ValueError('Missing finished S5 run')
    with lock(RUN/'launch.lock'):
        plan = register()
        scan = [f'h128_b4_l{s}' for s in plan['weights']]
        if args.phase == 'all':
            jobs([('source',k) for k in [*scan,plan['gine']]], args)
        selection = choose(plan, scan)
        if args.phase == 'all':
            publish(RUN/'selection.json', selection)
        elif read_json(RUN/'selection.json') != selection:
            raise ValueError('Stored decision differs from the source-only rule')
        simple = selection['simplified_model']
        keys = [*scan,simple]
        if args.phase == 'all':
            # Fit the selected B=2 source alongside A diagnostics of finished B=4 cells.
            first = [('source',simple), *(('target',k,t) for t in plan['target_domains'] for k in scan)]
            jobs(first,args)
            jobs([('target',simple,t) for t in plan['target_domains']],args)
            subprocess.run([sys.executable,'-B','-m',f'{PACKAGE}.report','--run',str(RUN)],cwd=REPO,check=True)
            publish(RUN/'FINAL.json',check_outputs(plan,keys))
        else:
            from .report import report
            if not all((RUN/name).is_file() for name in ('summary.csv','report.md')):
                raise ValueError('Missing published report')
            report(RUN)
        if read_json(RUN/'FINAL.json') != check_outputs(plan,keys):
            raise ValueError('Finished S5 artifacts differ from verified outputs')
        print('VERIFIED', RUN, flush=True)


if __name__ == '__main__':
    main()
