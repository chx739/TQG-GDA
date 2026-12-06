"""S9 run controller with isolated phase boundaries and read-only verify."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import fcntl
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from s9_io import EXP,TORCH_PYTHON,encode,load,publish,save,units
from s9_assets import Assets
from s9_evaluate import evaluate_unit
from s9_math import Compact
from s9_predict import blind_unit
from s9_report import aggregate,render
from s9_seal import blind_path,blind_seal,diagnostic_seal,evaluated_path,test_receipt
from s9_train import compact_path,model_path


def run_tests(folder):
    with TemporaryDirectory(prefix='s9-pytest-') as out:
        done=subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider',
                             '--basetemp',out+'/fixtures',str(EXP/'tests')],
                            cwd=out,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    print(done.stdout.decode(),end='',flush=True)
    done.check_returncode()
    match=re.search(rb'(?m)^([1-9][0-9]*) passed\b',done.stdout)
    if not match:
        raise ValueError('Pytest did not provide a passing test count')
    # Persist successful stdout without the nondeterministic execution duration.
    transcript=re.sub(r'(?m)^(\d+ passed) in \S+s\s*$',r'\1',done.stdout.decode()).rstrip()+'\n'
    save(folder/'unit_tests.log',test_receipt(folder,int(match[1]),transcript))


def load_unit(folder,assets,u):
    src=load(model_path(folder,u.source_key,'source.json'))
    a,h=(Compact.load(compact_path(folder,u,r)) for r in ('A','H'))
    return assets.anchor(u),src,a,h


def fit_unit(folder,assets,plan,u):
    anchor,source,a,h=load_unit(folder,assets,u)
    save(blind_path(folder,u),blind_unit(u,anchor,source,a,h,plan))
    print('BLIND',u.name,flush=True)


def score_unit(folder,assets,plan,u,y):
    anchor,source,a,h=load_unit(folder,assets,u)
    blind=load(blind_path(folder,u))
    save(evaluated_path(folder,u),evaluate_unit(u,anchor,a,h,source,blind,y,plan))
    print('DIAGNOSTIC-ORACLE',u.name,flush=True)


def _batch(fn,commands,jobs,executor=ProcessPoolExecutor):
    with executor(max_workers=jobs) as pool:
        pending=[pool.submit(fn,*args) for args in commands]
        for f in pending:
            f.result()


def _source(command):
    subprocess.run(command,check=True)


def prepare(folder,assets,plan,jobs):
    entry=[TORCH_PYTHON,'-B','-u',str(EXP/'scripts/s9_train.py'),'--output',str(folder)]
    subprocess.run([*entry,'--prepare-raw'],check=True)
    keys=sorted({u.source_key for u in units(plan)})
    commands=[([*entry,'--source',key],) for key in keys]
    _batch(_source,commands,jobs,ThreadPoolExecutor)
    _batch(fit_unit,[(folder,assets,plan,u) for u in units(plan)],jobs)


def outputs(folder,plan,token):
    rows=[]
    for u in units(plan):
        blind=load(blind_path(folder,u))
        source=load(model_path(folder,u.source_key,'source.json'))
        score=load(evaluated_path(folder,u))
        rows.append(dict(**score,proofs=blind['proofs'],source=dict(
            beta=source['beta'],pi_s=source['pi_s'],epoch=source['epoch'],metrics=source['source_metrics'])))
    summary=dict(purpose='[PRE-GATE DIAGNOSTIC]',independent_test=False,blind_sha256=token,rows=rows)
    overview=aggregate(summary,plan)
    return {'results_summary.json':encode(summary),'results_aggregate.json':encode(overview),
            'REPORT.md':render(overview,plan).encode('utf-8')}


def verify(folder,assets,plan):
    token=blind_seal(folder,plan,assets,verify=True)
    final=diagnostic_seal(folder,plan,token,verify=True)
    for name,contents in outputs(folder,plan,token).items():
        if (folder/name).read_bytes()!=contents:
            raise ValueError(f'Nonreproducible rendered artifact: {name}')
    return dict(blind_sha256=token,diagnostic_sha256=final,units=len(units(plan)))


def run(folder,assets,plan,jobs):
    run_tests(folder)
    start=perf_counter()
    if not (folder/'blind_manifest.json').exists():
        prepare(folder,assets,plan,jobs)
        token=blind_seal(folder,plan,assets)
    else:
        token=blind_seal(folder,plan,assets,verify=True)
    print('BLIND FREEZE',token,flush=True)
    print(f'Blind stage seconds {perf_counter()-start:.3f}',flush=True)
    if not (folder/'diagnostic_manifest.json').exists():
        y=assets.read_labels(folder,plan,token)
        _batch(score_unit,[(folder,assets,plan,u,y[u.dataset,u.backbone,u.case]) for u in units(plan)],jobs)
        for name,data in outputs(folder,plan,token).items():
            publish(folder/name,data)
        diagnostic_seal(folder,plan,token)
        print(f'Scoring and oracle stages finished at {perf_counter()-start:.3f} seconds',flush=True)
    subprocess.run([sys.executable,'-B','-u',__file__,'verify'],check=True)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('all','verify'))
    cli.add_argument('--jobs',type=int,default=4)
    args=cli.parse_args()
    if args.jobs<1:
        cli.error('jobs must be positive')
    plan=load(EXP/'configs/plan.json')
    assets=Assets.open(plan)
    if args.phase=='verify':
        print('INDEPENDENT VERIFY',verify(EXP,assets,plan),flush=True)
        return
    (EXP/'results').mkdir(exist_ok=True)
    with (EXP/'results/run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(EXP,assets,plan,args.jobs)


if __name__=='__main__':
    main()
