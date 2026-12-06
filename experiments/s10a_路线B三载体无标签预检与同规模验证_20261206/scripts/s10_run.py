"""Two-stage runner with immutable blind artifacts and independent verification."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import fcntl
import re
import subprocess
import sys

import numpy as np

from s10_assets import Assets
from s10_blind import blind_unit
from s10_eval import score_unit
from s10_io import EXP, PLAN, TORCH_PYTHON, blind_files, encode, eval_file, load, node_file, publish, read_arrays, save, save_npz, units
from s10_laplacian import feature_counts
from s10_report import clean_summary, overview, render
from s10_seal import blind_manifest, diagnostic_manifest, receipt

_GEOMETRY = None
_ASSETS = None


def batch(executor, worker, args, jobs, **kwargs):
    with executor(max_workers=jobs,**kwargs) as pool:
        futures = [pool.submit(worker,*arg) for arg in args]
        for future in futures:
            future.result()


def test(folder):
    with TemporaryDirectory(prefix='s10a-pytest-') as tmp:
        options = [sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--basetemp',
                   tmp+'/fixtures',str(EXP/'tests')]
        result = subprocess.run(options,cwd=tmp,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    transcript = result.stdout.decode()
    print(transcript,end='',flush=True)
    result.check_returncode()
    passed = re.search(r'(?m)^([1-9][0-9]*) passed in \S+s',transcript)
    if not passed:
        raise ValueError('Pytest did not return successful verification receipt')
    text = re.sub(r'(?m)^(\d+ passed) in \S+s\s*$',r'\1',transcript).rstrip()+'\n'
    save(folder/'unit_tests.log',receipt(folder,int(passed[1]),text))


def replay_node(folder, key):
    subprocess.run([TORCH_PYTHON,'-B','-u',str(EXP/'scripts/s10_node.py'),'--output',str(folder),'--job',key],
                   check=True)


def geometry_for(assets, roster, plan):
    grouped = {}
    for u in roster:
        g = grouped.setdefault(u.graph_key,(u,set()))[1]
        r = assets.base.graph_roles(u)
        g.update(r.train)
        g.update(r.adaptation)
    return {key:feature_counts(assets.graphs(u,sorted(ids)),plan['laplacian']['wl_depth'])
            for key,(u,ids) in grouped.items()}


def worker_assets(assets, geometry=None):
    global _ASSETS, _GEOMETRY
    _ASSETS,_GEOMETRY = assets,geometry


def blind_one(folder, unit, plan):
    data = _ASSETS.data(unit)
    node = read_arrays(node_file(folder,unit))
    meta,arr = blind_unit(unit,data,_GEOMETRY[unit.graph_key],node,plan)
    jp,npz = blind_files(folder,unit)
    save(jp,meta)
    save_npz(npz,arr)
    print('BLIND',unit.name,flush=True)


def evaluate_one(folder, unit, y, plan):
    jp,npz = blind_files(folder,unit)
    row = score_unit(unit,load(jp),read_arrays(npz),y,plan)
    save(eval_file(folder,unit),row)
    print('SCORE',unit.name,flush=True)


def outputs(folder, plan, token):
    rows = []
    for u in units(plan):
        blind = load(blind_files(folder,u)[0])
        rows.append(dict(**load(eval_file(folder,u)),blind=blind))
    summary = dict(blind_sha256=token,independent_test=False,rows=rows)
    aggregate = overview(summary)
    summary = clean_summary(summary)
    return {'results_summary.json':encode(summary),'results_aggregate.json':encode(aggregate),
            'REPORT.md':render(summary,aggregate,plan).encode('utf8')}


def verify(folder, assets, plan, expected=None):
    token = blind_manifest(folder,plan,assets,verify=True)
    if expected is not None and token!=expected:
        raise PermissionError('S10a freeze digest differs from the supplied grant')
    final = diagnostic_manifest(folder,plan,token,verify=True)
    for name,expected in outputs(folder,plan,token).items():
        if (folder/name).read_bytes() != expected:
            raise PermissionError(f'Artifact cannot be reproduced at {name}')
    return dict(blind_sha256=token,diagnostic_sha256=final,units=len(units(plan)))


def run(folder, assets, plan, jobs, expected=None):
    test(folder)
    roster = units(plan)
    start = perf_counter()
    if not (folder/'blind_manifest.json').is_file():
        if expected is not None:
            raise PermissionError('A supplied resume grant requires an existing blind manifest')
        keys = sorted({u.source_key if u.dataset=='mut' else u.source_key+'/'+u.backbone for u in roster})
        batch(ThreadPoolExecutor,replay_node,[(folder,k) for k in keys],jobs)
        geometry = geometry_for(assets,roster,plan)
        batch(ProcessPoolExecutor,blind_one,[(folder,u,plan) for u in roster],jobs,
              initializer=worker_assets,initargs=(assets,geometry))
        token = blind_manifest(folder,plan,assets)
    else:
        if expected is None and not (folder/'diagnostic_manifest.json').is_file():
            raise PermissionError('Resume after BLIND FREEZE requires --blind-sha256 from the original stdout')
        token = blind_manifest(folder,plan,assets,verify=True)
        if expected is not None and token!=expected:
            raise PermissionError('S10a freeze digest differs from the supplied grant')
    print('BLIND FREEZE',token,flush=True)
    print(f'Blind seconds {perf_counter()-start:.3f}',flush=True)
    if not (folder/'diagnostic_manifest.json').is_file():
        y = assets.read_labels(folder,plan,token)
        batch(ProcessPoolExecutor,evaluate_one,[(folder,u,y[u.dataset,u.backbone,u.case],plan) for u in roster],jobs)
        for name,value in outputs(folder,plan,token).items():
            publish(folder/name,value)
        diagnostic_manifest(folder,plan,token)
    subprocess.run([sys.executable,'-B','-u',str(Path(__file__)),'verify','--blind-sha256',token],check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('all','verify'))
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--blind-sha256',help='Original stdout freeze SHA-256 for an interrupted authorization')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('jobs must be positive')
    if args.blind_sha256 is not None and not re.fullmatch(r'[0-9a-f]{64}',args.blind_sha256):
        parser.error('--blind-sha256 must be a lowercase SHA-256 digest')
    plan = load(PLAN)
    assets = Assets.open(plan)
    if args.phase == 'verify':
        print('INDEPENDENT VERIFY',verify(EXP,assets,plan,args.blind_sha256),flush=True)
        return
    (EXP/'results').mkdir(exist_ok=True)
    with (EXP/'results/run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(EXP,assets,plan,args.jobs,args.blind_sha256)


if __name__ == '__main__':
    main()
