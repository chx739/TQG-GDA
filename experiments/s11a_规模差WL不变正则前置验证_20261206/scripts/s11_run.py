"""Source-only fitting, independent blind label access and artifact verification."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from io import BytesIO
import fcntl
import hashlib
import json
import re
import subprocess
import sys

from s11_io import (EXP,PLAN,blind_paths,encode,load,publish,read_arrays,save,save_npz,score_paths,
                    source_groups,source_path,units)
from s10_seal import receipt
from s11_assets import Assets
from s11_blind import make_blind
from s11_eval import paired_blocks, score
from s11_fit import fit_source
from s11_operators import geometry
from s11_report import aggregate,report
from s11_seal import blind_seal,diagnostic_seal,equal_arrays,secure_bytes


def test(folder):
    with TemporaryDirectory(prefix='s11a-tests-') as out:
        done=subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--basetemp',
                             out+'/fixtures',str(EXP/'tests')],cwd=out,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    text=done.stdout.decode()
    print(text,end='',flush=True)
    done.check_returncode()
    match=re.search(r'(?m)^([1-9][0-9]*) passed in \S+s',text)
    if not match:
        raise ValueError('Pytest did not write a successful test receipt')
    transcript=re.sub(r'(?m)^(\d+ passed) in \S+s\s*$',r'\1',text).rstrip()+'\n'
    save(folder/'unit_tests.log',receipt(folder,int(match[1]),transcript))


def parallel(worker,tasks,jobs):
    if jobs==1:
        return [worker(*args) for args in tasks]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        pending=[ex.submit(worker,*args) for args in tasks]
        return [f.result() for f in pending]


def structural(assets,plan,u,source):
    start=perf_counter()
    graph=dict(assets.source_graphs(u,source.ids.tolist()))
    result=geometry(graph,source,plan)
    print('SOURCE GEOMETRY',u.graph_key,len(source.ids),f'{perf_counter()-start:.3f}',flush=True)
    return result


def train_one(folder,plan,old,key,dataset,source,geo):
    model=fit_source(dataset,key,source,geo,plan,old)
    save(source_path(folder,key),model)
    print('SOURCE MODEL',key,'gate',model['gate']['on'],flush=True)


def predict_group(folder,assets,plan,key,roster):
    model=load(source_path(folder,key))
    for u in roster:
        meta,data=make_blind(u,model,assets.target(u),assets.baseline(u),plan)
        j,n=blind_paths(folder,u)
        save(j,meta)
        save_npz(n,data)
        print('BLIND',u.name,meta['parity'],flush=True)


def source_phase(folder,assets,plan,jobs):
    groups=source_groups(plan)
    sources={k:assets.source(roster[0]) for k,roster in groups.items()}
    geometry_rosters={}
    identities={}
    for key,roster in groups.items():
        u=roster[0]
        s=sources[key].train
        identity=(u.graph_key,s.ids.tobytes(),s.sizes.tobytes())
        geometry_rosters.setdefault(identity,(u,s))
        identities[key]=identity
    formed=parallel(partial(structural,assets,plan),list(geometry_rosters.values()),jobs)
    geometries=dict(zip(geometry_rosters,formed,strict=True))
    parallel(partial(train_one,folder,plan,assets.old_plan),
             [(key,roster[0].dataset,sources[key],geometries[identities[key]]) for key,roster in groups.items()],jobs)
    parallel(partial(predict_group,folder,assets,plan),list(groups.items()),jobs)


def score_one(folder,plan,u,truth,meta,arrays):
    result,draw=score(u,truth,meta,arrays,plan)
    j,n=score_paths(folder,u)
    save(j,result)
    save_npz(n,draw)


def score_tasks(plan,truth,snap):
    return [(u,truth[u.dataset,u.backbone,u.case],*snap[u.name]) for u in units(plan)]


def outputs(folder,plan,token,files=None):
    scored=[]
    draws=[]
    def acquire(path):
        return secure_bytes(folder,path,files) if files is not None else path.read_bytes()
    for u in units(plan):
        j,n=score_paths(folder,u)
        row=json.loads(acquire(j))
        if row['unit']!=vars(u):
            raise PermissionError('Scored result has an incorrect unit identity')
        scored.append(row)
        draws.append(read_arrays(BytesIO(acquire(n))))
    meta=aggregate(scored,draws,plan)
    blinded=(folder/'blind_manifest.json').read_bytes()
    if hashlib.sha256(blinded).hexdigest()!=token:
        raise PermissionError('Blind receipt changed before rendering')
    blind_files=json.loads(blinded)['files']
    sources={k:json.loads(secure_bytes(folder,source_path(folder,k),blind_files)) for k in source_groups(plan)}
    notes={k:{field:r[field] for field in ('rho','operators','selection','source_criteria','rayleigh','folds',
                                          'exposure_diagnostic','gate')} for k,r in sources.items()}
    for r in notes.values():
        r['gate'].pop('reference',None)
    rows=[]
    for u,row,draw in zip(units(plan),scored,draws,strict=True):
        blind=json.loads(secure_bytes(folder,blind_paths(folder,u)[0],blind_files))
        rows.append(dict(**row,source_key=blind['source_key'],parity=blind['parity'],paired={
            sub:paired_blocks([row],[draw],sub,plan) for sub in row['pools']}))
    summary=dict(rows=rows,sources=notes,blind_sha256=token,independent_test=False,diagnostic_only=True)
    overview=dict(**meta,blind_sha256=token,independent_test=False,sources=len(sources),units=len(rows))
    return {'results_summary.json':encode(summary),'results_aggregate.json':encode(overview),
            'REPORT.md':report(summary,overview,plan).encode()}


def verify_score_one(folder,plan,files,u,y,meta,pred):
    result,draw=score(u,y,meta,pred,plan)
    j,n=score_paths(folder,u)
    if (encode(result)!=secure_bytes(folder,j,files) or
            not equal_arrays(draw,read_arrays(BytesIO(secure_bytes(folder,n,files))))):
        raise PermissionError('S11A independent scoring disagrees with frozen artifacts')


def verify(folder,assets,plan,expected=None,jobs=1):
    token=blind_seal(folder,plan,assets,verify=True)
    if expected is not None and token!=expected:
        raise PermissionError('S11A blind grant differs from the original digest')
    diagnostic,files=diagnostic_seal(folder,plan,token,verify=True)
    truth,snap=assets.label_inputs(folder,plan,token)
    parallel(partial(verify_score_one,folder,plan,files),score_tasks(plan,truth,snap),jobs)
    for f,blob in outputs(folder,plan,token,files).items():
        if secure_bytes(folder,folder/f,files)!=blob:
            raise PermissionError(f'S11A deterministic rendering disagrees at {f}')
    return dict(blind_sha256=token,diagnostic_sha256=diagnostic,units=len(units(plan)),rescored=True)


def run(folder,assets,plan,jobs,expected=None):
    test(folder)
    start=perf_counter()
    fresh=not (folder/'blind_manifest.json').is_file()
    if fresh:
        if expected is not None:
            raise PermissionError('A resume grant requires an existing blind manifest')
        source_phase(folder,assets,plan,jobs)
        token=blind_seal(folder,plan,assets)
    else:
        if expected is None and not (folder/'diagnostic_manifest.json').is_file():
            raise PermissionError('Resuming label access requires --blind-sha256 from original stdout')
        token=blind_seal(folder,plan,assets,verify=True)
        if expected is not None and token!=expected:
            raise PermissionError('S11A blind grant differs from the original digest')
    print('BLIND FREEZE',token,flush=True)
    print('BLIND SECONDS',f'{perf_counter()-start:.3f}',flush=True)
    if not (folder/'diagnostic_manifest.json').is_file():
        truth,snap=assets.label_inputs(folder,plan,token)
        parallel(partial(score_one,folder,plan),score_tasks(plan,truth,snap),jobs)
        for name,data in outputs(folder,plan,token).items():
            publish(folder/name,data)
        diagnostic_seal(folder,plan,token)
    opts=['--blind-sha256',token] if fresh or expected is not None else []
    subprocess.run(['bash',str(EXP/'run.sh'),'verify','--jobs',str(jobs),*opts],check=True)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('all','verify'))
    cli.add_argument('--jobs',type=int,default=4)
    cli.add_argument('--blind-sha256')
    args=cli.parse_args()
    if args.jobs<1 or (args.blind_sha256 is not None and not re.fullmatch(r'[0-9a-f]{64}',args.blind_sha256)):
        cli.error('Expected positive --jobs and a lowercase SHA-256 digest')
    plan=load(PLAN)
    assets=Assets.open(plan)
    if args.stage=='verify':
        print('INDEPENDENT VERIFY',verify(EXP,assets,plan,args.blind_sha256,args.jobs),flush=True)
    else:
        (EXP/'results').mkdir(exist_ok=True)
        with (EXP/'results/run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(EXP,assets,plan,args.jobs,args.blind_sha256)


if __name__=='__main__':
    main()
