"""Create, score and independently verify S10b's two-phase experiment."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import fcntl
import os
import re
import subprocess
import sys

from s10b_assets import Assets
from s10b_blind import assemble
from s10b_eval import summarize
from s10b_io import (EXP,PLAN,TORCH_PYTHON,encode,groups,load,publish,save,save_npz,units)
from s10b_report import aggregate,report
from s10b_seal import blind_manifest,diagnostic_manifest,official_blind,receipt


def test(folder):
    with TemporaryDirectory(prefix='s10b-tests-') as out:
        done=subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--basetemp',
                             out+'/fixtures',str(EXP/'tests')],cwd=out,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    text=done.stdout.decode()
    print(text,end='',flush=True)
    done.check_returncode()
    match=re.search(r'(?m)^([1-9][0-9]*) passed in \S+s',text)
    if not match:
        raise ValueError('No successful pytest receipt')
    plain=re.sub(r'(?m)^(\d+ passed) in \S+s\s*$',r'\1',text).rstrip()+'\n'
    save(folder/'unit_tests.log',receipt(folder,int(match[1]),plain))


def visible_devices():
    inherited=os.environ.get('CUDA_VISIBLE_DEVICES')
    if inherited is not None:
        valid=[]
        for token in inherited.split(','):
            value=token.strip()
            if not (value.isdigit() or value.startswith(('GPU-','MIG-'))):
                break
            if value not in valid:
                valid.append(value)
        return valid[:4]
    try:
        done=subprocess.run(['nvidia-smi','--query-gpu=index','--format=csv,noheader'],
                            check=True,capture_output=True,text=True,timeout=5)
    except (FileNotFoundError,subprocess.SubprocessError):
        return []
    return [g.strip() for g in done.stdout.splitlines() if g.strip().isdigit()][:4]


def available_slots(jobs):
    candidates=visible_devices()[:jobs]
    if os.environ.get('CUDA_VISIBLE_DEVICES') is not None and not candidates:
        return [None]*jobs
    env=os.environ.copy()
    if candidates:
        env['CUDA_VISIBLE_DEVICES']=','.join(candidates)
    try:
        done=subprocess.run([TORCH_PYTHON,'-B','-c','import torch; print(torch.cuda.device_count())'],
                            check=True,capture_output=True,text=True,timeout=12,env=env)
        count=int(done.stdout.strip())
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        raise RuntimeError('Cannot determine CUDA availability in bfn4jet') from error
    if count==0 and candidates:
        raise RuntimeError('CUDA devices were listed but bfn4jet could not access any')
    if count==0:
        return [None]*jobs
    return candidates[:count] if candidates else [str(i) for i in range(min(count,jobs,4))]


def invoke(folder,stage,key,slot,lam=None):
    kwargs=['--lambda-value',str(lam)] if lam is not None else []
    env={**os.environ,'CUDA_VISIBLE_DEVICES':slot if slot is not None else ''}
    subprocess.run([TORCH_PYTHON,'-B','-u',str(EXP/'scripts/s10b_worker.py'),stage,'--folder',str(folder),
                    '--key',key,'--device','cuda' if slot is not None else 'cpu',*kwargs],env=env,check=True)


def scheduled(folder,stage,specs,slots):
    def lane(i):
        for key,lam in specs[i::len(slots)]:
            invoke(folder,stage,key,slots[i],lam)
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        futures=[pool.submit(lane,i) for i in range(len(slots))]
        for f in futures:
            f.result()


def phase1(folder,assets,plan,jobs):
    keys=sorted(groups(plan),key=lambda x:(not x.startswith('mol-'),x))
    cpu=[None]*jobs
    gpu=available_slots(jobs)
    print('GPU SLOTS',gpu,flush=True)
    scheduled(folder,'prepare',[(k,None) for k in keys],cpu)
    # Start the largest source fits on separate slots before the TU backlog.
    regimes=sorted(plan['regularize']['lambda'],reverse=True)
    training=[(k,lam) for pool in (keys[:2],keys[2:]) for lam in regimes for k in pool]
    scheduled(folder,'train',training,gpu)
    scheduled(folder,'adapt',[(k,None) for k in keys],gpu)
    meta,arrays=assemble(folder,assets,plan)
    path,npz=official_blind(folder)
    save(path,meta)
    save_npz(npz,arrays)
    return blind_manifest(folder,plan,assets)


def score_blind(plan,token,truth,snapshot):
    meta,arrays=snapshot
    rows=[]
    for u in units(plan):
        notes=meta['units'][u.name]
        y=truth[u.dataset,u.backbone,u.case]
        scores=summarize(u,notes,arrays,y,plan)
        rows.append(dict(name=u.name,**notes,scores=scores))
    return dict(rows=rows,sources=meta['sources'],blind_sha256=token,independent_test=False)


def outputs(result,plan,token):
    if result['blind_sha256']!=token:
        raise PermissionError('Label scores have a different blind parent')
    ordered=aggregate(result)
    return {'results_summary.json':encode(result),'results_aggregate.json':encode(ordered),
            'REPORT.md':report(result,ordered,plan).encode()}


def verify(folder,assets,plan,expected=None):
    token=blind_manifest(folder,plan,assets,verify=True)
    if expected is not None and token!=expected:
        raise PermissionError('S10b blind digest disagrees with the supplied original grant')
    final,result=diagnostic_manifest(folder,token,verify=True,return_snapshot=True)
    if expected is not None:
        truth,snapshot=assets.read_labels(folder,plan,token)
        regenerated=score_blind(plan,token,truth,snapshot)
        if encode(result)!=encode(regenerated):
            raise PermissionError('Scoring does not reproduce from the authorized labels and blind snapshot')
    for name,content in outputs(result,plan,token).items():
        if (folder/name).read_bytes()!=content:
            raise PermissionError(f'Nonreproducible S10b report artifact at {name}')
    return dict(blind_sha256=token,diagnostic_sha256=final,units=len(units(plan)),rescored=expected is not None)


def run(folder,assets,plan,jobs,expected):
    test(folder)
    t=perf_counter()
    fresh=not (folder/'blind_manifest.json').is_file()
    if not fresh:
        if expected is None and not (folder/'diagnostic_manifest.json').is_file():
            raise PermissionError('Resuming label access requires --blind-sha256 from the original stdout')
        token=blind_manifest(folder,plan,assets,verify=True)
        if expected is not None and token!=expected:
            raise PermissionError('S10b blind digest disagrees with the supplied original grant')
    else:
        if expected is not None:
            raise PermissionError('A resume grant requires an existing blind manifest')
        token=phase1(folder,assets,plan,jobs)
    print('BLIND FREEZE',token,flush=True)
    print('PHASE 1 SECONDS',f'{perf_counter()-t:.3f}',flush=True)
    if not (folder/'diagnostic_manifest.json').is_file():
        y,snapshot=assets.read_labels(folder,plan,token)
        scored=score_blind(plan,token,y,snapshot)
        save(folder/'results/scored.json',scored)
        for name,value in outputs(scored,plan,token).items():
            publish(folder/name,value)
        diagnostic_manifest(folder,token)
    # A token from this process's Phase 1, or from the caller's retained
    # stdout, authorizes an independent rescore. An already-complete run
    # resumed without an external token only verifies sealed artifacts.
    args=['--blind-sha256',token] if expected is not None or fresh else []
    subprocess.run(['bash',str(EXP/'run.sh'),'verify',*args],check=True)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('all','verify'))
    cli.add_argument('--jobs',type=int,default=4)
    cli.add_argument('--blind-sha256')
    args=cli.parse_args()
    if args.jobs<1 or (args.blind_sha256 is not None and not re.fullmatch(r'[0-9a-f]{64}',args.blind_sha256)):
        cli.error('Expected a positive job count and a lowercase SHA-256 resume digest when supplied')
    plan=load(PLAN)
    assets=Assets.open(plan)
    if args.stage=='verify':
        print('INDEPENDENT VERIFY',verify(EXP,assets,plan,args.blind_sha256),flush=True)
    else:
        (EXP/'results').mkdir(exist_ok=True)
        with (EXP/'results/run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(EXP,assets,plan,args.jobs,args.blind_sha256)


if __name__=='__main__':
    main()
