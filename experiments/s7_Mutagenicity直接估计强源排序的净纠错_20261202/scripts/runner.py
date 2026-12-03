"""S7 formal process boundary: test -> base fits -> blind rules -> diagnostic labels -> freeze -> score."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import os
import subprocess
import sys
import time
from access import EXP,sha
from seal import RUN, MANIFEST, load, save, register, model_path, freeze, verify_seal

def tests():
    cmd=[sys.executable,'-B','-m','pytest','-p','no:cacheprovider','-q',str(EXP/'tests')]
    result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    print(result.stdout,flush=True)
    result.check_returncode()
    path=EXP/'unit_tests.log'
    if not path.exists():
        with path.open('x') as f: f.write(result.stdout)

def models(jobs):
    python='/home/hxchen/anaconda3/envs/bfn4jet/bin/python'
    def worker(unit):
        split,seed=unit
        log=RUN/'logs'/f'model-{split}-{seed}.log'
        log.parent.mkdir(parents=True,exist_ok=True)
        path=model_path(split,seed,'B')
        with log.open('a') as out:
            for track in ('A','B'):
                if model_path(split,seed,track).exists():
                    obj=load(model_path(split,seed,track))
                    if (obj['track'],obj['split'],obj['seed'])!=(track,split,seed):
                        raise ValueError('Existing model unit disagrees with registered identity')
                    from access import ROOT
                    for fname,digest in obj['receipt']['files_sha256'].items():
                        if sha(ROOT/fname)!=digest:
                            raise ValueError(f'Existing source input changed {fname}')
                    continue
                cmd=[python,'-B','-u',str(EXP/'scripts/models.py'),'--split',split,'--seed',str(seed),'--track',track,'--out',str(path.parent)]
                result=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
                print('EXIT',track,result.returncode,file=out,flush=True)
                result.check_returncode()
        print('MODELS',split,seed,flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(worker,[(s,i) for s in ('node','edge') for i in range(3405,3410)]))

def validate_results():
    from replay import check
    from report import render
    checked=verify_seal()
    obj=load(EXP/'results_summary.json')
    if obj['frozen_sha256']!=checked or len(obj['units'])!=80 or len(obj['groups'])!=16 or len(obj['intervals'])!=6:
        raise ValueError('Wrong summary/freeze coverage')
    for unit in obj['units']:
        if len(unit['metrics'])!=11 or set(unit['audit'])!={'0.5','1'}:
            raise ValueError('Incomplete evaluation')
        for stats in unit['metrics'].values():
            if stats['n_U']!=stats['n_D'] or stats['delta_tp']!=stats['tp_U']-stats['tp_D']:
                raise ValueError('Invalid matched-budget metrics')
    check(obj,inputs=True)
    final=load(RUN/'FINAL.json')
    if final['frozen_sha256']!=checked or any(sha(EXP/file)!=val for file,val in final['files'].items()):
        raise ValueError('Final digest mismatch')
    if (EXP/'REPORT.md').read_text()!=render(obj,final['elapsed_seconds'],checked):
        raise ValueError('Report is inconsistent with summary')
    return checked

def after_freeze():
    from analysis import score
    from report import render
    checked=verify_seal()
    score()
    if not (RUN/'score-complete.json').exists():
        save(RUN/'score-complete.json',{'elapsed_seconds':time.time()-load(RUN/'registration.json')['start_unix']})
    elapsed=load(RUN/'score-complete.json')['elapsed_seconds']
    obj=load(EXP/'results_summary.json')
    from replay import check
    check(obj)
    report=render(obj,elapsed,checked)
    path=EXP/'REPORT.md'
    if path.exists() and path.read_text()!=report: raise FileExistsError(path)
    if not path.exists():
        with path.open('x') as f: f.write(report)
    save(RUN/'FINAL.json',dict(frozen_sha256=checked,elapsed_seconds=elapsed,
        files={p:sha(EXP/p) for p in ('results_summary.json','REPORT.md','manifest_frozen.json','unit_tests.log')}))
    validate_results()
    print(report.partition('## 设计与读表口径')[0],flush=True)
    print(report[report.index('## 设计 §3.7 的五项研究决定'):],flush=True)
    print('SCORED AND VERIFIED',checked,flush=True)

def all_phases(jobs):
    register()
    if not MANIFEST.exists():
        tests()
        models(jobs)
        from decisions import blind,oracle
        from deploy import deploy
        blind()
        oracle()
        deploy()
        freeze()
    if not (RUN/'FINAL.json').exists():
        after_freeze()
    else:
        validate_results()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['all','verify'])
    parser.add_argument('--jobs',type=int,default=3,choices=range(1,11))
    args=parser.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'run.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.phase=='all':
            all_phases(args.jobs)
        else:
            print('INDEPENDENT VERIFY',validate_results(),flush=True)

if __name__=='__main__':
    main()

