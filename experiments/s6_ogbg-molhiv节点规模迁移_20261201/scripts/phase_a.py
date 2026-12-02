"""Run source baselines, freeze ranking scores, and score authorised roles separately."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import gzip
import hashlib
import json
import math
import numpy as np
from pathlib import Path
import subprocess
import sys
import tempfile

from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
CFG = EXP / 'configs/phase_a.json'
RUN = EXP / 'results' / 'a-3405-native'
NN_PY = '/home/hxchen/anaconda3/envs/bfn4jet/bin/python'
MODELS = ('gin', 'gine', 'wl')
SPLITS = ('val', 'H0_H', 'H3_H')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def publish(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f'Archived file differs: {path}')
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False, encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')
    Path(f.name).replace(path)


def launch(name, cmd):
    print('START', name, flush=True)
    with (RUN/'logs'/f'{name}.log').open('a') as out:
        result = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        print(f'END exit={result.returncode}',file=out)
    result.check_returncode()
    print('DONE', name, flush=True)


def register(plan):
    files = [CFG,EXP/'run.sh', *(EXP/'scripts'/f'{name}.py' for name in ('data','neural','wl','phase_a'))]
    files.extend([ROOT/'legacy/s2_20261126/scripts/fixed_inputs.py',ROOT/'cela/artifacts.py'])
    artifacts = {str(path.relative_to(ROOT)):sha(path) for path in files}
    for number, expected in enumerate(plan['node_index_sha256_by_file_number']):
        path = ROOT/'data'/f'node_molhiv_{number}.npy'
        if sha(path)!=expected:
            raise ValueError(f'Node domain roster changed: {path}')
    publish(RUN/'registration.json',dict(plan=plan,files=artifacts))


def seal_inputs():
    paths = ('audit.json','data/graphs.npz','data/roles.json','data/source_labels.json')
    data = {name:sha(RUN/name) for name in paths}
    audit = read(RUN/'audit.json')
    plan = read(CFG)
    if (audit['domain_order']['domain_file_numbers']!=plan['domain_file_numbers']
            or not audit['domain_order']['full_zero_based_coverage'] or not audit['domain_order']['disjoint']
            or audit['graphs']!=41127 or audit['split']['seed']!=plan['seed']):
        raise ValueError('Dataset split mismatch')
    if any(digest!=data['data/'+name] for name,digest in audit['package_sha256'].items()):
        raise ValueError('Prepared inputs disagree with the audited package')
    publish(RUN/'INPUTS.json',data)
    return data


def predictions():
    return {model:RUN/'models'/model/'predictions.json' for model in MODELS}


def ranking_metrics(y, scores):
    if len(y)!=len(scores) or set(y)!={0,1} or not all(math.isfinite(v) for v in scores):
        raise ValueError('Both classes and complete finite continuous predictions are required')
    prec, recall, _ = precision_recall_curve(y,scores)
    return dict(graphs=len(y), positives=sum(y), positive_fraction=sum(y)/len(y),
                roc_auc=float(roc_auc_score(y,scores)),average_precision=float(average_precision_score(y,scores)),
                pr_auc_trapezoid=float(auc(recall,prec)))


def seal_predictions():
    roles = read(RUN/'data/roles.json')
    labels = read(RUN/'data/source_labels.json')
    if set(map(int,labels))!=set(roles['train']+roles['val']):
        raise ValueError('Source label grant differs from the registered source roles')
    for model,path in predictions().items():
        obj=read(path)
        if obj['model']!=model or set(obj['scores'])!=set(SPLITS):
            raise ValueError(f'Invalid method or exported roles: {path}')
        for role, result in obj['scores'].items():
            ids,score=result['ids'],result['score']
            if ids!=roles[role] or len(set(ids))!=len(ids) or len(score)!=len(ids) or not all(math.isfinite(v) for v in score):
                raise ValueError(f'Invalid score alignment: {model} {role}')
        val = obj['scores']['val']
        computed = ranking_metrics([labels[str(i)] for i in val['ids']],val['score'])
        if not math.isclose(computed['roc_auc'],obj['validation_roc_auc'],abs_tol=1e-10,rel_tol=0):
            raise ValueError(f'Frozen validation ranking differs from source ROC-AUC: {model}')
    return dict(inputs_sha256=sha(RUN/'INPUTS.json'),registration_sha256=sha(RUN/'registration.json'),
                neural_checkpoints={name:sha(RUN/'models'/name/'selected.pt') for name in ('gin','gine')},
                predictions={model:sha(p) for model,p in predictions().items()})


def aggregate_domains(plan):
    if read(RUN/'FROZEN.json')!=seal_predictions():
        raise PermissionError('Domain label audit requires the frozen predictions')
    rosters=[np.load(ROOT/'data'/f'node_molhiv_{k}.npy',allow_pickle=False) for k in plan['domain_file_numbers']]
    counts=sum(map(len,rosters))
    domain=np.full(counts,-1,dtype=np.int8)
    for k,ids in enumerate(rosters):
        domain[ids]=k
    if (domain<0).any():
        raise ValueError('Incomplete domain membership')
    positives=[0]*len(rosters)
    seen=0
    path=Path(plan['raw_dir'])/'graph-label.csv.gz'
    if sha(path)!=plan['raw_label_sha256']:
        raise ValueError('Changed OGB label file')
    with gzip.open(path,'rt',newline='') as stream:
        for gid,row in enumerate(csv.reader(stream)):
            if len(row)!=1 or row[0] not in ('0','1'):
                raise ValueError('Invalid raw OGB class')
            positives[domain[gid]]+=int(row[0])
            seen+=1
    if seen!=counts:
        raise ValueError('Unexpected OGB label count')
    return dict(frozen_sha256=sha(RUN/'FROZEN.json'),domains={f'H{i}':dict(
        positives=positives[i],graphs=len(ids),positive_fraction=positives[i]/len(ids)) for i,ids in enumerate(rosters)})


def score_source():
    if not (RUN/'FROZEN.json').is_file() or read(RUN/'FROZEN.json')!=seal_predictions():
        raise PermissionError('Scoring requires the unchanged freeze of all three baselines')
    roles=read(RUN/'data/roles.json')
    labels={int(i):v for i,v in read(RUN/'data/source_labels.json').items()}
    table={}
    for model,path in predictions().items():
        obj=read(path)
        table[model]={'val':ranking_metrics([labels[i] for i in roles['val']],obj['scores']['val']['score'])}
    return dict(frozen_sha256=sha(RUN/'FROZEN.json'),metrics=table)


def run_models(device,threads):
    def run_model(model):
        if predictions()[model].is_file():
            return
        if model=='wl':
            cmd=[sys.executable,'-B','-u',str(EXP/'scripts/wl.py'),'--run',str(RUN)]
        else:
            cmd=[NN_PY,'-B','-u',str(EXP/'scripts/neural.py'),'--run',str(RUN),
                 '--model',model,'--device',device,'--threads',str(threads)]
        launch(model,cmd)
    with ThreadPoolExecutor(max_workers=3 if device=='cpu' else 2) as pool:
        list(pool.map(run_model, ('wl','gin','gine')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['fit-freeze','audit-domains','verify'])
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    if args.threads<1: parser.error('--threads must be positive')
    if args.phase!='fit-freeze' and not (RUN/'FROZEN.json').exists():
        raise PermissionError('Run has no registered prediction freeze')
    (RUN/'logs').mkdir(parents=True,exist_ok=True)
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan=read(CFG)
        if plan['domain_file_numbers']!=[0,1,2,3] or plan['published_performance_roles']!=['val']:
            raise ValueError('Phase A requires native domains with source-only evaluation')
        register(plan)
        if args.phase=='fit-freeze' and not (RUN/'INPUTS.json').exists():
            launch('prepare',[NN_PY,'-B','-u',str(EXP/'scripts/data.py'),'--run',str(RUN),'--raw-dir',plan['raw_dir']])
        seal_inputs()
        if args.phase=='fit-freeze':
            run_models(args.device,args.threads)
            publish(RUN/'FROZEN.json',seal_predictions())
            # Source score is computed only after locking the predictions for both targets.
            publish(RUN/'source-score.json',score_source())
        elif args.phase=='audit-domains':
            publish(RUN/'domain-labels.json',aggregate_domains(plan))
        else:
            if score_source()!=read(RUN/'source-score.json'):
                raise ValueError('Source score replay differs')
            if aggregate_domains(plan)!=read(RUN/'domain-labels.json'):
                raise ValueError('Domain audit replay differs')
            if (RUN/'target-score.json').exists():
                raise ValueError('Target evaluation is outside the Phase A protocol')
        print('COMPLETE',args.phase,RUN,flush=True)


if __name__=='__main__':
    main()
