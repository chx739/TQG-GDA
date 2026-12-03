"""Independent post-freeze identity and S2 scoring parity checks."""
import csv
import math
from access import ROOT,S2,checked,sha
from seal import model_path,load,verify_seal

def check(summary, *, inputs=False):
    verify_seal(summary['frozen_sha256'],full=False)
    final=checked(S2/'FINAL.json','684f2fca1b83d1e1e5aa485fa74aa4a29b0d7f5493a87b9d1eefe9a538025560')
    def rows(name):
        path=S2/'score'/name
        if final['members']['score/'+name]!=sha(path): raise ValueError('Historical S2 digest mismatch')
        with path.open() as f: return list(csv.DictReader(f))
    def key(row):
        return (row['setting'].removeprefix('mutagenicity_'),'P'+row['target'],int(row['seed']))
    pairs={key(r):r for r in rows('paired.csv') if (r['left'],r['right'])==('gine_meanmax','wl_svm')}
    scores={(key(r),r['method']):r for r in rows('metrics.csv')}
    seen=set()
    for unit in summary['units']:
        if unit['track']!='A' or unit['case'].startswith('S3'): continue
        identity=(unit['split'],unit['case'],unit['seed'])
        seen.add(identity)
        a=unit['metrics']
        r=pairs[identity]
        if (2*a['wl']['delta_tp'] != -int(r['same_net']) or a['wl']['n_U']!=int(r['same_swaps'])
            or a['wl']['k']!=int(r['same_n_positive'])):
            raise ValueError(f'Historical WL equal-budget comparison differs {identity}')
        for m,historic in [('wl','wl_svm'),('gine','gine_meanmax')]:
            q=scores[identity,historic]
            for sk,hk in ([('auc','auroc'),('natural_acc','accuracy'),('natural_ba','ba')] if m=='gine' else [('auc','auroc')]):
                if not math.isclose(a[m][sk],float(q[hk]),abs_tol=1e-10):
                    raise ValueError(f'Historical continuous/action endpoint differs {identity} {m} {sk}')
    if len(seen)!=30 or set(pairs)!=seen: raise ValueError('Historical coverage mismatch')
    if inputs:
        hashes={}
        for split in ('node','edge'):
            for seed in range(3405,3410):
                for tr in ('A','B'):
                    for name,val in load(model_path(split,seed,tr))['receipt']['files_sha256'].items():
                        if name in hashes and hashes[name]!=val: raise ValueError(f'Incompatible input receipts {name}')
                        hashes[name]=val
        if any(sha(ROOT/name)!=val for name,val in hashes.items()):
            raise ValueError('A model, historical input or S7 dependency changed')
    return len(seen)

