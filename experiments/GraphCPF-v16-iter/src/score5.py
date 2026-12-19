"""Evaluation process. Verify the entire manifest before opening labels."""
from inputs5 import *
L=T
import csv
from collections import defaultdict
def write(path,rows):
    with path.open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def group(rows,cols):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k] for k in cols)].append(r)
    return [dict(zip(cols,idx),**{k:np.mean([r[k] for r in part]) for k in part[0] if k not in ('shift','dataset','s','t','seed','method')}) for idx,part in sorted(out.items())]
def verify(label):
    assert label=="fuse5"
    checked(L/"seals/freeze.json",(L/"seals/freeze.sha256").read_text().split()[0])
    rec=json.loads((L/'seals'/'freeze.json').read_text())
    assert rec["primary"]=="Round5" and len(rec["vectors"])==72
    for section in ['vectors','code','inputs']:
        for name,v in rec[section].items():checked(L/name,v)
    return rec
def score(label):
    rec=verify(label)
    out=L/'results'/label;out.mkdir(exist_ok=True)
    rows=[];trace=[]
    for name,v in rec['vectors'].items():
        a=dict(np.load(io.BytesIO(checked(L/name,v))))
        _,sh,ds,i,j=name.split('/')
        s,t=int(i),int(Path(j).stem)
        assert s!=t
        y=np.load(ROOT[sh]/ds/f'private{t}/labels.npy')
        for seed in range(5):
            info=dict(shift=sh,dataset=ds,s=s,t=t,seed=seed)
            trace.append(dict(info,truth=y.mean(),**{('intercept' if k=='_shift' else k[1:]):v[seed] for k,v in a.items() if k.startswith('_')}))
            for k in rec['methods']:
                p=a[k][seed]
                acc,nll,auc=m.metrics(y,p)
                bal=.5*((p[y==1]>=.5).mean()+(p[y==0]<.5).mean())
                rows.append(dict(info,method=k,ACC=100*acc,AUC=100*auc,Balanced=100*bal,NLL=nll,positive=100*(p>=.5).mean()))
    write(out/'seeds.csv',rows)
    write(out/'directions.csv',group(rows,['shift','dataset','s','t','method']))
    write(out/'trace.csv',trace)
    write(out/'diagnostics.csv',group(trace,['shift','dataset','s','t']))
    agg=group(rows,['shift','dataset','method'])
    write(out/'summary.csv',agg)
    write(out/"macro.csv",group(rows,["shift","method"]))
    for r in agg:
        if r['method']==rec['primary']:print(label,r['shift'],r['method'],'ACC',r['ACC'],'AUC',r['AUC'])
if __name__=='__main__':
    for label in sys.argv[1:]:score(label)
