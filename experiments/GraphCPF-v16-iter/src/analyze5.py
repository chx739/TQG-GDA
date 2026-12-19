"""Post-freeze reports only. No label files are used."""
import numpy as np,csv,json,hashlib
from pathlib import Path
from references5 import reference
T=Path(__file__).resolve().parent;O=T/'results/fuse5';B=T.parent
datasets=['Mutagenicity','NCI1','PROTEINS'];shifts=['Edge','Node']
A='R5_AnchorClosed';R='R5_RawClosed';P='Round5'
def read(file):
    with (O/file).open() as f:return list(csv.DictReader(f))
def write(file,data):
    with (O/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def key(r):return (r['shift'],r['dataset'],int(r['s']),int(r['t']))
def group(rows,sh,ds=None):return [r for r in rows if r['shift']==sh and (ds is None or r['dataset']==ds)]
def avg(rows,field):return np.mean([r[field] for r in rows])
def pair(r):return f"{r['s']}→{r['t']}"
def read_results():
    audit=json.loads((O/'audit.json').read_text())
    assert audit['max_metric_error']<1.e-9 and audit['vectors']==4320
    refs,bydir=reference()
    methods=audit['methods']
    lookup={(key(r),r['method']):r for r in read('directions.csv')}
    rows=[];changes=[]
    for raw in read('diagnostics.csv'):
        k=key(raw)
        sh,ds,s,t=k
        a=dict(np.load(T/f'fuse5/{sh}/{ds}/{s}/{t}.npz'))
        r=dict(shift=sh,dataset=ds,s=s,t=t,**{field:float(value) for field,value in raw.items() if field not in ['shift','dataset','s','t']})
        for m in methods:
            for f in ['ACC','AUC','Balanced','NLL','positive']:r[m+'_'+f]=float(lookup[k,m][f])
        for v in 'ESH':r[v]=bydir[k+(v,)]
        for m in [P,A,R]:
            r[m+'_gap']=r[m+'_ACC']-r['H']
            r[m+'_rate_error']=abs(r[m+'_positive']-100*r['truth'])
        r['policy']='mean' if r['g']==1 else ('partial' if r['g']>0 else ('anchor' if r['large'] else 'raw'))
        for x,y in [(P,A),(R,P),('Round4',P),('Guard',P)]:
            diff=r[y+'_ACC']-r[x+'_ACC']
            flips=100*np.mean((a[x]>=.5)!=(a[y]>=.5))
            assert abs(diff)<=flips+1.e-9
            changes.append(dict(shift=sh,dataset=ds,s=s,t=t,before=x,after=y,delta=diff,flips=flips,corrected=(flips+diff)/2,damaged=(flips-diff)/2))
            r[x+'To'+y]=diff
        rows.append(r)
    write('benchmark.csv',rows);write('changes.csv',changes)
    summary=[];seeds=read('seeds.csv');seedout=[]
    for sh in shifts:
        rs=group(rows,sh)
        for method in methods:
            sm=[]
            for j in range(5):
                sub=[r for r in seeds if r['shift']==sh and r['method']==method and int(r['seed'])==j]
                assert len(sub)==36
                sm.append(np.mean([float(r['ACC']) for r in sub]))
                seedout.append(dict(shift=sh,method=method,seed=j,macro=sm[-1]))
            values={ds:avg(group(rows,sh,ds),method+'_ACC') for ds in datasets}
            macro=np.mean(list(values.values()))
            assert abs(macro-np.mean(sm))<1.e-10
            deltas={f'delta_{k}':macro-np.mean([refs[sh,ds,k] for ds in datasets]) for k in 'ESH'}
            summary.append(dict(shift=sh,method=method,**values,macro=macro,**deltas,sd=np.std(sm,ddof=1),minimum=min(sm),maximum=max(sm),
                           wins=sum(r[method+'_ACC']>r['H'] for r in rs),**{k:avg(rs,method+'_'+k) for k in ['AUC','Balanced','NLL']}))
    write('comparison.csv',summary);write('seed_macros.csv',seedout)
    return rows,{(r['shift'],r['method']):r for r in summary},refs,audit
if __name__=='__main__':
    rows,summary,refs,audit=read_results()
    for sh in shifts:
        for method in [P,A]:print(summary[sh,method])
        for ds in datasets:
            rs=group(rows,sh,ds)
            print(sh,ds,'wins',sum(r[P+'_gap']>0 for r in rs),sum(r[A+'_gap']>0 for r in rs),
                 'weights',np.round([avg(rs,'w'+c) for c in 'vnsrw'],3))
            print('largest losses',[(pair(r),round(r[P+'_gap'],2)) for r in sorted(rs,key=lambda r:r[P+'_gap'])[:2]])
            if ds=='PROTEINS':continue
            raw=[r for r in rs if r['policy']=='raw']
            print('anchor vs primary',[(pair(r),round(r[P+'To'+A],2),round(r[P+'_positive']-r[A+'_positive'],2)) for r in raw])
