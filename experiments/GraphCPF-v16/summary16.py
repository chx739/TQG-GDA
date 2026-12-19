"""Report only. Does not return any settings to the training processes."""
import csv,sys,json,hashlib
from pathlib import Path
import numpy as np
from src import rank16 as rk

names=('Mutagenicity','NCI1','PROTEINS')
def summary(run):
    out=run/'summary'
    out.mkdir()
    data=[]
    grid=json.loads((Path(__file__).parent/'grid.json').read_text())
    if set(grid["grid"])!=set(rk.GRID) or grid["primary"]!=rk.PRIMARY:
        raise ValueError("grid changed")
    expected=set(rk.EXTRA)|{'stacked_sota_v3/fixed','v15_sota_v3/fixed'}
    for ds in names:
        folder=run/'runs'/ds
        r=folder.with_name(ds+'.receipts')
        digest=(r/'blind/blind.sha256').read_text()
        receipt=json.loads((r/'scoring/score.sha256').read_bytes())
        if digest!=receipt['blind'] or not (run/'logs'/f'{ds}.verified').is_file():
            raise RuntimeError("missing verification")
        for name,h in receipt['hashes'].items():
            if hashlib.sha256((folder/'reports'/name).read_bytes()).hexdigest()!=h:
                raise ValueError("report hash changed")
        a=json.loads((folder/'reports/results_aggregate.json').read_bytes())
        if (a['dataset']!=ds or set(a['methods'])!=expected or
            a['v16']['primary']!=rk.PRIMARY or a['K']!=0):
            raise ValueError(ds)
        data.append(a)
    def extract(a,key):
        block=a['methods'][key+'/fixed']
        seq=[f"{i}->{j}" for i in range(4) for j in range(4) if i!=j]
        t=np.array([block["seeds"][d] for d in seq])
        if t.shape!=(12,5,3) or not np.isfinite(t).all() or not np.allclose(
            t.mean((0,1)),block['macro'],atol=1e-9,rtol=0):
            raise ValueError('inconsistent seed ledger')
        return t.mean(1)
    def cube(key):
        return np.stack([extract(a,key) for a in data])
    H=np.array([a['DisRFM']['H'] for a in data])
    base=cube('stacked_sota_v3')
    src=cube('e6_source')
    rows=[]; direction=[]
    for key in ['stacked_sota_v3','v15_sota_v3',*rk.AUX,*rk.GRID]:
        z=cube(key)
        means=z.mean(1)[:,0]
        total=z.mean((0,1))
        role=('fixed_primary' if key==rk.PRIMARY else
              'exploratory' if key in rk.GRID else 'control')
        gap=means-H
        status=dict(method=key,role=role,**dict(zip(('radius','width','cost','cap'),
                    rk.GRID.get(key,('','','','')))),**dict(zip(names,means)),
                    ACC=total[0],AUC=total[1],NLL=total[2],
                    delta_H=gap.mean(),min_delta_H=gap.min(),above_all_H=int((gap>0).all()),
                    delta_v3=total[0]-base[:,:,0].mean(),delta_source=total[0]-src[:,:,0].mean(),
                    wins_v3=int((z[:,:,0]>base[:,:,0]+1e-10).sum()),
                    worst_v3=float((z[:,:,0]-base[:,:,0]).min()))
        rows.append(status)
        for i,ds in enumerate(names):
            for j,d in enumerate([f'{p}->{q}' for p in range(4) for q in range(4) if p!=q]):
                direction.append(dict(method=key,dataset=ds,direction=d,ACC=z[i,j,0],
                        AUC=z[i,j,1],NLL=z[i,j,2],delta_ACC_v3=z[i,j,0]-base[i,j,0],
                        delta_AUC_v3=z[i,j,1]-base[i,j,1],delta_ACC_source=z[i,j,0]-src[i,j,0]))
    rows.sort(key=lambda x:(-x['ACC'],-x['min_delta_H'],x['NLL'],x['method']))
    def csvout(name,arr):
        with (out/name).open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(arr[0]),lineterminator='\n')
            w.writeheader();w.writerows(arr)
    csvout('all_recipes.csv',rows)
    csvout('directions.csv',direction)
    book={t['method']:t for t in rows}
    header=['# GraphCPF V16 · Edge Shift','',
            '36 directions with equal weights. ACC and AUC in percent. Gaps in percentage points.',
            'The primary recipe was fixed before scoring. Search rankings reuse the development tasks.',
            'H references from the repository (M/N/P): '+', '.join(f'{v:.2f}' for v in H)+'.','']
    def table(subset):
        data=['| Method | M | N | P | ACC | AUC | NLL | ΔH | ΔV3 | Worst task ΔV3 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in subset:
            keys=(*names,'ACC','AUC','NLL','delta_H','delta_v3','worst_v3')
            data.append('| '+row['method']+' | '+' | '.join(f'{row[k]:.4f}' for k in keys)+' |')
        return data
    header+=['## Locked primary and controls','']+table([book[k] for k in
           [rk.PRIMARY,'stacked_sota_v3',*rk.AUX,'v15_sota_v3']])
    header+=['','## Exploratory global recipes by mean ACC','',
             'Never use the best setting per target or dataset as a K=0 result.','']
    header+=table([x for x in rows if x['method'] in rk.GRID][:10])
    header+=['','## All three dataset means strictly above H','']
    header+=table([x for x in rows if x['method'] in rk.GRID and x['above_all_H']]) if any(
        x['method'] in rk.GRID and x['above_all_H'] for x in rows) else ['None.']
    (out/'SUMMARY.md').write_text('\n'.join(header)+'\n')
    print('\n'.join(header))
if __name__=='__main__':
    summary(Path(sys.argv[1]))
