"""Reporting only. No candidate selection flows back to adaptation."""
import hashlib,csv,json,sys
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
def summary(job,shifts):
    root=job/'summary';root.mkdir()
    directions=[f'{i}->{j}' for i in range(4) for j in range(4) if i!=j]
    records=[]; rows=[]; unit=[]; cells=[]; settings=None
    for shift in shifts:
        lane=job/shift
        cfg=read(lane/'grid.json')
        if cfg['shift']!=shift:raise ValueError('shift')
        spec={k:cfg[k] for k in ('grid','datasets','profile','primary')}
        if settings is not None and settings!=spec:raise ValueError('plan mismatch')
        settings=spec
        for ds in cfg['datasets']:
            sub=lane/'runs'/ds;rc=sub.with_name(ds+'.receipts')
            digest=(rc/'blind/blind.sha256').read_text()
            report=sub/'reports/results_aggregate.json'
            receipt=read(rc/'scoring/score.sha256')
            if not (receipt['blind']==digest and sha(report)==receipt['hashes'][report.name]
                    and (lane/'logs'/f'{ds}.verified').is_file()):raise ValueError('missing verified score')
            data=read(report)
            if not (data['dataset']==ds and data['K']==0 and data['v17']==dict(
                    grid=cfg['grid'],shift=shift,primary=cfg['primary'])):raise ValueError('wrong campaign')
            vals={}
            for name,item in data['methods'].items():
                arr=np.asarray([item['seeds'][k] for k in directions])
                if arr.shape!=(12,5,3) or not np.isfinite(arr).all() or not np.allclose(
                        arr.mean((0,1)),item['macro'],atol=1e-8,rtol=0):raise ValueError('invalid metrics')
                vals[name.split('/')[0]]=arr
            cells.append((shift,ds,data['DisRFM']['H'],vals))
    grid=settings['grid'];primary=settings['primary']
    methods=['stacked_sota_v3',*grid]
    def role(n):
        if n==primary:return 'primary'
        if n not in grid or grid[n]['kind']!='target':return 'control'
        return 'exploratory'
    for name in methods:
        pre='v3_pre' if name==methods[0] else name+'_pre'
        parts=[]
        for sh,ds,H,mat in cells:
            a,pr,base,bpre,source,shuf=[mat[k] for k in (name,pre,methods[0],'v3_pre','src_completion','shuffled_classes')]
            direct=mat['v3_direct' if name==methods[0] else name+'_direct']
            dd=direct-mat['v3_direct']
            dsr=direct-mat['src_completion_direct']
            d=a-base; dp=pr-bpre
            dn=d.mean(1)[:,0]
            r=dict(method=name,role=role(name),shift=sh,dataset=ds,ACC=a[:,:,0].mean(),AUC=a[:,:,1].mean(),
                   NLL=a[:,:,2].mean(),pre_ACC=pr[:,:,0].mean(),pre_AUC=pr[:,:,1].mean(),H=H,
                   direct_ACC=direct[:,:,0].mean(),direct_AUC=direct[:,:,1].mean(),
                   delta_direct_ACC=dd[:,:,0].mean(),delta_direct_AUC=dd[:,:,1].mean(),
                   delta_direct_src_AUC=dsr[:,:,1].mean(),
                   delta_H=a[:,:,0].mean()-H,delta_V3=dn.mean(),delta_pre_V3=dp[:,:,0].mean(),
                   delta_pre_AUC=dp[:,:,1].mean(),delta_src=(a-source)[:,:,0].mean(),
                   delta_perm=(a-shuf)[:,:,0].mean(),wins=int((dn>1e-8).sum()),worst_V3=dn.min())
            parts.append(r);rows.append(r)
            for i,ix in enumerate(directions):
                av=a[i].mean(0);pv=pr[i].mean(0)
                unit.append(dict(method=name,role=role(name),shift=sh,dataset=ds,direction=ix,
                                 ACC=av[0],AUC=av[1],NLL=av[2],pre_ACC=pv[0],pre_AUC=pv[1],
                                 direct_ACC=direct[i,:,0].mean(),direct_AUC=direct[i,:,1].mean(),
                                 delta_direct_ACC=dd[i,:,0].mean(),delta_direct_AUC=dd[i,:,1].mean(),
                                 delta_direct_src_AUC=dsr[i,:,1].mean(),
                                 delta_V3=dn[i],delta_pre_V3=dp[i,:,0].mean(),delta_pre_AUC=dp[i,:,1].mean(),
                                 delta_src=(a[i]-source[i])[:,0].mean(),delta_perm=(a[i]-shuf[i])[:,0].mean()))
        result=dict(method=name,role=role(name))
        for k in ('ACC','AUC','NLL','pre_ACC','pre_AUC','delta_H','delta_V3','delta_pre_V3','delta_pre_AUC','delta_src','delta_perm','direct_ACC','direct_AUC','delta_direct_ACC','delta_direct_AUC','delta_direct_src_AUC'):
            result[k]=np.mean([r[k] for r in parts])
        result.update(wins=sum(r['wins'] for r in parts),worst_V3=min(r['worst_V3'] for r in parts),
                      min_delta_H=min(r['delta_H'] for r in parts))
        result.update({r['shift']+'_'+r['dataset']:r['ACC'] for r in parts})
        records.append(result)
    records.sort(key=lambda r:-r['ACC'])
    save(root/'leaderboard.csv',records);save(root/'datasets.csv',rows);save(root/'directions.csv',unit)
    save(root/'PROTEINS.csv',[r for r in unit if r['dataset']=='PROTEINS'])
    lines=['# GraphCPF V17','',f"Locked primary `{primary}`. {12*len(cells)} directed tasks, five final runs per task. Equal task weights.",
           "All configurations were sealed before scoring. Exploratory ranking is for development only.",
           "Pre means before the unchanged V3 prior shift. H is the rounded external DisRFM-H reference.",
           "Source completion and shuffled-class comparisons use matched settings for the locked primary only.",
           '', '|Method|Role|ACC|AUC|NLL|ΔH|ΔV3|Δpre ACC|Δpre AUC|Wins vs V3|',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append('|{method}|{role}|{ACC:.3f}|{AUC:.3f}|{NLL:.4f}|{delta_H:+.3f}|{delta_V3:+.3f}|{delta_pre_V3:+.3f}|{delta_pre_AUC:+.3f}|{wins}|'.format(**r))
    lines+=['','## Primary by shift and dataset','','|Shift|Dataset|V17|ΔH|ΔV3|Δsource completion|Δshuffled|','|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['method']==primary:
            lines.append('|{shift}|{dataset}|{ACC:.3f}|{delta_H:+.3f}|{delta_V3:+.3f}|{delta_src:+.3f}|{delta_perm:+.3f}|'.format(**r))
    lines+=['','## PROTEINS primary','','|Shift|Direction|ACC|ΔV3|Δpre ACC|Δpre AUC|','|---|---|---:|---:|---:|---:|']
    for r in unit:
        if r['dataset']=='PROTEINS' and r['method']==primary:
            lines.append('|{shift}|{direction}|{ACC:.3f}|{delta_V3:+.3f}|{delta_pre_V3:+.3f}|{delta_pre_AUC:+.3f}|'.format(**r))
    lines+=['','## Direct A, source-refit classifier before any V3 fusion','','|Shift|Dataset|ACC|AUC|ΔACC vs V3|ΔAUC vs V3|ΔAUC vs source completion|','|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['method']==primary:
            lines.append('|{shift}|{dataset}|{direct_ACC:.3f}|{direct_AUC:.3f}|{delta_direct_ACC:+.3f}|{delta_direct_AUC:+.3f}|{delta_direct_src_AUC:+.3f}|'.format(**r))
    body='\n'.join(lines)+'\n'
    (root/'SUMMARY.md').write_text(body)
    print(body)
if __name__=='__main__':summary(Path(sys.argv[1]),sys.argv[2:])
