"""Pair sealed aggregate reports on Linux, without opening any per-graph data."""
import csv,json,hashlib,tarfile,io
from pathlib import Path as P
from itertools import permutations, product
from statistics import mean, median
from collections import defaultdict, Counter

arms='ABCDE'
datasets=('PROTEINS','Mutagenicity','NCI1')
seeds=(3405,3406,3407)
dirs=list(permutations(range(4),2))
main='d00_M_TT_16'
metrics=['ACC','AUROC','balanced','NLL','ECE','positive_pct']
data={}
for file,expected in [('import19831.tgz','f9260ad5b4ca08075e0c142f49946e7423aeaa33cc7873d62fa5edb1f31898ea'),
                      ('audit24369.tgz','4aa6b2a9d08b087b3130edff0bb69d9e7af0d369f925e6fc6833d0c78df73131')]:
    assert hashlib.sha256(P(file).read_bytes()).hexdigest()==expected
    with tarfile.open(file) as t:
        for obj in t:
            assert obj.name not in data and obj.isfile()
            data[obj.name]=t.extractfile(obj).read()
out=P('comparison')
out.mkdir(exist_ok=True)
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})
def save(path,x):
    path.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
results=[]; detail=[]; statuses=[]; epochs=[]; curves=[]
for ds,ax in product(datasets,['edge','node']):
    unit=ds+'_'+ax
    folder=out/unit
    folder.mkdir(exist_ok=True)
    audit=[]; T={}; vals={}
    for a in arms:
        run='cw_r2_'+ds+'_'+a
        base='runs/'+run+'/'
        prefix=base+unit+'/reports/'
        def rows(tab):
            return list(csv.DictReader(io.StringIO(data[prefix+tab+'.csv'].decode())))
        v=json.loads(data[base+'verify_receipt.json'])
        p=json.loads(data[base+'plan.json'])['plan']
        methods=p['methods']
        assert len(methods)==8 and main in methods
        for name,h in v['units'][unit].items():
            assert hashlib.sha256(data[prefix+name]).hexdigest()==h
        log=data['approvals/'+run+'.log'].decode().splitlines()
        audit.append(dict(unit=unit,arm=a,run=run,approval=v['approval_id'],rescored=v['rescored'],receipt=hashlib.sha256(data[base+'verify_receipt.json']).hexdigest(),start=log[0],end=log[-1]))
        rs=rows('seeds')
        table={(r['method'],int(r['source']),int(r['target']),int(r['seed'])):r for r in rs}
        assert len(rs)==len(table)==288 and set(table)=={(m,i,j,s) for m in methods for i,j in dirs for s in seeds}
        vals[a]=table
        cv=defaultdict(list)
        for r in rows('source_epoch_selection'):
            cv[int(r['source']),int(r['seed']),int(r['fold'])].append(r)
        assert set(cv)==set(product(range(4),seeds,range(4)))
        T[a]={}
        for key,group in cv.items():
            assert sorted(int(r['epoch']) for r in group)==[10,20,30,45,60,75,90]
            cutoff=max(float(r['mean_auroc']) for r in group)-0.5
            win=min((r for r in group if float(r['mean_auroc'])>=cutoff),key=lambda r:(round(float(r['mean_nll']),9),int(r['epoch'])))
            t=int(win['epoch'])
            assert all(int(r['T'])==t for r in group)
            T[a][key]=t
        epochs.append(dict(unit=unit,arm=a,mean_T=mean(T[a].values()),median_T=median(T[a].values()),changed_vs_A=sum(T[a][k]!=T['A'][k] for k in cv),**{'T'+str(t):list(T[a].values()).count(t) for t in (10,20,30,45,60,75,90)}))
        source=[r for r in rows('source_curves') if r['epoch']=='10']
        adapt=[r for r in rows('adapt_curves') if r['method']=='d00_M_TT' and r['step']=='16']
        assert len(source)==4 and len(adapt)==12
        curves.append(dict(unit=unit,arm=a,**{'src_10_'+k:mean(float(r[k]) for r in source) for k in ('tr_auroc','va_auroc','va_nll','eff_rank')},**{'adapt_16_'+k:mean(float(r[k]) for r in adapt) for k in ('tgt_eff_rank','tgt_logit_std','rel_param_move')}))
        summary={r['method']:r for r in rows('summary')}
        for m in methods:
            def get(aa,d,s,k='ACC'):
                return float(vals[aa][m,*d,s][k])
            bydir={}
            for d in dirs:
                cur={k:mean(get(a,d,s,k) for s in seeds) for k in metrics}
                delta={k:mean(get(a,d,s,k)-get('A',d,s,k) for s in seeds) for k in metrics}
                bydir[d]=delta['ACC']
                detail.append(dict(unit=unit,arm=a,method=m,direction='%d->%d'%d,**cur,**{'d_'+k:x for k,x in delta.items()}))
            def macro(aa,k):
                return mean(mean(get(aa,d,s,k) for s in seeds) for d in dirs)
            level={k:macro(a,k) for k in metrics}
            assert all(abs(level[k]-float(summary[m][k]))<1e-7 for k in metrics)
            changes={'d_'+k:level[k]-macro('A',k) for k in metrics}
            dscores={'d_'+str(s):mean(get(a,d,s)-get('A',d,s) for d in dirs) for s in seeds}
            assert abs(mean(dscores.values())-changes['d_ACC'])<1e-7
            worst=min(dirs,key=bydir.get); best=max(dirs,key=bydir.get)
            rec=dict(unit=unit,arm=a,method=m,**level,**changes,**dscores,wins=sum(x>1e-8 for x in bydir.values()),ties=sum(abs(x)<=1e-8 for x in bydir.values()),losses=sum(x< -1e-8 for x in bydir.values()),worst='%d->%d'%worst,worst_pp=bydir[worst],best='%d->%d'%best,best_pp=bydir[best],min_leave_one_out=mean(v for d,v in bydir.items() if d!=best),extreme=int(summary[m]['extreme']),single=int(summary[m]['single_class']))
            results.append(rec)
    assert T['A']==T['D']
    statuses.extend(audit)
    rr=[r for r in results if r['unit']==unit]
    save(folder/'archive.json',audit)
    save(folder/'results_aggregate.json',rr)
    save(folder/'diagnostic_manifest.json',{a:json.loads(data['runs/cw_r2_'+ds+'_'+a+'/verify_receipt.json'])['units'][unit] for a in arms})
    report=['# '+unit+' 配对结果','','每行基于 12 个方向 × 3 个配对种子。差值按同阶段相对 A 组计算。方向胜平负以 ACC 差值绝对值不超过 1e-8 pp 为平局。','','| 组 | 方法 | ACC % | ΔACC pp | AUROC % | 平衡 ACC % | NLL | 正类 % | 胜/平/负 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in rr:
        report.append('| {arm} | {method} | {ACC:.3f} | {d_ACC:+.3f} | {AUROC:.3f} | {balanced:.3f} | {NLL:.4f} | {positive_pct:.2f} | {wins}/{ties}/{losses} |'.format(**x))
    (folder/'REPORT.md').write_text('\n'.join(report)+'\n')
    print(unit)
    for x in rr:
        if x['method']==main:
            print('{arm} ACC {ACC:.3f} {d_ACC:+.3f} AUC {d_AUROC:+.3f} bal {d_balanced:+.3f} NLL {d_NLL:+.4f} seeds {d_3405:+.2f}/{d_3406:+.2f}/{d_3407:+.2f} WTL {wins}/{ties}/{losses} worst {worst} {worst_pp:+.2f} best {best} {best_pp:+.2f} minLOO {min_leave_one_out:+.2f} extremes {extreme}'.format(**x))
    if ds=='PROTEINS':
        for m in ['anchor','source_ce','ce_plus_16','d00_SS_SS_16',main]:
            print(m,[(x['arm'],round(x['ACC'],3),round(x['d_ACC'],3)) for x in rr if x['method']==m])
        print('T median, changed vs A',[(x['arm'],x['median_T'],x['changed_vs_A']) for x in epochs if x['unit']==unit])
        print('curves',[(x['arm'],*[round(v,3) for v in list(x.values())[2:]]) for x in curves if x['unit']==unit])
        print('B dir',[(x['direction'],round(x['d_ACC'],2),round(x['d_positive_pct'],2)) for x in detail if x['unit']==unit and x['method']==main and x['arm']=='B'])
for name,items in [('paired',results),('main',[r for r in results if r['method']==main]),('directions',detail),('epochs',epochs),('curves',curves),('receipts',statuses)]:
    write(out/(name+'.csv'),items)
print('OK',len(results),len(detail),len(epochs)*48)

