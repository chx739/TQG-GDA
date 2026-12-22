"""Run separately on each host at the study root. Export verified reports only."""
import hashlib, json, sys, tarfile, csv
from pathlib import Path as P

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def audit(run):
    rid=run.name
    ds,arm=rid.split('_')[2:]
    permit=P('approvals')/(rid+'.json')
    ap=read(permit)
    s=read(run/'score_receipt.json')
    v=read(run/'verify_receipt.json')
    b=read(run/'seal/blind_manifest.json')
    snap=read(run/'plan.json')
    plan=snap['plan']
    log=P('approvals')/(rid+'.log')
    lines=log.read_text()
    assert ap['verdict']=='PASS' and ap['reviewer_session']=='/root/cw_tier1_review'
    assert ap['code_sha256']==snap['code_sha256']=='d528d1bd35e4820c3a0a3b05115540f77adbb1dd83b225a01e53584e77073178'
    assert ap['data_index_sha256']==b['data_index']==sha(run/'inputs/data_index.json')
    assert b['plan']==sha(run/'plan.json') and v['blind_sha256']==sha(run/'seal/blind_manifest.json')
    assert v['score_receipt_sha256']==sha(run/'score_receipt.json')
    assert s['rescored'] is False and s['stage']=='score'
    assert v==dict(s, stage='verify',rescored=True,score_receipt_sha256=sha(run/'score_receipt.json'))
    assert plan['seeds']==[3405,3406,3407] and plan['steps']==[16] and list(plan['grid'])==['d00']
    for d in [ap,b,s,v,plan]:
        assert d['run_id']==rid and d['arm']==arm
    assert ap['approval_id']==b['approval_id']==v['approval_id']
    assert v['primary']==plan['primary']=='d00_M_TT_16'
    assert set(v['units'])==set(ap['dataset_shifts'])=={ds+'_edge',ds+'_node'}
    assert lines.index('BLIND FREEZE')<lines.index('SCORED unit=')<lines.index('INDEPENDENT VERIFY')
    assert 'all PASS exit=0 run_id='+rid in lines
    w=12 if ap.get('tier')==2 else 8
    if w==12:
        assert sha(P(ap['parent_approval_path']))==ap['parent_approval_sha256']
    assert 'STAGE adapt jobs=24 parallel_workers='+str(w) in lines
    files=[permit, log,run/'plan.json',run/'score_receipt.json',run/'verify_receipt.json',run/'seal/blind_manifest.json']
    for name,h in v['top_reports'].items():
        assert name in ('ablations_all.csv','primary.csv','stability.csv') and sha(run/name)==h
        files.append(run/name)
    for u,items in v['units'].items():
        assert 'INDEPENDENT VERIFY rescored=True unit='+u+' receipt='+sha(run/'verify_receipt.json') in lines
        for name,h in items.items():
            p=run/u/'reports'/name
            assert P(name).name==name and name.endswith('.csv') and sha(p)==h
            files.append(p)
        row=next(x for x in csv.DictReader((run/u/'reports/summary.csv').open()) if x['method']==v['primary'])
        print(u,arm,*(round(float(row[k]),3) for k in ('ACC','AUROC','balanced','NLL','extreme','single_class')))
    return files

paths=[]
for run in sorted(P('runs').glob('cw_r2_*')):
    paths.extend(audit(run))
with tarfile.open(sys.argv[1],'w:gz') as tar:
    for p in paths:
        tar.add(p,arcname=str(p),recursive=False)
print('PASS',len(paths),sha(P(sys.argv[1])))
