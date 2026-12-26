"""Single-host V28. A pilot cannot access score. The score release binds one joint freeze."""
import argparse
import csv
import gzip
import os
import shutil
import tempfile
from pathlib import Path

from v28_protocol import (CFG, IDS, REG, DOM, SEEDS, ROOT, REPO, MODEL, D0, need, digest,
                          encode, put, sha, read, snapshot, approval, protected, external,
                          dispatch, query_card, runtime, partition)
import v28_tu as tu
import v28_jobs as jobs

# A heavy and a small unit. No decisions depend on pilot accuracy.
PILOTS = ((IDS[0], 0), (IDS[-1], 0))
ALL = [(d,s) for s in DOM for d in IDS]


def parts(d,s):
    if (d,s) in PILOTS:
        return [('pilot',[D0]),('main',[h for h in range(27) if h!=D0])]
    return [('main',[D0]+[h for h in range(27) if h!=D0])]


def jobdir(unit, phase, s, t=None):
    return unit/(f'{phase}-source-{s}' if t is None else f'{phase}-blind-{s}-{t}')


def stamps(base):
    return {str(p.relative_to(base)):sha(p) for p in sorted(base.rglob('*')) if p.is_file()}


def setup(run):
    run.mkdir(mode=0o700,exist_ok=False)
    prep,split=[],[]
    for d in IDS:
        unit=run/d
        unit.mkdir()
        (unit/'graphs').mkdir()
        prep.append((d,unit/'graphs',False))
        for s in DOM:
            folder=unit/f'y{s}'
            folder.mkdir(mode=0o700)
            split.append((d,s,unit,folder))
    dispatch(jobs.prepare,prep,width=3)
    dispatch(jobs.split,split,width=4)
    meta=run/'metadata'
    meta.mkdir()
    dispatch(bind_inputs,[(run,meta)])
    return read(meta/'inputs.json')['pins']


def bind_inputs(card,run,meta):
    """An unprivileged metadata join. Source labels are never hashed in this role."""
    runtime(None,meta)
    allowed=[run/d/'graphs'/'receipt.json' for d in IDS]
    allowed.extend(run/d/f'y{s}'/'receipt.json' for d in IDS for s in DOM)
    denied=[tu.label_path(REG[d]['inputs']) for d in IDS]
    denied.extend(run/d/f'y{s}'/'private' for d in IDS for s in DOM)
    audit=tu.restrict(allowed,[meta],denied)
    receipt={}
    for d in IDS:
        unit=run/d
        graphs=jobs.validate_receipt(unit/'graphs',[d,'graphs'],full=False)
        need(set(graphs['files'])==set(map(str,DOM)),'domain pins')
        labels={}
        for s in DOM:
            item=jobs.validate_receipt(unit/f'y{s}',[d,'source-labels',s],full=False)
            labels[str(s)]=item['files']['private']
        receipt[d]=dict(graphs=graphs['files'],labels=labels)
    put(meta/'inputs.json',dict(audit=audit,pins=receipt))


def space():
    remaining=shutil.disk_usage(ROOT).free
    print('AVAILABLE BYTES',remaining,flush=True)
    need(remaining>512*1024**2,'low storage, preserve run')


def produce(run,inputs,phase,cards,width,approval_pin,pilot=None):
    """Each stage pins its inputs and emits a new non-overwriting receipt."""
    pairs=PILOTS if phase=='pilot' else ALL
    work=[]
    space()
    for d,s in pairs:
        unit=run/d
        out=jobdir(unit,phase,s)
        out.mkdir()
        sch=dict(parts(d,s))[phase]
        cached=None
        if phase=='main' and (d,s) in PILOTS:
            path=jobdir(unit,'pilot',s)
            need(sha(path/'receipt.json')==pilot['sources'][f'{d}-{s}'],'pilot fit')
            cachepin=jobs.validate_receipt(path,[d,'train',s,[D0]])['cache_pin']
            cached=(path/'patterns',cachepin)
        work.append((d,s,unit,out,sch,inputs[d]['graphs'][str(s)],inputs[d]['labels'][str(s)],cached))
    dispatch(jobs.train,work,cards,width)
    print('SOURCE READY',phase,flush=True)
    space()
    work=[]
    sources={}
    for d,s in pairs:
        unit=run/d
        sch=dict(parts(d,s))[phase]
        path=jobdir(unit,phase,s)
        receipt=jobs.validate_receipt(path,[d,'train',s,sch])
        need(receipt['graph']==inputs[d]['graphs'][str(s)]
             and receipt['shard']==inputs[d]['labels'][str(s)],'source inputs')
        pin=sha(path/'receipt.json')
        sources[f'{d}-{s}']=pin
        for t in DOM:
            if t==s:
                continue
            out=jobdir(unit,phase,s,t)
            out.mkdir()
            work.append((d,s,t,unit,out,sch,inputs[d]['graphs'][str(t)],path,pin))
    dispatch(jobs.blind,work,cards,width)
    blocks={}
    for d,s,t,unit,out,sch,gpin,path,pin in work:
        b=jobs.validate_receipt(out,[d,'blind',s,t,sch])
        need(b['producer']==pin and b['graph']==gpin,'output lineage')
        blocks[f'{d}-{s}-{t}']=sha(out/'receipt.json')
    return put(run/(phase+'.json'),dict(inputs=inputs,phase=phase,approval=approval_pin,
                                          sources=sources,blocks=blocks))


def check_phase(run,name,pin,authpin):
    f=run/(name+'.json')
    need(sha(f)==pin,'original '+name)
    p=read(f)
    need(p['phase']==name and p['approval']==authpin,'phase binding')
    pairs=PILOTS if name=='pilot' else ALL
    need(set(p['sources'])=={f'{d}-{s}' for d,s in pairs}
         and set(p['blocks'])=={f'{d}-{s}-{t}' for d,s in pairs for t in DOM if t!=s},
         'incomplete phase')
    return p


def catalogue(run,d,phases,inspect_source=True):
    indexes=[]
    manifest={}
    unit=run/d
    for s in DOM:
        for phase,sch in parts(d,s):
            lock=phases[phase]
            pin=lock['sources'][f'{d}-{s}']
            if inspect_source:
                src=jobdir(unit,phase,s)
                need(sha(src/'receipt.json')==pin,'producer pin')
                receipt=jobs.validate_receipt(src,[d,'train',s,sch])
                need(receipt['graph']==lock['inputs'][d]['graphs'][str(s)] and
                     receipt['shard']==lock['inputs'][d]['labels'][str(s)],'input lineage')
            for t in DOM:
                if t==s:
                    continue
                out=jobdir(unit,phase,s,t)
                seal=lock['blocks'][f'{d}-{s}-{t}']
                need(sha(out/'receipt.json')==seal,'blind receipt changed')
                b=jobs.validate_receipt(out,[d,'blind',s,t,sch])
                need(b['producer']==pin and b['graph']==lock['inputs'][d]['graphs'][str(t)],
                     'cross-producer block')
                manifest[out.name]=seal
                indexes.extend(jobs.slices(out,b))
    keys={(s,t,seed,k) for s,t,seed,k,_ in indexes}
    need(len(indexes)==len(keys)==120*243 and
         keys=={(s,t,se,f'S{i:03}') for s in DOM for t in DOM if s!=t
                for se in SEEDS for i in range(243)},'canonical keys')
    return sorted(indexes),manifest


def freeze(run,authpin,stagepins,snap):
    dest=run/'freeze'
    dest.mkdir()
    runtime(None,dest)
    allowed=[run/(k+'.json') for k in stagepins]
    for d,s in ALL:
        for phase,sch in parts(d,s):
            folder=jobdir(run/d,phase,s)
            allowed.extend([folder/'export',folder/'receipt.json'])
            allowed.extend(folder/f'ledger-{h}.gz' for h in sch)
            if D0 in sch:
                allowed.append(folder/'strong.gz')
            allowed.extend(jobdir(run/d,phase,s,t) for t in DOM if t!=s)
    denied=[tu.label_path(REG[d]['inputs']) for d in IDS]+[
        run/d/f'y{s}'/'private' for d,s in ALL]
    denied.extend(jobdir(run/d,'pilot',s)/'patterns' for d,s in PILOTS)
    audit=tu.restrict(allowed,[dest],denied)
    phases={k:check_phase(run,k,pin,authpin) for k,pin in stagepins.items()}
    need(phases['main']['inputs']==phases['pilot']['inputs'],'input pins')
    units={}
    for d in IDS:
        _,manifest=catalogue(run,d,phases)
        units[d]=dict(pins=manifest,predictions=REG[d]['expected_vector_keys'],units=120)
    pin=put(dest/'global.json',dict(run=run.name,snapshot=snap,approval=authpin,
                                   stages=stagepins,units=units,audit=audit))
    print('BLIND FREEZE',pin,flush=True)

def summaries(run,d,out):
    """Pure diagnostics, no selection. Raw fitting traces are private to their producer."""
    import collections
    curves={}
    adapters=[]
    costs=[]
    strong=[]
    risk=[]
    for s in DOM:
        for phase,sch in parts(d,s):
            folder=jobdir(run/d,phase,s)
            for h in sch:
                doc=read_ledger(folder/f'ledger-{h}.gz')
                for key,info in doc['risk'].items():
                    risk.append([s,h,key,info['fits'],info['skipped'],info['valid_splits'],info['bridge']])
                for result in doc['fits']:
                    group,rep=result['tag'][:2]
                    if group=='full':
                        rep='seeds'
                    costs.append([s,h,str(result['tag']),result['seconds'],result['params'],
                                  len(result['curves']),*[result['solves'].get(k,0) for k in 'mjp']])
                    if h!=D0:
                        continue
                    for row in result['curves']:
                        dst=curves.setdefault((s,group,rep,row['epoch']),collections.defaultdict(list))
                        for key,v in row.items():
                            if key not in ('seconds','epoch') and isinstance(v,(float,int)):
                                dst[key].append(v)
            if D0 in sch:
                for item in read_ledger(folder/'strong.gz'):
                    strong.append(dict(source=s,seed=item['seed'],seconds=item['seconds'],**item['stats']['cost']))
                for t in DOM:
                    if t!=s:
                        adapters.extend(read_ledger(jobdir(run/d,phase,s,t)/'adapt.gz'))
    with (out/'strong_cost.csv').open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=sorted(strong[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(strong)
    with (out/'risk_cost.csv').open('x',newline='') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(['source','schedule','id','fits','skipped','valid_splits','bridge'])
        w.writerows(risk)
    cols=sorted(set().union(*(v.keys() for v in curves.values())))
    with (out/'source_curves.csv').open('x',newline='') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(['source','group','simulation','epoch',*cols])
        for key,row in sorted(curves.items()):
            def agg(field):
                a=row[field]
                return (min(a) if field=='min_val_cls' else sum(a)/len(a)) if a else 'NA'
            w.writerow([*key,*map(agg,cols)])
    with (out/'adapt_curves.csv').open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=sorted(adapters[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(adapters)
    with (out/'fit_cost.csv').open('x',newline='') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(['source','schedule','id','seconds','params','updates','m','j','p'])
        w.writerows(costs)


def read_ledger(path):
    import json
    return json.loads(gzip.decompress(path.read_bytes()))


def verify_labels(idx,labels,pins):
    need(set(labels)==set(idx)==set(DOM) and set(pins)==set(map(str,DOM)), 'label domains')
    for t,y in labels.items():
        need(digest(encode(dict(gids=idx[t],y=y.tolist())))==pins[str(t)],
             'class mapping or label drift')


def independent(card,run,d,stage,authpin,globalpin,out,stage_snapshot):
    reg=REG[d]
    spec=reg['inputs']
    label=tu.label_path(spec)
    gp=run/'freeze'/'global.json'
    stagefiles=[run/f'{k}.json' for k in ('pilot','main')]
    allowed=[gp,*stagefiles,REPO/reg['reference']['document'],*jobs.indexfiles(reg),label]
    for s in DOM:
        for phase,sch in parts(d,s):
            folder=jobdir(run/d,phase,s)
            allowed.extend(folder/f'ledger-{h}.gz' for h in sch)
            if D0 in sch:
                allowed.append(folder/'strong.gz')
            allowed.append(folder/'receipt.json')
            allowed.extend(jobdir(run/d,phase,s,t) for t in DOM if t!=s)
    audit=jobs.guard(reg,out,allowed,[run/d/f'y{s}'/'private' for s in DOM],label=True)
    need(sha(gp)==globalpin,'freeze receipt')
    lock=read(gp)
    need(set(lock['units'])==set(IDS) and lock['approval']==authpin and lock['run']==run.name
         and lock['snapshot']==stage_snapshot,
         'global identity')
    phases={k:check_phase(run,k,pin,authpin) for k,pin in lock['stages'].items()}
    blocks,manifest=catalogue(run,d,phases,False)
    need(manifest==lock['units'][d]['pins'],'joint seal changed')
    for s in DOM:
        for phase,sch in parts(d,s):
            src=jobdir(run/d,phase,s)
            need(sha(src/'receipt.json')==phases[phase]['sources'][f'{d}-{s}'],'source pin')
            files=read(src/'receipt.json')['files']
            if D0 in sch:
                need(sha(src/'strong.gz')==files['strong.gz'],'strong ledger changed')
            for h in sch:
                p=src/f'ledger-{h}.gz'
                need(sha(p)==files[p.name],'ledger changed')
    import numpy as np
    from v28_score import score_unit
    idx=partition(reg)
    # First opening of the full target labels, after re-checking the release and all local pins.
    all_y=np.asarray(tu.split_labels(label,list(range(spec['graphs'])),spec['graphs'])['y'])
    labels={t:all_y[idx[t]] for t in DOM}
    verify_labels(idx,labels,phases['pilot']['inputs'][d]['labels'])
    label_pin=sha(label)
    dest=out/'tables'
    score_unit(blocks,labels,dest,reference=reg['reference'])
    summaries(run,d,dest)
    need(sha(label)==label_pin,'label revision')
    put(out/'receipt.json',dict(action=stage,audit=audit,global_freeze=globalpin,
            dataset=d,label_pin=label_pin,files=stamps(dest)))


def run_score(run,stage,d,authpin,snap,expected):
    release,releasepin=protected('V28_RELEASE')
    globalpin=release['global_freeze']
    need(globalpin==expected and release['approval']==authpin and release['snapshot']==snap
         and release['run_id']==run.name and release['score_authorized'] is True
         and set(release['datasets'])==set(IDS)
         and globalpin==sha(run/'freeze'/'global.json'),'independent release')
    dest=run/d/stage
    dest.mkdir()
    dispatch(independent,[(run,d,stage,authpin,globalpin,dest,snap)])
    record=read(dest/'receipt.json')
    header='SCORED'
    if stage=='verify':
        other=run/d/'score'
        first=read(other/'receipt.json')
        need(first['action']=='score' and all(record[k]==first[k]
             for k in ('dataset','files','global_freeze','label_pin'))
             and stamps(other/'tables')==record['files'],'independent byte verification')
        header='INDEPENDENT VERIFY'
    print('RELEASE',d,releasepin,'receipt',sha(dest/'receipt.json'),flush=True)
    suffix=' rescored=True' if stage=='verify' else ''
    print(f'{header} {globalpin} units=120 predictions=140439000{suffix}',flush=True)


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['snapshot','preflight','pilot','bulk','freeze','score','verify','select','automatic'])
    p.add_argument('--dataset',default=os.getenv('GRAPHCPF_DATASET'),choices=IDS)
    p.add_argument('--gpu-index',default='0,1')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--snapshot')
    p.add_argument('--digest-dir',type=Path)
    p.add_argument('--pilot-pin')
    p.add_argument('--main-pin')
    p.add_argument('--blind-sha256')
    return p.parse_args()


def main():
    args=parse()
    spec=snapshot()
    stage=args.action
    if stage=='snapshot':
        print(encode(spec).decode().strip())
        return
    if stage=='preflight':
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as td:
            selected=[args.dataset] if args.dataset else IDS
            tasks=[]
            for d in selected:
                path=Path(td)/d
                path.mkdir()
                tasks.append((d,path,True))
            dispatch(jobs.prepare,tasks,width=3)
        print('INPUT CHECK OK',spec['snapshot'])
        return
    doc,authpin=protected('V28_APPROVAL')
    run=external(os.environ['V28_ROOT'])
    need(args.snapshot==spec['snapshot'],'snapshot')
    approval(doc,spec,stage,run,os.environ['V28_SESSION'])
    need(args.digest_dir is None or external(args.digest_dir)==run/args.dataset/'score',
         'receipt scope')
    if stage=='select':
        record,_=protected('V28_VERIFIED')
        need(not args.dataset and record['snapshot']==spec['snapshot']
             and record['approval']==authpin and record['run_id']==run.name
             and record['global_freeze']==sha(run/'freeze'/'global.json'),
             'all units verified for this run')
        dest=run/'selection'
        dest.mkdir()
        runtime(None,dest)
        allowed=[run/d/stage for d in IDS for stage in ('score','verify')]
        denied=[tu.label_path(REG[d]['inputs']) for d in IDS]+[
            run/d/f'y{s}'/'private' for d,s in ALL]
        tu.restrict(allowed,[dest],denied)
        from v28_selection import aggregate
        print('UNIFORM',aggregate(run,dest,record['global_freeze'],record['verification_pins']))
        return
    if stage in ('score','verify'):
        need(args.dataset in IDS,'score by unit')
        run_score(run,stage,args.dataset,authpin,spec['snapshot'],args.blind_sha256)
        return
    need(not args.dataset and stage!='automatic','use joint six-unit protocol')
    if stage=='freeze':
        freeze(run,authpin,dict(pilot=args.pilot_pin,main=args.main_pin),spec['snapshot'])
        return
    indices=list(map(int,args.gpu_index.split(',')))
    need(sorted(indices)==[0,1] and len(indices)==2,'dual GPU only')
    cards=[query_card(i) for i in indices]
    need(len({c['uuid'] for c in cards})==2 and
         all(c['name']==MODEL and c['total_mib']>=15000 for c in cards),'dual 4080 SUPER')
    need(1<=args.workers<=min(12,doc['max_workers']) and
         (stage!='pilot' or args.workers==1),'approved width')
    print('DEVICES',cards,'workers',args.workers,flush=True)
    if stage=='pilot':
        inputs=setup(run)
        pin=produce(run,inputs,'pilot',cards,1,authpin)
    else:
        pilot=check_phase(run,'pilot',args.pilot_pin,authpin)
        pin=produce(run,pilot['inputs'],'main',cards,args.workers,authpin,pilot)
    print('COMPLETED',stage,pin,flush=True)


if __name__=='__main__':
    os.umask(0o077)
    main()
