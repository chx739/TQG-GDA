"""Isolated workers. Source workers never mount target graphs; blind workers never mount labels."""
import csv
import gzip
import os
import pickle
import time
import zlib
from pathlib import Path

from v28_protocol import (CFG, ROOT, REPO, REG, SEEDS, REPS, DOM, D0, SCHEDULES,
                          HEADS, DEFAULT, device_for, digest, encode, need, ordered_ids,
                          partition, put, read, runtime, sha)
import v28_tu as tu


def key(h, i):
    return f'S{9*h+i:03}'


def dump(file, value):
    return put(file, zlib.compress(pickle.dumps(value, protocol=5), level=1))


def load(file, pin):
    # Only local, private, controller-pinned producer files can reach this decoder.
    buf=file.read_bytes()
    need(digest(buf)==pin, 'producer mismatch '+str(file))
    return pickle.loads(zlib.decompress(buf))


def guard(reg, work, paths, denied, card=None, label=False):
    runtime(card,work)
    if not label:
        denied = [tu.label_path(reg['inputs']),*denied]
    return tu.restrict(paths, [work], denied, card, work)


def indexfiles(reg):
    return sorted(REPO/k for k in reg['pins'] if k.endswith('.npy'))


def finish(out, identity, start, audit, files, **more):
    put(out/'receipt.json',dict(identity=identity, elapsed=time.monotonic()-start,
                                files=files, audit=audit, **more))


def prepare(card, d, out, check):
    started=time.monotonic()
    reg=REG[d]
    spec=reg['inputs']
    audit=guard(reg,out,[Path(spec['raw_root'])/k for k in reg['v19_raw_sha256']]+indexfiles(reg),[])
    from v28_strong import split_graphs
    idx=partition(reg)
    rows=tu.split_graphs(spec,idx)
    extra=split_graphs(reg,idx)
    for s in DOM:
        for base,rich in zip(rows[s],extra[s],strict=True):
            need(base['gid']==rich['gid'] and base['nodes']==rich['nodes'] and
                 base['edges']==sorted(map(tuple,rich['edges'])), 'raw graph mismatch')
    print('UNLABELLED',d,{i:len(v) for i,v in rows.items()},audit,flush=True)
    if not check:
        files={str(i):put(out/str(i),dict(base=v,strong=extra[i])) for i,v in rows.items()}
        finish(out,[d,'graphs'],started,audit,files)


def split(card, d, s, root, out):
    started=time.monotonic()
    reg=REG[d]
    spec=reg['inputs']
    labels=tu.label_path(spec)
    audit=guard(reg,out,[indexfiles(reg)[s],labels],[root/'graphs'/str(s)],label=True)
    ids=ordered_ids(reg,s)
    shard=tu.split_labels(labels,sorted(ids),spec['graphs'])
    y=dict(zip(shard['gids'],shard['y'],strict=True))
    pin=put(out/'private',dict(gids=ids,y=[y[g] for g in ids]))
    finish(out,[d,'source-labels',s],started,audit,{'private':pin})


def read_graphs(path,pin):
    import numpy as np
    need(sha(path)==pin,'graph pin mismatch')
    doc=read(path)
    rows=doc['base']
    graphs=[(np.asarray(r['nodes'],dtype=np.int64),
             np.asarray(r['edges'],dtype=np.int64).reshape(-1,2).T.copy()) for r in rows]
    return [r['gid'] for r in rows],graphs,doc['strong']


def random_halves(n,seed):
    import numpy as np
    rng=np.random.Generator(np.random.PCG64(seed))
    for _ in range(5):
        a=rng.permutation(n)
        yield np.sort(a[:n//2]),np.sort(a[n//2:])


def simulate(graphs,y,device,h,rep,kind,splits,patterns,log):
    import numpy as np
    import v28_source as src
    import v28_risk as risk
    step,lr,wd=SCHEDULES[h]
    seed=REPS[rep]['gin']
    ids=range(9) if rep=='R0' and kind=='random' else [4]
    ep={i:[[] for _ in range(5)] for i in ids}
    for fold,(a,b) in enumerate(splits):
        need(sorted([*a,*b])==list(range(len(graphs))), 'bad split')
        for side,(tr,hidden) in enumerate(((a,b),(b,a))):
            tag=[kind,rep,fold,side,seed]
            train_y=y[tr]
            if len(np.unique(train_y))!=2:
                log(tag,[],{},0,0,skip=True)
                continue
            start=time.monotonic()
            gt=[graphs[j] for j in tr]
            gb=[graphs[j] for j in hidden]
            state,curves=src.train(gt,train_y,seed,step,lr,wd,device,validation=True)
            sub=tuple(int(j) for j in tr)
            if sub not in patterns:
                patterns[sub]=src.fit_patterns(gt,train_y)
            base=src.prepare(gt,train_y,state,device,patterns=patterns[sub])
            before=src.fit_counts(base)
            frozen={}
            for i in ids:
                head=src.fit_head(base,*HEADS[i])
                if i==ids[0]:
                    batch=src.encode(head,gb,device)
                features=src.predict(head,batch,device)
                frozen[i]=risk.freeze_episode(features,full=(h==D0 and i==4))
            # Only now associate the held-out source labels with the completed actions.
            held=y[hidden]
            for i in ids:
                ep[i][fold].append((frozen[i],held))
            curves=src.validation_curves(curves,gb,held,device)
            cost={k:v-before[k] for k,v in src.fit_counts(base).items()}
            log(tag,curves,cost,state['params'],time.monotonic()-start,
                train_index=digest(encode(sub)),n_total=len(tr),pos_rate=float(train_y.mean()),
                min_val_cls=int(np.bincount(held,minlength=2).min()))
    return ep


def train_schedule(graphs,y,device,h,patterns,out,export,with_common):
    """Nine kernel/projection settings share one GIN. All label-derived diagnostics stay private."""
    import v28_source as src
    import v28_risk as risk
    step,lr,wd=SCHEDULES[h]
    for_log=[]
    def log(tag,curves,cost,params,elapsed,**kw):
        for_log.append(dict(tag=tag,curves=curves,solves=cost,params=params,seconds=elapsed,**kw))
    bundles=[{} for _ in range(9)]
    diagnostics={}
    for rep in REPS if h==D0 else ['R0']:
        random=simulate(graphs,y,device,h,rep,'random',
                        list(random_halves(len(graphs),REPS[rep]['split'])),patterns,log)
        for i,episodes in random.items():
            full=h==D0 and i==4
            b=risk.fit(episodes,full=full,bridge=full and rep=='R0')
            diagnostics[rep+'.'+key(h,i)]=b.pop('diagnostics',{})
            bundles[i][rep]=b
        del random
    hashes={f'risk-{h}':dump(export/f'risk-{h}',bundles)}
    if 'full' not in patterns:
        patterns['full']=src.fit_patterns(graphs,y)
    for seed in SEEDS:
        start=time.monotonic()
        state,curves=src.train(graphs,y,seed,step,lr,wd,device)
        base=src.prepare(graphs,y,state,device,patterns=patterns['full'])
        before=src.fit_counts(base)
        split_heads=[src.split_head(src.fit_head(base,*args)) for args in HEADS]
        if with_common and seed==SEEDS[0]:
            hashes['common']=dump(export/'common',[p[0] for p in split_heads])
        name=f'net-{h}-{seed}'
        hashes[name]=dump(export/name,[p[1] for p in split_heads])
        cost={k:v-before[k] for k,v in src.fit_counts(base).items()}
        log(['full',seed],curves,cost,state['params'],time.monotonic()-start,
            n_total=len(y),pos_rate=float(y.mean()))
    file=f'ledger-{h}.gz'
    private=put(out/file,gzip.compress(encode(dict(fits=for_log,risk=diagnostics)),compresslevel=3,mtime=0))
    return hashes,{file:private}


def train(card, d, s, root, out, schedules, graph_pin, y_pin, cached=None):
    start=time.monotonic()
    gp=root/'graphs'/str(s)
    shard=root/f'y{s}'/'private'
    audit=guard(REG[d],out,[gp,shard]+([cached[0]] if cached else []),[root/'graphs'/str(t) for t in DOM if t!=s]
                +[root/f'y{t}'/'private' for t in DOM if t!=s],card)
    import numpy as np
    import torch
    device=device_for(card)
    ids,graphs,rich=read_graphs(gp,graph_pin)
    need(sha(shard)==y_pin,'shard pin')
    data=read(shard)
    need(ids==data['gids'],'source order')
    y=np.asarray(data['y'],dtype=np.int64)
    export=out/'export'
    export.mkdir()
    patterns=load(*cached) if cached else {}
    models,private={},{}
    if D0 in schedules:
        import v28_strong as strong
        ledger=[]
        for seed in SEEDS:
            tick=time.monotonic()
            model,stats=strong.fit(rich,y,seed,device)
            name=f'strong-{seed}'
            models[name]=dump(export/name,model)
            ledger.append(dict(seed=seed,seconds=time.monotonic()-tick,stats=stats))
            del model
        private['strong.gz']=put(out/'strong.gz',gzip.compress(encode(ledger),mtime=0))
        print('STRONG',d,s,len(SEEDS),'sec',round(time.monotonic()-start,2),flush=True)
    for j,h in enumerate(schedules):
        tick=time.monotonic()
        m,p=train_schedule(graphs,y,device,h,patterns,out,export,j==0)
        models.update(m)
        private.update(p)
        print('TRAIN',d,s,h,j+1,len(schedules),'sec',round(time.monotonic()-tick,2),flush=True)
    cache_pin=None
    if schedules==[D0]:
        keep={'full'} | {tuple(map(int,tr)) for halves in random_halves(len(y),REPS['R0']['split']) for tr in halves}
        cache_pin=dump(out/'patterns',{k:v for k,v in patterns.items() if k in keep})
    finish(out,[d,'train',s,schedules],start,audit,private,model=models,cache_pin=cache_pin,graph=graph_pin,
           shard=y_pin,card=card,peak=torch.cuda.max_memory_allocated())

def archive_seed(heads, graphs, bundles, device, h, file, curve, frozen=None, strong=None):
    import v28_risk as risk
    import v28_source as src
    from v28_score import encode_block
    batch=src.encode(heads[0],graphs,device,frozen=frozen)
    lengths=[]
    with file.open('xb') as f:
        for i,head in enumerate(heads):
            sk=key(h,i)
            v=src.predict(head,batch,device)
            block=risk.select(v,bundles[i],source_key=sk,strong=strong if sk==DEFAULT else None)
            blob=encode_block(block,sk)
            f.write(blob)
            lengths.append(len(blob))
            if sk==DEFAULT:
                curve(block,v)
    return lengths


def blind(card,d,s,t,root,out,schedules,graph_pin,fitdir,fitpin):
    start=time.monotonic()
    gp=root/'graphs'/str(t)
    export=fitdir/'export'
    receipt=fitdir/'receipt.json'
    denied=[root/f'y{i}'/'private' for i in DOM]+[root/'graphs'/str(i) for i in DOM if i!=t]
    if schedules==[D0]:
        denied.append(fitdir/'patterns')
    audit=guard(REG[d],out,[gp,export,receipt],denied,card)
    import numpy as np
    import torch
    import v28_source as src
    import v28_score as score
    device=device_for(card)
    need(sha(receipt)==fitpin,'unexpected producer')
    meta=read(receipt)
    need(meta['identity']==[d,'train',s,schedules] and s!=t,'wrong producer')
    def model(name):
        return load(export/name,meta['model'][name])
    _,graphs,rich=read_graphs(gp,graph_pin)
    sizes=np.log([len(g[0]) for g in graphs])
    common=model('common')
    hashes,coordinates={},{}
    curves=[]
    frozen=None
    for h in schedules:
        tick=time.monotonic()
        bundles=model(f'risk-{h}')
        for seed in SEEDS:
            def curve(block,v):
                embed=src.embedding_stats(v['h'])
                for i,name in enumerate(score.CORE):
                    z=block['scores'][block['rank_ref'][i]]-block['threshold'][i]
                    corr=None if np.ptp(sizes)==0 or np.ptp(z)==0 else float(np.corrcoef(sizes,z)[0,1])
                    p10,p50,p90=np.percentile(z,[10,50,90])
                    curves.append(dict(source=s,target=t,seed=seed,method=name,
                        step='start' if name.startswith('B') else 'end',
                        embedding_origin='v28_gin',
                        p10=p10,p50=p50,p90=p90,std=z.std(),pred_pos_rate=np.mean(z>=0),
                        corr_log_size=corr,target_body_grad_norm=None,rel_body_movement=0,
                        **embed))
            rest=model(f'net-{h}-{seed}')
            heads=[src.join_head(c,r) for c,r in zip(common,rest,strict=True)]
            name=f'pack-{h}-{seed}'
            if frozen is None:
                frozen=src.target_basis(heads[0],graphs,device)
            strong_score=None
            if h==D0:
                import v28_strong as strong
                strong_score=strong.predict(model(f'strong-{seed}'),rich,device)
            coordinates[name]=archive_seed(heads,graphs,bundles,device,h,out/name,curve,frozen,strong_score)
            hashes[name]=sha(out/name)
        print('BLIND',d,s,t,h,'sec',round(time.monotonic()-tick,2),flush=True)
    if D0 in schedules:
        hashes['adapt.gz']=put(out/'adapt.gz',gzip.compress(encode(curves),mtime=0))
    finish(out,[d,'blind',s,t,schedules],start,audit,hashes,layout=coordinates,
           graph=graph_pin,producer=fitpin,card=card,peak=torch.cuda.max_memory_allocated())


def source_inventory(schedules):
    return ({f'strong-{seed}' for seed in SEEDS} if D0 in schedules else set()) | {'common'} | {f'risk-{h}' for h in schedules} | {
        f'net-{h}-{seed}' for h in schedules for seed in SEEDS}


def validate_receipt(path,identity,full=True):
    info=read(path/'receipt.json')
    need(info['identity']==identity and info['audit']['abi']>=1 and info['audit']['denied'],
         'role receipt '+str(path))
    role=identity[1]
    if role=='source-labels':
        need(not full and set(info['files'])=={'private'} and
             len(info['files']['private'])==64, 'source digest only')
    if role=='train':
        need(set(info['model'])==source_inventory(identity[-1]),'model keys')
        ledgers={f'ledger-{h}.gz' for h in identity[-1]}
        if D0 in identity[-1]:
            ledgers.add('strong.gz')
        need(set(info['files'])==ledgers,'ledger')
        need(bool(info['cache_pin'])==(identity[-1]==[D0]),'private pilot cache')
    if role=='blind':
        expected={f'pack-{h}-{seed}' for h in identity[-1] for seed in SEEDS}
        need(set(info['layout'])==expected and
             set(info['files'])==expected|({'adapt.gz'} if D0 in identity[-1] else set()), 'pack keys')
        for name,lens in info['layout'].items():
            need(len(lens)==9 and min(lens)>0 and sum(lens)==(path/name).stat().st_size,'truncated')
    if full:
        for folder,group in ((path,'files'),(path/'export','model')):
            for name,pin in info.get(group,{}).items():
                p=folder/name
                need(p.name==name and p.resolve()==p and sha(p)==pin,'changed object '+str(p))
    return info


def slices(folder,meta):
    d,_,s,t,schedules=meta['identity']
    for h in schedules:
        for seed in SEEDS:
            name=f'pack-{h}-{seed}'
            pos=0
            for i,size in enumerate(meta['layout'][name]):
                yield s,t,seed,key(h,i),(folder/name,pos,size)
                pos+=size
