from pathlib import Path
import os,sys,hashlib,json,io,subprocess,time,tempfile,importlib.util
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from linear import fit,predict
from stats0 import evaluate
ROOT=Path(__file__).resolve().parents[4]
E=ROOT/'experiments'
M,N,P=E/'GraphCPF-pool-readout',E/'GraphCPF-NCI1',E/'GraphCPF-v8'
HERE=Path(__file__).resolve().parent
sbox=M/'src/graphcpf_protection.py'
spec=importlib.util.spec_from_file_location('box',sbox)
box=importlib.util.module_from_spec(spec)
spec.loader.exec_module(box)
DATA=['Mutagenicity','NCI1','PROTEINS']
man=[M/'reports/stage1b/blind_manifest.json',N/'reports/blind_manifest.json',P/'reports/PROTEINS-LP1/blind_manifest.json']
seals=['5d2c6c8c0407a5c7d77eae676f03d653587ffdc5e429b228fb2e70a6695a35e4','db9b3361e3ed566143b82ab3b281c766200b89e837bc1d0a5fe0475efea0cf1a','090ae6d579aa10a7408b4527ca8c1aadfdafc53db9021fee192c980864e454a2']
plans=[M/'configs/plan.json',N/'configs/plan.json',P/'datasets/PROTEINS-LP1/plan.json']
ph=['117f546bc8e735662c354f62e83c245dd319379a9a02889ee992227470dfa38c','36dbded1462d8ffcc288528ed137b61d77b05d68aab9e8effcbf17ef9275d195','a9af8864d4ae345250ecdc30c9fb580a147803ae5ed3f627cf94b82a0416110d']
def enc(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(v):return hashlib.sha256(v).hexdigest()
def digest(p):return sha(p.read_bytes())
def data(p,h):
    b=p.read_bytes()
    assert sha(b)==h and not p.is_symlink(),p
    return b
def write(p,v):
    assert not p.exists()
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(v);f.flush();os.fsync(f.fileno())
    os.replace(f.name,p)
    return sha(v)
def snapshot():
    return sha(enc({str(p):digest(p) for p in [HERE/n for n in ('design.md','run0.py','linear.py','stats0.py','assets.py')]+[sbox]}))
def setup(ds):
    i=DATA.index(ds)
    work=Path(os.environ[f"GRAPHCPF_{ds[0]}_WORK"])
    assert work.is_absolute() and work.is_dir()
    plan=json.loads(data(plans[i],ph[i]))
    mf=json.loads(data(man[i],seals[i]))
    ids=[]
    for j in range(4):
        k=f'data/idx_{ds}_{j}.npy'
        v=np.load(io.BytesIO(data(ROOT/k,plan['pins'][k])),allow_pickle=False)
        assert v.ndim==1 and v.dtype.kind in 'iu'
        ids.append(v.tolist())
    assert sorted(sum(ids,[]))==list(range([4337,4110,1113][i]))
    if i==0:
        lock=json.loads(data(M/'reports/stage1a/cv_lock.json',mf['stage1a_sha256']))
        paths=[work/f'source_labels/M{s}.json' for s in range(4)]
        h=[lock['sources'][str(s)]['label_sha256'] for s in range(4)]
    else:
        files=(json.loads(data(Path(os.environ["GRAPHCPF_NCI1_RECEIPT"]),mf['prepared']))['files'] if i==1 else mf['files'])
        keys=[(f'labels/N{s}/source.json' if i==1 else f'shard{s}/labels') for s in range(4)]
        paths=[work/k for k in keys]
        h=[files[k] for k in keys]
    raw=Path(plan['raw'])/(ds+'_graph_labels.txt')
    assert all((p.stat().st_mode&0o777)==0o600 for p in paths)
    return ids,paths,h,raw
def restrict(allow,deny,out):
    box.allow_reads(box.runtime_paths()+[out]+list(allow),[out],devices=[Path('/dev/null')])
    box.check_denied(deny)
    for p in allow:
        if p.is_file():
            with p.open('rb'):pass
def role(stage,ds,d,s,incoming,codehash):
    assert codehash==snapshot()
    ids,shards,shas,raw=setup(ds)
    out=d/(stage+str(s))
    out.mkdir(mode=0o700)
    if stage in ('source','blind','pre'):
        import assets,torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        paths=[assets.paths(ds,j) for j in range(4)]
        weights,graphs=paths[s]
        assert len(graphs)==4
        if stage=='pre':
            # No access to class files in any raw dataset or historical shard.
            allow=[p for a,b in paths for p in a+b]+assets.extra(ds)
            restrict(allow,shards+[raw],out)
            assert assets.check(ds)['blind_sha256']==seals[DATA.index(ds)]
            for p in allow: assert p.is_file()
            print(sha(enc({str(p):digest(p) for p in allow})))
            return
        src=d/f'source{s}/weights.json'
        allow=list(weights)+assets.extra(ds)
        deny=[raw]+[p for j,p in enumerate(shards) if stage=='blind' or j!=s]
        if stage=='source':
            allow.extend([graphs[s],shards[s]])
            deny.extend([p for t,p in enumerate(graphs) if t!=s])
        else:
            allow.extend([src,*[p for t,p in enumerate(graphs) if t!=s]])
        for j,(a,b) in enumerate(paths):
            if j!=s:deny.extend(p for p in a if p not in allow)
        restrict(allow,deny,out)
        if stage=='source':
            shard=json.loads(data(shards[s],shas[s]))
            assert shard['ids']==ids[s] and shard.get('source',s)==s
            y=np.asarray(shard.get('labels',shard.get('y')))
            assert y.shape==(len(ids[s]),) and set(y)=={0,1}
            heads=[]
            for seed in range(3):
                row=assets.extract(ds,s,seed,s)
                assert np.array_equal(row['ids'],ids[s])
                heads.append(fit(row,y))
            payload=dict(ds=ds,s=s,heads=heads,commit=sha(enc(y.tolist())),shard=shas[s],snapshot=codehash)
            print(write(src,enc(payload)))
        else:
            q=json.loads(data(src,incoming))
            assert (q['ds'],q['s'],q['shard'],q['snapshot'])==(ds,s,shas[s],codehash)
            pred={}
            for seed in range(3):
                for t in range(4):
                    if s==t: continue
                    row=assets.extract(ds,s,seed,t)
                    assert np.array_equal(row['ids'],ids[t])
                    pred[f'{seed}-{t}']=predict(row,q['heads'][seed]).tolist()
            print(write(out/'predictions.json',enc(dict(ds=ds,s=s,source=incoming,commit=q['commit'],pred=pred))))
        return
    files=[d/f'blind{j}/predictions.json' for j in range(4)]
    blind=d/'freeze0/blind_manifest.json'
    score=d/'score0/scores.json'
    if stage=='freeze':
        restrict(files,shards+[raw],out)
        ready=json.loads(incoming)
    else:
        assert stage in ('score','verify')
        bh,_,sh=incoming.partition(':')
        box.allow_reads(box.runtime_paths()+[out]+files+[blind,raw]+([score] if stage=='verify' else []),[out],devices=[Path('/dev/null')])
        box.check_denied(shards)
        record=json.loads(data(blind,bh))
        assert (record['dataset'],record['snapshot'],record['asset_seal'],record['ids'])==(ds,codehash,seals[DATA.index(ds)],ids)
        ready=record['ready']
        if stage=='verify': original=data(score,sh)
    units=[];commits=[]
    for j,p in enumerate(files):
        u=json.loads(data(p,ready['blind'][j]))
        assert u['ds']==ds and u['s']==j and u['source']==ready['source'][j] and len(u['pred'])==9
        commits.append(u['commit'])
        for seed in range(3):
            for t in range(4):
                if j==t: continue
                ms=np.asarray(u['pred'][f'{seed}-{t}'])
                assert ms.shape==(13,len(ids[t])) and np.isfinite(ms).all()
                units.append(dict(s=j,t=t,seed=seed,m=ms))
    if stage=='freeze':
        print(write(blind,enc(dict(dataset=ds,snapshot=codehash,asset_seal=seals[DATA.index(ds)],ids=ids,ready=ready,units=36,outputs=468))))
        return
    # Authorized evaluation only after all hashes, IDs and predictions validated
    box.allow_reads(box.runtime_paths()+[raw,out],[out],devices=[Path('/dev/null')])
    y=np.frombuffer(raw.read_bytes(),np.uint8).reshape(-1,2)
    assert len(y)==sum(map(len,ids)) and (y[:,1]==10).all()
    y=y[:,0].astype(int)-48-int(ds=='PROTEINS')
    assert set(y)=={0,1} and [sha(enc(y[g].tolist())) for g in ids]==commits
    for unit in units:unit['y']=y[ids[unit['t']]]
    result=enc(evaluate(units,prefix=ds[0]))
    if stage=='score':print(write(score,result))
    else:
        assert result==original
        print(write(out/'receipt.json',enc(dict(blind=bh,score=sh,units=36,predictions=468,rescored=True))))
def run(ds,d,h):
    assert h==snapshot()
    d.mkdir(mode=0o700)
    start=time.monotonic()
    ready={}
    def execute(stage,s=0,x=''):
        r=subprocess.run([sys.executable,'-B',str(HERE/'run0.py'),stage,ds,str(d),str(s),x,h],stdout=subprocess.PIPE,text=True,check=True)
        a=r.stdout.strip().splitlines()[-1]
        assert len(a)==64 and int(a,16)>=0
        print(ds,stage,s,a,round(time.monotonic()-start,2),flush=True)
        return a
    ready['assets']=execute('pre')
    for stage in ['source','blind']:
        with ThreadPoolExecutor(4) as pool:
            jobs=[pool.submit(execute,stage,j,ready['source'][j] if stage=='blind' else '') for j in range(4)]
            ready[stage]=[job.result() for job in jobs]
        print('SOURCE READY' if stage=='source' else 'BLIND COMPLETE',ds,flush=True)
    bh=execute('freeze',0,enc(ready).decode())
    print('BLIND FREEZE',ds,bh,flush=True)
    sh=execute('score',0,bh)
    execute('verify',0,bh+':'+sh)
    print('INDEPENDENT VERIFY',ds,bh,'units=36 predictions=468 rescored=True',flush=True)
if __name__=='__main__':
    os.umask(0o077)
    a,b,c,*args=sys.argv[1:]
    if a=='run':run(b,Path(c),*args)
    else:role(a,b,Path(c),int(args[0]),*args[1:])
