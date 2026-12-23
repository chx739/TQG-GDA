#!/usr/bin/env bash
# GraphCPF V23 | single GIN, no edge attributes, graph-level K=0.
# Python >=3.11, NumPy, torch>=2.2, scikit-learn. No network or automatic installation.
# From the repository root, for a small paired first run:
#   bash run_graphcpf_v23.sh smoke && bash run_graphcpf_v23.sh preflight
#   PROFILE=quick GPU=0 bash run_graphcpf_v23.sh all
#   PROFILE=sweep GPU=0 SHARD=0/2 bash run_graphcpf_v23.sh fit
#   PROFILE=sweep GPU=1 SHARD=1/2 bash run_graphcpf_v23.sh fit
#   PROFILE=sweep bash run_graphcpf_v23.sh score
#   PROFILE=confirm CONFIGS=main,weak GPU=0 bash run_graphcpf_v23.sh all
# Use PROFILE=main for the locked full 5-seed primary and three paired controls.
# Run from GraphCPF branch of chx739/TQG-GDA (V22.1 data APIs at 33825b6).
# bash run_graphcpf_v23.sh plan | smoke | preflight | fit | score | all
# PROFILE=main (default, five seeds), sweep (development, two), confirm (other three),
#         quick (one seed), mini (short IO test; never use for results)
# DATA=/root/autodl-tmp/datasets REPO=$PWD OUT=/root/autodl-tmp/graphcpf-v23
# Optional: GPU=0 SHARD=0/2 ... fit ; GPU=1 SHARD=1/2 ... fit ; ... score
# All shards share OUT and all settings except GPU and SHARD. One process per GPU.
# DATASETS=Mutagenicity,NCI1,PROTEINS SHIFTS=node,edge SOURCES=0,1,2,3 TARGETS=0,1,2,3
# CONFIGS=main,weak,strong SEEDS=3405,3406 INPUT=raw (or adj for a separate experiment)
# No target scores affect fitting. Results on the reused tasks are development results.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
if [[ -z "${PY:-}" ]]; then
  if [[ -x /root/miniconda3/envs/gda/bin/python ]]; then PY=/root/miniconda3/envs/gda/bin/python; else PY=python3; fi
fi
if [[ -n "${DEPS:-}" ]]; then export PYTHONPATH="$DEPS${PYTHONPATH:+:$PYTHONPATH}"; fi
if [[ -n "${GPU:-}" ]]; then export CUDA_VISIBLE_DEVICES="$GPU"; fi
exec "$PY" -B - "$0" "$@" <<'PY_V23'
import sys,os,json,math,csv,io,hashlib,time,copy,tempfile,itertools
from pathlib import Path
from collections import deque
from statistics import mean
def need(c,m):
    if not c: raise ValueError(m)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def sig(x):return hashlib.sha256(js(x).encode()).hexdigest()
def put(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(b); name=f.name
    try:os.replace(name,p)
    finally:Path(name).unlink(missing_ok=True)
def save(p,data):put(p,(js(data)+'\n').encode())
def read(p):return json.loads(p.read_text())
def csvout(p,rows):
    b=io.StringIO();w=csv.DictWriter(b,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    put(p,b.getvalue().encode())
E=os.environ
HERE=Path(sys.argv[1]).resolve()
MODE=sys.argv[2] if len(sys.argv)>2 else 'plan'
need(len(sys.argv)<=3 and MODE in ['plan','preflight','smoke','fit','score','all'],'use plan, smoke, preflight, fit, score or all')
PROFILE=E.get('PROFILE','main')
need(PROFILE in ['main','sweep','quick','confirm','mini'],'PROFILE')
INPUT=E.get('INPUT','raw')
need(INPUT in ['raw','adj'],'INPUT must be raw or adj')
def seq(key,default,cast=str,valid=None):
    val=[cast(z.strip()) for z in E.get(key,','.join(map(str,default))).split(',')]
    need(val and len(val)==len(set(val)) and (valid is None or set(val)<=set(valid)),key)
    return val
DATASETS=['Mutagenicity','NCI1','PROTEINS'];SHIFTS=['node','edge']
dslist=seq('DATASETS',DATASETS,valid=DATASETS);shlist=seq('SHIFTS',SHIFTS,valid=SHIFTS)
ss=seq('SOURCES',range(4),int,range(4));tt=seq('TARGETS',range(4),int,range(4))
pairs=[(s,t) for s in ss for t in tt if s!=t]
need(pairs,'no non-self transfer')
seeds=seq('SEEDS',dict(main=range(3405,3410),quick=[3405],mini=[3405],sweep=[3405,3406],confirm=[3407,3408,3409])[PROFILE],int)
need(all(0<=s<2**31 for s in seeds),'seeds')
# epochs, warm-up, lr, dropout. All employ global source class weights.
REC={'r0':(75,25,0.0005,0.15),'r1':(45,15,0.001,0.15),
     'r2':(100,35,0.0005,0.25),'r3':(75,25,0.001,0.15)}
# recipe id, transfer weight, L2 radius of the gain intervention, logit radius.
CFG={'main':('r0',0.15,0.50,0.25),'weak':('r0',0.05,0.50,0.25),
     'strong':('r0',0.40,0.50,0.25),'small':('r0',0.15,0.25,0.25),
     'wide':('r0',0.15,0.80,0.25),'tight':('r0',0.15,0.50,0.10),
     'short':('r1',0.15,0.50,0.25),'long':('r2',0.15,0.50,0.25),
     'fast':('r3',0.15,0.50,0.25)}
if PROFILE=='mini':REC={k:(3,1,lr,drop) for k,(_,__,lr,drop) in REC.items()}
configs=seq('CONFIGS',list(CFG) if PROFILE=='sweep' else ['main'],valid=CFG)
controls=E.get('CONTROLS','all' if PROFILE in ['quick','mini','main','confirm'] else 'main')
need(controls in ['all','main','off'],'CONTROLS')
recipes=list(dict.fromkeys(CFG[c][0] for c in configs))
def arms(r):
    yield ('source','src')
    for c in configs:
        if CFG[c][0]!=r:continue
        yield c,'target'
        if controls=='all' or (controls=='main' and c=='main'):
            yield c,'proxy'
            yield c,'iso'
REPO=Path(E.get('REPO','.')).resolve();BASE=REPO/'experiments/GraphCPF-v22-1'
DATA=Path(E.get('DATA','/root/autodl-tmp/datasets')).resolve()
OUT=Path(E.get('OUT','/root/autodl-tmp/graphcpf-v23')).resolve()
ii,nn=map(int,E.get('SHARD','0/1').split('/'))
need(0<=ii<nn and (nn==1 or MODE=='fit'),'SHARD=i/n (0-based) only on fit; score on merged data')
spec=dict(version='v23.0',runner=sha(HERE),profile=PROFILE,input=INPUT,configs={c:CFG[c] for c in configs},
          recipes={r:REC[r] for r in recipes},datasets=dslist,shifts=shlist,seeds=seeds,
          pairs=pairs,controls=controls,units='paired source seed; ordered directions',K=0)
RID=PROFILE+'-'+INPUT+'-'+sig(spec)[:12]
ROOT=OUT/RID
jobs=[(ds,sh,s,se,r) for ds,sh,s,se,r in itertools.product(dslist,shlist,ss,seeds,recipes) if any(t!=s for t in tt)]
def count(s,r):return sum(len([t for t in tt if t!=s]) if a in ('target','iso') else 1 for _,a in arms(r))
if MODE=='plan':
    print(json.dumps(spec,indent=2));print('OUTPUT',ROOT)
    print('warmup jobs',len(jobs),'continuations',sum(count(s,r) for _,_,s,_,r in jobs),
          'predictions',len(dslist)*len(shlist)*len(pairs)*len(seeds)*sum(len(list(arms(r))) for r in recipes))
    print('each src/proxy fit reused across destinations for the same source, seed and setting')
    sys.exit()
need(sys.version_info>=(3,11),'Python >=3.11 required by V22.1 data API')
import numpy as np
if MODE!='smoke':
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
if MODE!='score':
    import torch
    import torch.nn as nnm
    import torch.nn.functional as F
    device=torch.device(E.get('DEVICE','cuda:0' if torch.cuda.is_available() else 'cpu'))
    need(hasattr(torch,"segment_reduce"),"requires torch.segment_reduce")
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    if MODE=='preflight':torch.empty(1,device=device)
    print('torch',torch.__version__,device,flush=True)
else:nnm=type('NoTorch',(),dict(Module=object))
FILES={'v221_approval.py':'ea246a508e83856f1cadf48a6d08d9a8ee031e3372274b93425b04c2985c3384',
       'v221_role.py':'89f9f1c10bba2e0e8a02882a29ce178b8246d3b079e887d752f509930acdb8e8'}
if MODE!='smoke':
    for name,h in FILES.items():
        path=BASE/'src'/name
        need(path.is_file() and sha(path)==h,'expected GraphCPF-v22-1 @ 33825b6: '+str(path))
    sys.path.insert(0,str(BASE/'src'))
    import v221_role as tu
def register(ds,sh):
    p=BASE/'datasets'/(ds+'_'+sh)/'plan.json'
    r=read(p);inp=dict(r['inputs'],raw_root=str(DATA/ds))
    need(inp['tu_dataset']==ds and r['K']==0 and r['dataset']==ds+'_'+sh,'plan mismatch')
    return inp,tu.indices(r),r['comparator'],sha(p)
def structural(g):
    # Optional input only: degree transforms + shortest alternate path around each edge.
    n=len(g['nodes']);adj=[[] for _ in range(n)]
    for i,j in g['edges']:adj[i].append(j);adj[j].append(i)
    x=np.zeros((n,6),np.float32)
    for i,u in enumerate(adj):x[i,:2]=math.log1p(len(u)),1/(1+len(u))
    for i,j in g['edges']:
        q=deque([(i,0)]);seen={i};dist=0
        while q and not dist:
            u,d=q.popleft()
            if d==5:continue
            for v in adj[u]:
                if v in seen or (u==i and v==j):continue
                if v==j:dist=d+1;break
                seen.add(v);q.append((v,d+1))
        if dist:x[[i,j],dist]+=1
    x[:,2:]=np.log1p(x[:,2:])
    return x
def rawgraphs(rows):
    out=[]
    for g in rows:
        n=len(g['nodes']);edges=sorted({(a,b) for i,j in g['edges'] if i!=j for a,b in ((i,j),(j,i))})
        dst,src=np.asarray(edges,dtype=np.int64).reshape(-1,2).T
        arr=np.array([np.nan if v is None else v for v in g['attr']],dtype=float)
        need(len(arr)==n and n>0,'invalid nodes')
        out.append((g['nodes'],arr,src,np.bincount(dst,minlength=n),structural(g) if INPUT=='adj' else None))
    return out
def encoder(gs):
    voc={t:k+1 for k,t in enumerate(sorted(set(t for g in gs for t in g[0])))}
    x=np.concatenate([g[1] for g in gs]);x=x[np.isfinite(x)]
    m,sd=(float(x.mean()),float(x.std()) or 1.) if len(x) else (0.,1.)
    return voc,m,sd
def enc(gs,stat):
    voc,m,sd=stat;out=[]
    for nodes,val,src,deg,ex in gs:
        missing=~np.isfinite(val)
        a=np.stack([np.where(missing,0.,(val-m)/sd).clip(-4,4),missing],1).astype('f')
        if ex is not None:a=np.column_stack((a,ex))
        out.append((np.array([voc.get(t,0) for t in nodes],dtype=np.int64),a,src,deg))
    return out
def pack(gs,idx=None):
    if idx is not None:gs=[gs[i] for i in idx]
    typ,val,src,deg=zip(*gs);n=np.array(list(map(len,typ)),dtype=np.int64);off=n.cumsum()-n
    return tuple(torch.as_tensor(a,device=device) for a in
          (np.concatenate(typ),np.concatenate(val),np.concatenate([u+k for u,k in zip(src,off)]),
           np.concatenate(deg),n,np.repeat(np.arange(len(n)),n)))
def seg(x,lens):return torch.segment_reduce(x,'sum',lengths=lens,unsafe=True)
D=128;L=3;K=4;P=L*K
class Model(nnm.Module):
    def __init__(self,v,nfeat,drop):
        super().__init__()
        self.token=nnm.Embedding(v+1,D,padding_idx=0)
        self.attr=nnm.Linear(nfeat,D)
        self.eps=nnm.Parameter(torch.zeros(L))
        self.layers=nnm.ModuleList([nnm.Sequential(nnm.Linear(D,D),nnm.ReLU(),nnm.Dropout(drop),
            nnm.Linear(D,D),nnm.LayerNorm(D)) for _ in range(L)])
        self.head=nnm.Linear(L*D,1)
    def forward(self,b,gain=None,fixed=False):
        typ,x,src,deg,sizes,gid=b;h=self.token(typ)+self.attr(x);states=[]
        if gain is not None:
            gate=gain.reshape(-1,L,K).repeat_interleave(D//K,dim=2)
            if len(gate)>1:gate=gate.index_select(0,gid)
        for l,layer in enumerate(self.layers):
            selfpart=(1+self.eps[l])*h
            neigh=seg(h.index_select(0,src),deg)
            p=selfpart+neigh
            if gain is not None:p=p+gate[:,l,:]*(neigh-selfpart)
            u=layer(p)
            h=F.relu(u if l==0 else u+0.5*h)
            states.append(h)
        z=seg(torch.cat(states,dim=1),sizes)/sizes.float().sqrt()[:,None]
        if fixed:return F.linear(z,self.head.weight.detach(),self.head.bias.detach()).flatten()
        return self.head(z).flatten()
def ce(z,y,w):return (F.binary_cross_entropy_with_logits(z,y,reduction='none')*w).mean()
def jac(model,b):
    gate=torch.zeros(len(b[4]),P,device=device,requires_grad=True)
    z=model(b,gate,True)
    return torch.autograd.grad(z.sum(),gate,create_graph=False)[0].detach()
def probe(ja,jt,w,rad,b,iso=False):
    # Small dense solve on CPU double precision for repeatability.
    ja,jt,w=[v.detach().double().cpu().numpy() for v in (ja,jt,w)]
    jt=jt-jt.mean(0)
    ga=(ja.T*w)@ja/w.sum();gt=jt.T@jt/len(jt)
    h=np.eye(P)*(b/rad)**2+ga
    c=np.linalg.cholesky(h)
    l=np.linalg.solve(c,np.eye(P));z=l@gt@l.T
    ev,v=np.linalg.eigh((z+z.T)*0.5)
    if ev[-1]<=1e-12:return torch.zeros(P,device=device)
    d=b*l.T@v[:,-1]
    if iso:d=np.linalg.norm(d)*np.linalg.eigh((gt+gt.T)*0.5)[1][:,-1]
    return torch.as_tensor(d,dtype=torch.float32,device=device)
def aux(model,A,B,U,wa,yb,wb,ref,rad,b,iso=False):
    model.eval()
    d=probe(jac(model,A),jac(model,U),wa,rad,b,iso)
    with torch.no_grad():
        z=model(B);p=model(B,d);m=model(B,-d)
        debt=(torch.maximum(ce(p,yb,wb),ce(m,yb,wb))-ce(z,yb,wb)).clamp_min(0)
        trust=b*b/(b*b+2*debt)
        # Query reference controls changes on source, including an intercept change.
        db=0.5*((p-z).square().mean()+(m-z).square().mean())
    z=model(U,fixed=True)
    p=model(U,d,True);m=model(U,-d,True)
    dt=0.5*((p-z).var(unbiased=False)+(m-z).var(unbiased=False))
    risk=trust*torch.log1p(dt/(b*b+db))
    std0=(ref.var(unbiased=False)+1e-6).sqrt()
    guard=F.relu(0.7-(z.var(unbiased=False)+1e-6).sqrt()/std0).square()
    model.train()
    return risk,guard,torch.stack((risk.detach(),guard.detach(),trust,dt.detach(),db,d.norm()))
def order(n,seed,ep):
    rng=np.random.default_rng([seed,ep,175])
    return np.array_split(rng.permutation(n),math.ceil(n/96))
def stream(n,seed):
    rng=np.random.default_rng([seed,371])
    while True:
        yield from rng.permutation(n)
def predict(model,gs):
    model.eval()
    with torch.no_grad():v=torch.cat([model(pack(gs[i:i+96])) for i in range(0,len(gs),96)])
    need(bool(torch.isfinite(v).all()),'non-finite prediction')
    return v.detach()
def lrstep(opt,lr,e,n):
    # Three-epoch linear warm-up and cosine tail, floor 0.1.
    for g in opt.param_groups:
        g['lr']=lr*min(1.,(e+1)/3.)*(0.55+0.45*math.cos(math.pi*e/max(1,n-1)))
def run_epochs(st,gs,y,w,seed,rec,start,end,arm='src',cfg=None,pool=None):
    model,opt,ema=st
    n,warm,lr,drop=rec
    use=arm!='src'
    if use:
        _,lam,rad,b=cfg
        ref=predict(model,pool)
        it=stream(len(pool),seed)
    log=[];seen=set()
    for ep in range(start,end):
        lrstep(opt,lr,ep,n);model.train()
        for ix in order(len(gs),seed,ep):
            opt.zero_grad(set_to_none=True)
            j=torch.as_tensor(ix,device=device)
            base=ce(model(pack(gs,ix)),y[j],w[j])
            loss=base
            if use:
                a,q,u=np.array_split(ix,3)
                need(len(u)>1,'need >= 6 graphs in source batch')
                if arm!='proxy':u=np.array(list(itertools.islice(it,len(u))))
                seen.update(u.tolist())
                ai,qi,ui=[torch.as_tensor(v,device=device) for v in (a,q,u)]
                risk,guard,stat=aux(model,pack(gs,a),pack(gs,q),pack(pool,u),
                                  w[ai],y[qi],w[qi],ref[ui],rad,b,arm=='iso')
                loss=base+lam*(risk+guard)
                log.append(stat)
            loss.backward()
            nnm.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for a1,x in zip(ema.parameters(),model.parameters()):a1.lerp_(x,0.04)
    if not use:return {}
    need(len(seen)==len(pool) or arm=='proxy' or PROFILE=='mini','target pass incomplete')
    return dict(observed=len(seen),**dict(zip(['risk','guard','trust','D_U','D_B','norm'],
        torch.stack(log).cpu().mean(0).tolist())))
def newmodel(v,nf,drop):
    m=Model(v,nf,drop).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=0.0005,weight_decay=0.0001,foreach=False)
    ema=copy.deepcopy(m).requires_grad_(False)
    return m,opt,ema
def startstate(gs,y,stat,seed,rec):
    torch.manual_seed(seed)
    st=newmodel(len(stat[0]),gs[0][1].shape[1],rec[-1])
    w=len(y)/(2*torch.bincount(y.long(),minlength=2).float()[y.long()])
    run_epochs(st,gs,y,w,seed,rec,0,rec[1])
    return st,w
def resume(st,gs,y,w,se,rec,arm,cfg,pool):
    # The warm-up model, optimizer buffers and EMA must stay paired across arms.
    st=copy.deepcopy(st)
    torch.manual_seed(se+73001)
    info=run_epochs(st,gs,y,w,se,rec,rec[1],rec[0],arm,cfg,pool)
    return st[2],info
def toy(n,offset=0):
    out=[]
    for i in range(n):
        k=2+i%7
        edges=[(u,u+1) for u in range(k-1)]
        if (i+offset)%3==0 and k>2:edges.append((0,k-1))
        if i==0:edges=[]
        out.append(dict(nodes=[(i+j+offset)%5 for j in range(k)],attr=[None]*k,edges=edges))
    return rawgraphs(out)
def smoke():
    global PROFILE
    PROFILE='mini'
    g=toy(36);s=encoder(g);x=enc(g,s);t=enc(toy(12,2),s)
    rec=(4,1,0.0005,0.15);seed=3405
    y=torch.arange(len(x),device=device).remainder(2).float()
    st,w=startstate(x,y,s,seed,rec);m=st[0];m.eval()
    b=pack(t);ja=jac(m,pack(x[:12]));jt=jac(m,b)
    q=probe(ja,jt,w[:12],0.5,0.25)
    bound=(ja@q).square().mean()+0.25*q.square().sum()
    need(q.norm()>0 and bound<=0.25**2+1e-5,'source bound')
    need(torch.allclose(m(b),m(b,torch.zeros_like(q)),atol=1e-6),'zero intervention')
    rev=jac(m,pack(t[::-1])).flip(0)
    need(torch.allclose(rev,jt,atol=1e-4,rtol=1e-4),'permutation')
    test,_,audit=aux(m,pack(x[:12]),pack(x[12:24]),b,w[:12],y[12:24],w[12:24],
                     predict(m,t),0.50,0.25)
    gg=torch.autograd.grad(test,[a[0].weight for a in m.layers]+[m.head.weight],allow_unused=True)
    norms=[float(i.norm()) for i in gg[:-1]]
    need(all(math.isfinite(f) and f>0 for f in norms) and gg[-1] is None,'target gradient')
    def trial(arm,cfg=CFG['main']):
        mo,info=resume(st,x,y,w,seed,rec,arm,cfg,x if arm=='proxy' else t)
        return predict(mo,t)
    src=trial('src')
    null=trial('target',('r0',0.,0.5,0.25))
    full=trial('target')
    need(torch.equal(src,null) and torch.equal(full,trial('target')),'zero-lambda/replay')
    need(not torch.equal(full,src) and not torch.equal(full,trial('proxy')),'input dependence')
    need(bool(torch.isfinite(trial('iso')).all()),'iso')
    print('SMOKE PASS',js(dict(target_gradients=norms,bound=float(bound),risk=float(test.detach()),
            paired_zero=True,replay=True,synthetic_only=True)))
if MODE=='smoke':smoke();sys.exit()
def pname(ds,sh,s,t,se,r,name,arm):
    return ROOT/'pred'/(ds+'_'+sh)/f'{s}-{t}'/str(se)/(r+'_'+name+'_'+arm+'.json')
def tgts(s):return [t for t in tt if t!=s]
def outputs(job):
    ds,sh,s,se,r=job
    return [(t,c,arm,pname(ds,sh,s,t,se,r,c,arm)) for c,arm in arms(r) for t in tgts(s)]
def marker(job):return ROOT/'ready'/('_'.join(map(str,job))+'.json')
def identity(job,idh,y,idx):
    return sig([RID,job,idh,y,idx])
def finished(job,key):
    p=marker(job)
    if not p.exists():return False
    d=read(p);need(d['key']==key,'source inputs changed; choose a new OUT')
    for t,c,a,z in outputs(job):
        need(z.exists() and sha(z)==d['files'].get(str(z.relative_to(ROOT))),'incomplete or changed prediction '+str(z))
    return True
def joinfit(job,idx,spec0,graphs,idh):
    ds,sh,s,se,r=job
    # Only the authorized source rows are decoded by the TU splitter during fit.
    label=tu.split_labels(tu.label_path(spec0),idx[s],spec0['graphs'])
    key=identity(job,idh,label,idx)
    if finished(job,key):print('reuse',job,flush=True);return
    print('fit',job,flush=True);begin=time.monotonic()
    stat=encoder(graphs[s]);gs=enc(graphs[s],stat);targets={t:enc(graphs[t],stat) for t in tgts(s)}
    y=torch.tensor(label['y'],dtype=torch.float32,device=device)
    st,w=startstate(gs,y,stat,se,REC[r]);files={}
    for name,arm in arms(r):
        group=arm in ['src','proxy']
        for dest in ([None] if group else tgts(s)):
            data=(None if arm=='src' else (gs if arm=='proxy' else targets[dest]))
            mo,info=resume(st,gs,y,w,se,REC[r],arm,CFG.get(name),data)
            for t in (tgts(s) if group else [dest]):
                p=pname(ds,sh,s,t,se,r,name,arm)
                z=predict(mo,targets[t]).cpu().tolist()
                save(p,dict(job=job,target=t,config=name,arm=arm,gids=idx[t],
                   classes=label['classes'],logit=z,info=info,key=key))
                files[str(p.relative_to(ROOT))]=sha(p)
    save(marker(job),dict(key=key,files=files,seconds=time.monotonic()-begin,
             device=str(device),torch=torch.__version__,numpy=np.__version__))
    print('done',job,round(time.monotonic()-begin,1),'s',flush=True)
def fit():
    for ds,sh in itertools.product(dslist,shlist):
        selected=[job for m,job in enumerate(jobs) if m%nn==ii and job[:2]==(ds,sh)]
        if not selected:continue
        inp,idx,_,idh=register(ds,sh)
        active=sorted({v for j in selected for v in [j[2],*tgts(j[2])]})
        g=tu.split_graphs(inp,{d:idx[d] for d in active})
        need(tu.label_path(inp).is_file(),'TU labels missing')
        graphs={j:rawgraphs(g[j]) for j in active}
        print(ds,sh,'preflight ok',list(map(len,graphs.values())),flush=True)
        if MODE=='preflight':continue
        for job in selected:joinfit(job,idx,inp,graphs,idh)
def metrics(y,z):
    y=np.asarray(y);z=np.asarray(z)
    need(y.shape==z.shape and np.isfinite(z).all(),'bad target vector')
    a=z>=0.
    return dict(ACC=100*float(np.mean(a==y)),AUROC=100*float(roc_auc_score(y,z)),
       BACC=100*float(balanced_accuracy_score(y,a)),NLL=float(np.mean(np.logaddexp(0,z)-y*z)))
def score():
    for job in jobs:
        need(marker(job).is_file(),'missing completed job '+str(job)+'; finish all shards before score')
        need(finished(job,read(marker(job))['key']),'incomplete job')
    # No target labels have been decoded for scoring before all predictions pass integrity checks.
    micro=[];directions=[];summary=[]
    for ds,sh in itertools.product(dslist,shlist):
        inp,idx,ref,idh=register(ds,sh)
        h=dict(zip(ref['directions_in_table_order'],ref['acc_percent_by_direction']))
        labels={v:tu.split_labels(tu.label_path(inp),idx[v],inp['graphs']) for v in set(ss+tt)}
        for r in recipes:
            for s,t in pairs:
                collect={}
                for se in seeds:
                    job=(ds,sh,s,se,r)
                    key=identity(job,idh,labels[s],idx)
                    for c,a in arms(r):
                        p=read(pname(ds,sh,s,t,se,r,c,a))
                        need(p['gids']==idx[t] and p['classes']==labels[t]['classes'] and
                             p['job']==list(job) and p['key']==key and p['target']==t and
                             (p['config'],p['arm'])==(c,a),'prediction/label mismatch')
                        res=metrics(labels[t]['y'],p['logit'])
                        if a=='src':base=res
                        res.update(dACC=res['ACC']-base['ACC'],dAUROC=res['AUROC']-base['AUROC'])
                        meta=dict(dataset=ds,shift=sh,recipe=r,config=c,arm=a,source=s,target=t)
                        micro.append(dict(**meta,seed=se,**res))
                        collect.setdefault((c,a),[]).append(res)
                for (c,a),vals in collect.items():
                    d={k:mean(x[k] for x in vals) for k in vals[0]};hv=h[f'{s}->{t}']
                    directions.append(dict(dataset=ds,shift=sh,recipe=r,config=c,arm=a,source=s,target=t,
                                     **d,DisRFM_H=hv,gap_H=d['ACC']-hv))
            for c,a in arms(r):
                z=[x for x in directions if (x['dataset'],x['shift'],x['recipe'],x['config'],x['arm'])==(ds,sh,r,c,a)]
                avg={k:mean(x[k] for x in z) for k in ['ACC','AUROC','BACC','NLL','dACC','dAUROC']}
                gap=avg['ACC']-ref['acc_percent_mean'] if len(pairs)==12 else mean(x['gap_H'] for x in z)
                def delta(other):
                    q=[x for x in directions if (x['dataset'],x['shift'],x['recipe'],x['config'],x['arm'])==(ds,sh,r,c,other)]
                    return avg['ACC']-mean(x['ACC'] for x in q) if a=='target' and q else ''
                wins=sum(x['dACC']>1e-7 for x in z);losses=sum(x['dACC']< -1e-7 for x in z)
                row=dict(dataset=ds,shift=sh,recipe=r,config=c,arm=a,directions=len(z),seeds=len(seeds),
                    **avg,vs_proxy=delta('proxy'),vs_iso=delta('iso'),gap_H=gap,wins=wins,
                    ties=len(z)-wins-losses,losses=losses,worst_dACC=min(x['dACC'] for x in z))
                summary.append(row)
                print(f"{ds:13} {sh:4} {r} {c:7} {a:6} ACC={avg['ACC']:.3f} d={avg['dACC']:+.3f} AUC={avg['AUROC']:.3f} gapH={gap:+.3f}")
    csvout(ROOT/'per_seed.csv',micro);csvout(ROOT/'directions.csv',directions);csvout(ROOT/'summary.csv',summary)
    print('DEVELOPMENT ONLY, no model or epoch selected from scores. See',ROOT)
if MODE=='preflight':fit();sys.exit()
ROOT.mkdir(parents=True,exist_ok=True)
manifest=ROOT/'plan.json'
if manifest.exists():need(js(read(manifest))==js(spec),'manifest mismatch')
elif MODE=='score':raise FileNotFoundError(manifest)
else:save(manifest,spec)
print('run',ROOT,flush=True)
if MODE in ('fit','all'):fit()
if MODE in ('score','all'):score()

PY_V23
