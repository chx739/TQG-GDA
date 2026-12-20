#!/usr/bin/env bash
# GraphCPF V17 - run from chx739/TQG-GDA GraphCPF. Does not edit the checkout.
# V3 source files pinned to c5fe9dd8f63a74848417450e6162fc395a7a21f8.
set -Eeuo pipefail
umask 077
mode=${1:-plan}
usage() {
cat <<'HELP'
bash run_graphcpf_v17.sh plan            # show the plan
bash run_graphcpf_v17.sh check           # CPU synthetic data only, no real labels
bash run_graphcpf_v17.sh smoke           # check + one synthetic 5x6 OOF/final replay
GPU=0 SHIFT=node PROFILE=quick bash run_graphcpf_v17.sh run
GPU=0,1 SHIFT=both SCOPE=proteins PROFILE=full bash run_graphcpf_v17.sh run
GPU=0,1 SHIFT=both SCOPE=all PROFILE=main bash run_graphcpf_v17.sh run
SCOPE=proteins (default) | all       all=Mutagenicity,NCI1,PROTEINS
SHIFT=node (default) | edge | both   one GPU runs both sequentially
PROFILE=main|quick (default)|full     1/5/14 target recipes + 3 controls + legacy V3
GPU=0 or GPU=0,1 (node,edge)         idle Linux NVIDIA GPUs, Landlock x86_64
WORKERS=2 (1..4 per GPU) HOURS=48    shared campaign deadline in hours
REPO=$PWD PY=/root/miniconda3/envs/gda/bin/python (fallback python3)
DEPS=/root/autodl-tmp/graphcpf-sota-deps DATA=/root/autodl-tmp/datasets
OUT=/root/autodl-tmp/graphcpf-v17    use an external writable folder
Always starts a new job. Each benchmark uses 4 sources, 12 directions and 5 final
seeds. Every configured shift and dataset freezes before any labels are scored.
No label-dependent training, stopping or recipe selection. See summary/SUMMARY.md.
HELP
}
[[ $# -le 1 ]] || { usage; exit 2; }
SCOPE=${SCOPE:-proteins}; SHIFT=${SHIFT:-node}; PROFILE=${PROFILE:-quick}
GPU=${GPU:-0}; WORKERS=${WORKERS:-2}; HOURS=${HOURS:-48}
case "$PROFILE" in main) arms=4;; quick) arms=8;; full) arms=17;; *) usage;exit 2;; esac
case "$SCOPE" in proteins) datasets=(PROTEINS);; all) datasets=(Mutagenicity NCI1 PROTEINS);; *) usage; exit 2;; esac
case "$SHIFT" in node|edge) shifts=("$SHIFT");; both) shifts=(node edge);; *) usage; exit 2;; esac
[[ $GPU =~ ^[0-9]+(,[0-9]+)?$ && $WORKERS =~ ^[1-4]$ && $HOURS =~ ^[1-9][0-9]{0,2}$ ]] || { usage; exit 2; }
IFS=, read -ra cards <<< "$GPU"
if (( ${#cards[@]} == 2 )); then
  [[ $SHIFT == both && ${cards[0]} != "${cards[1]}" ]] || { echo 'Two distinct GPUs require SHIFT=both.' >&2; exit 2; }
fi
case "$mode" in
  plan|-h|--help)
    usage
    printf '\n%s %s %s, primary=m35_w050_r100_e08, %s adapted member fits + unchanged V3.\n' "$SCOPE" "$SHIFT" "$PROFILE" "$(( arms*720*${#shifts[@]}*${#datasets[@]} ))"
    exit 0 ;;
  run|check|smoke) ;;
  *) usage; exit 2 ;;
esac
REPO=$(cd "${REPO:-$PWD}" && pwd -P)
SELF=$(realpath -- "$0")
[[ -d "$REPO/experiments/GraphCPF-sota-v3/src" ]] || { echo 'Set REPO to the GraphCPF checkout.' >&2; exit 2; }
if [[ -z ${PY:-} ]]; then
  PY=/root/miniconda3/envs/gda/bin/python
  [[ -x "$PY" ]] || PY=$(command -v python3)
fi
PY=$(command -v "$PY")
[[ $PY = /* ]] || PY=$(realpath "$PY")
if [[ $mode == run ]]; then
  DATA=$(cd "${DATA:-/root/autodl-tmp/datasets}" && pwd -P)
  OUT=${OUT:-/root/autodl-tmp/graphcpf-v17}
else
  OUT=${OUT:-${TMPDIR:-/tmp}/graphcpf-v17-check}
fi
mkdir -p -- "$OUT"
OUT=$(cd "$OUT" && pwd -P)
[[ "$OUT/" != "$REPO/"* ]] || { echo 'OUT must be outside the repository' >&2; exit 2; }
JOB=$(mktemp -d "$OUT/job_XXXXXXXX")
echo "JOB=$JOB"
trap 'echo "Stopped at line $LINENO. Logs kept in $JOB" >&2' ERR
export PYTHONPATH="${DEPS:-/root/autodl-tmp/graphcpf-sota-deps}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_CACHE_DISABLE=1
TTL=$((3600 * HOURS))
stage_lane() (
    local which=$1 lane="$JOB/$1"
    local code="$lane/snapshot/experiments/GraphCPF-v17"
    mkdir -p "$code/src" "$lane/logs" "$lane/runs"
    cd "$code"
cat > src/model17.py <<'GRAPHCPF17_0'
"""Training-only graph attribute completion with a frozen class-conditional source model."""
import numpy as np
from dataclasses import dataclass
from scipy.linalg import cho_factor, cho_solve

@dataclass
class View:
    graphs:list
    masks:list
    context:np.ndarray
    answer:np.ndarray

def tokens(gs, cfg, cuts):
    # Node codes are outcomes, never supplied for masked nodes to the GNN.
    for g in gs:
        n=len(g['x'])
        code=np.eye(cfg[0])[g['x']]
        if cfg[2]:
            code=np.column_stack((code,np.eye(4)[np.searchsorted(cuts,g['cont'][:,0],side='right')]))/np.sqrt(2.)
        degree=np.bincount(g['edges'][1],minlength=n).astype(float)
        u=np.tanh((degree-degree.mean())/max(1.,degree.std()))
        a=np.column_stack((code,code*u[:,None]))/np.sqrt(2.)
        topo=[(degree/(degree+3.)).mean(),u.std()]
        if cfg[1]:
            topo.extend(np.bincount(g['edge_type'],minlength=cfg[1])/max(1,len(g['edge_type'])))
        yield a,np.asarray(topo)

def view(gs,feats,rate,rng):
    masks=[]; ctx=[]; ans=[]
    for a,topo in feats:
        n=len(a)
        mask=np.zeros(n,bool)
        mask[rng.permutation(n)[:max(1,min(n-1,int(np.floor(n*rate+.5))))]]=True
        visible=a[~mask].mean(0) if not mask.all() else np.zeros(a.shape[1])
        # Center topology is known. No hidden labels or withheld attributes in ctx.
        masks.append(mask)
        ctx.append(np.r_[visible,topo])
        ans.append(a[mask].mean(0))
    return View(gs,masks,np.stack(ctx),np.stack(ans))

def experts(a,b,y,loo=False):
    # Shared and signed interaction ridge; exact row-deletion for a source control
    # conditional on the label-free normalization and the original ridge penalties.
    if loo and b is not a:
        raise ValueError("LOO expects the same ordered source view")
    n=len(y)
    mu=a.context.mean(0)
    sd=np.maximum(.1,a.context.std(0))
    def design(v):
        z=np.clip((v.context-mu)/sd,-3,3)/np.sqrt(len(sd))
        return np.column_stack((np.ones(len(z)),z))
    x=design(a); t=design(b); d=x.shape[1]
    Z=np.column_stack((x,x*(2*y[:,None]-1)))
    reg=np.r_[.0001,np.full(d-1,.025),.025,np.full(d-1,.10)]
    inv=cho_solve(cho_factor(Z.T@Z+n*np.diag(reg)), Z.T)
    w=inv@a.answer
    if loo:
        resid=(a.answer-Z@w)/np.maximum(1.e-10,1.-np.einsum('nd,dn->n',Z,inv))[:,None]
    def evaluate(sign):
        g=np.column_stack((t,sign*t))
        q=g@w
        if loo:
            q-=np.einsum('nd,dn->n',g,inv)[:,None]*resid
        return q
    return evaluate(-1),evaluate(1)

def problem(bk,gs,y,target,cfg,key,mask,kind):
    # One pack per source fold. No source held-out graphs, no target labels.
    src=(kind=='source')
    dst=gs if src else target
    cuts=np.quantile(np.concatenate([g['cont'][:,0] for g in gs]),[.25,.5,.75]) if cfg[2] else None
    fs=list(tokens(gs,cfg,cuts))
    ft=fs if src else list(tokens(dst,cfg,cuts))
    yy=np.random.default_rng(bk.seed(*key,0,'permute')).permutation(y) if kind=='perm' else y
    data=[]
    for j in range(4):
        rng=np.random.default_rng(bk.seed(*key,0,f'mask-{j}'))
        a=view(gs,fs,mask,rng)
        b=a if src else view(dst,ft,mask,rng)
        lo,hi=experts(a,b,yy,loo=src)
        pack=np.stack((b.answer,lo,hi),axis=1).astype('f4')
        if not np.isfinite(pack).all(): raise ArithmeticError('invalid expert')
        data.append((a.masks,b.masks,pack))
    return data

def loss(logits,pack):
    hidden,q0,q1=pack.unbind(1)
    d=q1-q0
    p=logits.sigmoid()[:,None]
    return .5*((q0+p*d-hidden).square().sum(1)/(.04+d.square().sum(1))).mean()

def train(bk,net,init,gs,y,target,cfg,device,key,recipe,cache):
    import torch
    from torch.nn import functional as F
    kind=recipe['kind']; rate=recipe['mask']; steps=recipe['epochs']
    dst=gs if kind=='source' else target
    # Same steps across arms. Only target cardinality sets the common budget.
    count=max((len(gs)+63)//64,(len(target)+63)//64)
    group=(key[2],key[3])
    ck=(group,rate,kind)
    if ck not in cache:
        cache[ck]=problem(bk,gs,y,dst,cfg,key[:4],rate,kind)
    pools=cache[ck]
    net.requires_grad_(False).eval()
    for layer in net.layers[1:]:
        layer.requires_grad_(True)
    ws=[v for v in net.parameters() if v.requires_grad]
    optimizer=torch.optim.AdamW(ws,lr=recipe['lr'],weight_decay=1e-4)
    ref=torch.as_tensor(init['w'],device=device,dtype=torch.float32)
    scale=float(init['scale'])
    def score(b,mask=None):
        h=net.nodes(b.x)
        if net.cont is not None:
            h=h+net.cont(b.cont)
        if mask is not None:
            h=h.masked_fill(mask[:,None],0.)
        edge=net.edge(b.edge_type) if net.edge is not None else None
        blocks=[]
        for layer in net.layers:
            h=bk.block(layer,h,b.edges,edge)
            blocks.append(bk.pool(h,b.graph,b.sizes))
        return torch.cat(blocks,1)@ref[:-1]/scale+ref[-1]
    rngS=np.random.default_rng(bk.seed(*key,'v17-source'))
    rngT=np.random.default_rng(bk.seed(*key,'v17-aux'))
    def indices(rng,n):
        if n<count: raise ValueError("too few graphs for matched batches")
        while True:
            yield from np.array_split(rng.permutation(n),count)
    sidx=indices(rngS,len(gs)); tidx=indices(rngT,len(dst))
    total=steps*count
    for it in range(total):
        I=next(sidx); J=next(tidx)
        a,b,pack=pools[(it//count)%len(pools)]
        src=bk.batch(bk.subset(gs,I),init['stats'],device)
        labels=torch.as_tensor(y[I],device=device,dtype=torch.float32)
        def hidden(m,idx):
            return torch.as_tensor(np.concatenate(bk.subset(m,idx)),device=device)
        s0=score(src)
        sm=score(src,hidden(a,I))
        ce=.5*(F.binary_cross_entropy_with_logits(s0,labels)+F.binary_cross_entropy_with_logits(sm,labels))
        dest=bk.batch(bk.subset(dst,J),init['stats'],device)
        tm=score(dest,hidden(b,J))/2.
        aux=loss(tm,torch.as_tensor(pack[J],device=device))
        optimizer.zero_grad(set_to_none=True)
        (ce+recipe['weight']*aux).backward()
        torch.nn.utils.clip_grad_norm_(ws,1.,error_if_nonfinite=True)
        optimizer.step()
    return net.eval().requires_grad_(False)
GRAPHCPF17_0
cat > src/settings17.py <<'GRAPHCPF17_1'
import itertools
PROFILE='__PROFILE__'
SCOPE='__SCOPE__'
SHIFT='__SHIFT__'
DATASETS=['PROTEINS'] if SCOPE=='proteins' else ['Mutagenicity','NCI1','PROTEINS']
PRIMARY='m35_w050_r100_e08'
def recipe(m=35,w=50,r=100,e=8,kind='target'):
    return dict(mask=m/100,weight=w/100,lr=r/1.e6,epochs=e,kind=kind)
def create():
    g={PRIMARY:recipe(),'src_completion':recipe(kind='source'),
       'shuffled_classes':recipe(kind='perm'),'source_ce':recipe(w=0,kind='source')}
    if PROFILE in ('quick','full'):
        axis=[(35,15,100,8),(35,150,100,8),(35,50,300,8),(50,50,100,8)]
        if PROFILE=='full':
            axis=list(itertools.product([35,50],[15,50,150],[100,300],[8]))
            axis.extend([(35,50,100,16),(35,50,300,16)])
        for m,w,r,e in axis:g[f'm{m}_w{w:03}_r{r:03}_e{e:02}']=recipe(m,w,r,e)
    return g
GRID=create()
GRAPHCPF17_1
cat > src/adapt17.py <<'GRAPHCPF17_2'
"""V17 adaptation and the unmodified V3 post-training rules."""
import io
import numpy as np
from . import model17 as aux
from . import methods_v3 as m
from .settings17 import GRID,PRIMARY

PRE='v3_pre'
EXTRA=tuple([PRE+'/fixed','v3_direct/fixed']+[name+suffix+'/fixed' for name in GRID for suffix in ('','_pre','_direct')])

def deploy(key,graphs,y,config,device,bank,target,t,load):
    from . import backbone_v3 as bk
    import torch
    # Run V3 once. Additional unshifted scores are calculated inside m.predict.
    base=list(bk.deploy(key,graphs,y,config,device,bank,target,t,load))
    for j,p,d in base:
        d['v17']={}
    for name,recipe in GRID.items():
        print('V17',key,t,name,flush=True)
        ranks={}
        def raw(role,j,statuses):
            group=f"{role}-{j}"
            split=bank['plan'][group].copy()
            R,V=split['R'],split['held']
            rr=bk.subset(graphs,R)
            valid=bk.subset(graphs,V)
            members=[]; ranks[group]=0; cache={}
            for mi in range(6):
                ky=(*key,role,j,mi)
                with np.load(io.BytesIO(load(f"{group}-{mi}.npz")),allow_pickle=False) as npz:
                    init={n:npz[n] for n in npz.files if n.startswith('net.') or n in ('w','scale','stats')}
                net=bk.Backbone(*config)
                net.load_state_dict({n[4:]:torch.from_numpy(z) for n,z in init.items() if n.startswith('net.')})
                net.to(device)
                net=aux.train(bk,net,init,rr,y[R],target,config,device,ky,recipe,cache)
                data=bk.refit(config,device,ky,rr+valid,y[R],net,init['stats'])
                if not all(np.isfinite(z).all() for z in data.values()) or data['solver_status'].any():
                    raise ArithmeticError('invalid adapted parameters')
                ranks[group]+=int(data['P'].shape[1]>=2)
                members.append(bk.replay(config,device,ky,data,target,t))
            offsets=np.stack([a['offset'] for a in members])
            split['theta']=m.answer_weights(m.transform(rr,split['dictionary']),m.expit(m.e6(offsets)),y[R]).tolist()
            result=m.branches(members,valid+target,y[R],len(target),statuses,split)
            if not np.isfinite(result).all():raise ArithmeticError('V17 branch')
            return np.asarray(V,int),result
        statuses=[]; folds=[]; uu=[]
        oof=np.empty((len(y),6))
        for j in range(5):
            V,rows=raw('oof',j,statuses)
            folds.append(V); oof[V]=rows[:len(V)]
            uu.append(rows[len(V):,1])
        m.validate_folds(folds,len(y))
        scales=[m.temperature(oof[:,i],y) for i in (0,1,5)]
        prior=m.bbse(m.expit(oof[:,1]*scales[1]),m.expit(np.stack(uu)*scales[1]),y,folds)
        b,bu=np.empty((2,len(y))); M=np.empty((len(y),5))
        for j,V in enumerate(folds):
            omitted=bank['plan'][f'oof-{j}']['local']['beta'] is None
            b[V],bu[V],M[V]=m.design(oof[V],scales,omitted)
        size=lambda gs:np.array([len(g['x']) for g in gs])
        mass=m.size_weights(size(graphs),size(target),folds,y)
        weights,err={},{}
        for method,cols in m.ACTIVE.items():
            weights[method],err[method]=m.fusion(b,bu,M,y,folds,cols,mass,statuses)
        common=dict(temperatures=scales,weights=weights,standard_errors=err,
                    prior=prior,oof_solvers=statuses)
        for j,p,d in base:
            final=[]
            _,rows=raw('final',j,final)
            omitted=bank['plan'][f'final-{j}']['local']['beta'] is None
            pred,changes=m.predict(rows,scales,weights,prior,omitted)
            p[name+'/fixed']=pred[m.STACK+'/fixed']
            p[name+'_pre/fixed']=pred[PRE+'/fixed']
            p[name+'_direct/fixed']=pred['v3_direct/fixed']
            d['v17'][name]=dict(**common,changes=changes,final_solvers=final,ranks=ranks)
    yield from base
GRAPHCPF17_2
cat > stage17.py <<'GRAPHCPF17_3'
from pathlib import Path
import sys, hashlib, json, shutil, ast
repo, root, script = (Path(v).resolve() for v in sys.argv[1:4])
profile,ttl,mode,shift,scope = sys.argv[4:]
src=root/'src'
v3=repo/'experiments'/'GraphCPF-sota-v3'
pins={
 'src/backbone_v3.py':'7250bffea1e8d7aaed51e372aaec6a3bac1f99fb5e21d84a5e60d0d32159cabd',
 'src/methods_v3.py':'7fbdd31336eb1f5f662a1f9770cd49c0053e28cc184eed3a7b2e9b0152437158',
 'src/landlock.py':'3c25c7132c1600ec8d95321ecf409cdc7f2870309f41c82c700a014eca7d2fa4',
 'src/pipeline_v3.py':'ef4c430b9a7236b0bd55ac7525b82c9bc6fca149207794ac8971084b463b8684'}
for name,digest in pins.items():
    blob=(v3/name).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=digest:
        raise SystemExit("V3 source mismatch: "+name+"; use GraphCPF c5fe9dd8f63a74848417450e6162fc395a7a21f8 (LF)")
    (root/name).write_bytes(blob)
shutil.copyfile(script,root/'run.sh')
def sub(body,old,new,count=1):
    if body.count(old)!=count:
        raise RuntimeError('unexpected V3 interface: '+old[:90])
    return body.replace(old,new)
q=src/'settings17.py'
q.write_text(q.read_text().replace('__PROFILE__',profile).replace('__SHIFT__',shift).replace('__SCOPE__',scope))
sys.path.insert(0,str(root))
from src.settings17 import GRID,PRIMARY,DATASETS
(root/'grid.json').write_text(json.dumps(dict(profile=profile,shift=shift,datasets=DATASETS,
                  primary=PRIMARY,grid=GRID),indent=2)+'\n')
p=src/'backbone_v3.py'
s=sub(p.read_text(),'    X, h, U = encode(net, graphs, stats, device)','''    return refit(config, device, key, graphs, y, net, stats)


def refit(config, device, key, graphs, y, net, stats):
    n=len(y)
    X, h, U = encode(net, graphs, stats, device)''')
p.write_text(s)
p=src/'methods_v3.py'
s=sub(p.read_text(),'        delta = shift(z, prior)','''        if name==STACK:
            predictions["v3_direct/fixed"]=probability(b).tolist()
            predictions["v3_pre/fixed"]=probability(z).tolist()
        delta = shift(z, prior)''')
p.write_text(s)
p=src/'pipeline_v3.py'
s=p.read_text()
s=sub(s,'from . import methods_v3 as methods','from . import methods_v3 as methods\nfrom . import adapt17 as ad\nfrom .settings17 import DATASETS,GRID,PRIMARY,SHIFT')
s=sub(s,'PINS = {ds:', 'DATA = {ds: DATA[ds] for ds in DATASETS}\nPINS = {ds:')
s=sub(s,'CODE.append(ROOT / "run.sh")','CODE.extend([ROOT/"run.sh",SRC/"settings17.py",SRC/"adapt17.py",SRC/"model17.py",ROOT/"grid.json",ROOT/"summary17.py"])')
s=sub(s,'for policy in ("fixed",))','for policy in ("fixed",)) + ad.EXTRA')
s=sub(s,'for j, pred, diagnostics in bank.deploy(', 'for j, pred, diagnostics in ad.deploy(')
s=sub(s,'and proof["outputs"] == 120','and proof["outputs"] == 60 * len(METHODS)')
s=sub(s,'and len(set(freezes.values())) == 3','and len(set(freezes.values())) == len(DATA)')
s=sub(s,'three blind freezes required','all configured blind freezes required')
s=sub(s,'nargs=3, metavar=("M_SHA", "N_SHA", "P_SHA")','nargs=len(DATA), metavar="SHA"')
s=sub(s,'        "RTX 4080 SUPER" in model','        bool(model)')
s=sub(s,'                validate_diagnostics(diag, bank, k, len(ids[t]), ranks)','''                validate_diagnostics(diag, bank, k, len(ids[t]), ranks)
                require(set(diag['v17'])==set(GRID),'V17 grid coverage')
                def check_shift(record,pre,post):
                    pr=np.asarray(obj["probabilities"][pre+"/fixed"])
                    po=np.asarray(obj["probabilities"][post+"/fixed"])
                    dc=record["changes"][methods.STACK]
                    require(int(np.sum((pr>=.5)!=(po>=.5)))==dc["flips"],"flip count")
                    expected=pr*np.exp(dc['delta'])/(1-pr+pr*np.exp(dc['delta']))
                    require(np.allclose(expected,po,atol=2e-12,rtol=0),"score replay")
                check_shift(diag,'v3_pre',methods.STACK)
                extra_shared={}
                for model,dd in diag['v17'].items():
                    rr=dd['ranks']
                    require(set(rr)==groups and all(0<=v<=6 for v in rr.values()),'rank count')
                    require(len(dd['temperatures'])==3 and all(.1<=a<=3 for a in dd['temperatures']),'V17 temperatures')
                    validate_diagnostics(dd,bank,k,len(ids[t]),rr)
                    check_shift(dd,model+'_pre',model)
                    extra_shared[model]={u:dd[u] for u in ('temperatures','weights','standard_errors','prior','oof_solvers','ranks')}
                if not k:
                    locked_extra=extra_shared
                require(locked_extra==extra_shared,'V17 shared OOF')''')
s=sub(s,'    result["prior"] = {}','''    result["prior"] = {}
    result["v17"]=dict(primary=PRIMARY,grid=GRID,shift=SHIFT)''')
s=sub(s,'# GraphCPF SOTA v3 ·','# GraphCPF V17 ·')
s=sub(s,'K=0 uses one fixed policy. Track 1 is v15_sota_v3 and Track 2 is stacked_sota_v3.',
        'K=0. Primary "+PRIMARY+". Track 1 in legacy columns is v15_sota_v3. Use summary/ for paired comparisons vs stacked_sota_v3. Prior table applies to legacy V3.')
s=s.replace('4500',ttl)
if shift=='node':
    node_map = {
        "idx_Mutagenicity_0.npy": ("node_Mutagenicity_0.npy", "b6804472907b37e130d0cbedc77de605318c33eee5db5195bb57c7133c75d3f1"),
        "idx_Mutagenicity_1.npy": ("node_Mutagenicity_1.npy", "3a5569c89e03b9ecb6f4be3bd1bc3b3f1750b40c8c09a4140adb5f10580e3733"),
        "idx_Mutagenicity_2.npy": ("node_Mutagenicity_2.npy", "b156a351074c0abd60dd4b7783ecc078ff6f243a61c5c64f63c481d718b2ddf9"),
        "idx_Mutagenicity_3.npy": ("node_Mutagenicity_3.npy", "6b2eded025bbc59a8f34943778266a7e023cc5d5257dfae74e2efa881e681af8"),
        "idx_NCI1_0.npy": ("node_NCI1_0.npy", "d7796128611b8ebec101e17ab38abe7f37d08db7ecea421276a31d8a7efd10c7"),
        "idx_NCI1_1.npy": ("node_NCI1_1.npy", "7427819476f78b84c3328eac5eb7d7d06c1e4750bdb3ea72ebef50e8012ac220"),
        "idx_NCI1_2.npy": ("node_NCI1_2.npy", "e4421d525fd3da5ab2932e60c313cc9af4705fc627aa35cc2c1490efe2068281"),
        "idx_NCI1_3.npy": ("node_NCI1_3.npy", "a7ca85c587b65a84588369d2f8b0b28c49689fda160819203c3cd22dfa14262d"),
        "idx_PROTEINS_0.npy": ("node_PROTEINS_0.npy", "fb97b2096be5a6fa9bd3834fc69d3b8f35cc0fc8107ceb3bcb8a9ef440e29182"),
        "idx_PROTEINS_1.npy": ("node_PROTEINS_1.npy", "db95f774f5470ac491d00c4c37941466ed9640529c12c0a904efc184a07f0e70"),
        "idx_PROTEINS_2.npy": ("node_PROTEINS_2.npy", "e5b33272dbb957eb206361460b3b2de7c21500c769249c236903350f2d46b183"),
        "idx_PROTEINS_3.npy": ("node_PROTEINS_3.npy", "fc225a2b964b703df9ee38720b61ced68a0186e88e0e2b0f7590ba93448fc349"),
    }
    import re
    for k, (nk, nh) in node_map.items():
        s, cnt = re.subn(rf'"{k}": "[0-9a-f]{{64}}"', f'"{nk}": "{nh}"', s)
        assert cnt == 1, (k, cnt)
    s = sub(s, '{"table": 22, "S": 74.68, "H": 74.32}', '{"table": 21, "S": 74.75, "H": 74.73}')
    s = sub(s, '{"table": 20, "S": 68.99, "H": 69.7}', '{"table": 19, "S": 69.82, "H": 70.49}')
    s = sub(s, '{"table": 18, "S": 73.73, "H": 75.38}', '{"table": 17, "S": 74.83, "H": 75.68}')
    s = sub(s, 'name.startswith("idx_")', 'name.startswith("node_")')
    s = sub(s, 'f"idx_{ds}_{s}.npy"', 'f"node_{ds}_{s}.npy"')
    s = sub(s, 'Edge Shift', 'Node Shift', s.count('Edge Shift'))
p.write_text(s)
for f in [*src.glob("*.py"),root/"summary17.py",root/"check.py"]:
    compile(f.read_text(),str(f),"exec")
def plans(z):
    return ast.literal_eval(next(n.value for n in ast.parse(z).body if isinstance(n,ast.Assign)
                       and getattr(n.targets[0],'id','')=='DATA'))
table=plans(s)
old=plans((v3/'src/pipeline_v3.py').read_text())
for ds in table:
    for f,d in old[ds]['pins'].items():
        if not f.startswith('idx_') or shift=='edge':
            assert table[ds]['pins'][f]==d
if mode=='run':
    folder=root.parents[1]/'data'
    folder.mkdir()
    for ds in DATASETS:
        for f,h in table[ds]['pins'].items():
            if f.endswith('.npy'):
                blob=(repo/'data'/f).read_bytes()
                if hashlib.sha256(blob).hexdigest()!=h:
                    raise ValueError("bad index "+f)
                (folder/f).write_bytes(blob)
print("V3 pins verified. Staged",shift, DATASETS, len(GRID),"adaptation arms, primary",PRIMARY,flush=True)
GRAPHCPF17_3
cat > summary17.py <<'GRAPHCPF17_4'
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
GRAPHCPF17_4
cat > check.py <<'GRAPHCPF17_5'
"""CPU smoke tests; only synthetic graphs. No real datasets/targets."""
import numpy as np,torch
from src import model17 as a, backbone_v3 as b, methods_v3 as m, pipeline_v3 as p, adapt17
from src.settings17 import GRID,PRIMARY,recipe
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
rng=np.random.default_rng(781)
def graphs(n,config):
    out=[]
    for i in range(n):
        size=5+i%7
        u=np.arange(size); v=np.roll(u,1)
        if i%2==0:
            u=np.r_[u,0]; v=np.r_[v,2]
        g=dict(x=rng.integers(config[0],size=size),edges=np.stack((np.r_[u,v],np.r_[v,u])))
        if config[2]: g['cont']=rng.standard_normal((size,1))
        if config[1]: g['edge_type']=np.tile(rng.integers(config[1],size=len(u)),2)
        out.append(g)
    return out
def features(g):
    a1={k:v.tolist() for k,v in g.items()}
    g['summary']=np.array(m.summary(a1))
    g['motifs']=m.motifs(a1); g['local']=m.local_counts(a1)
    return g
def test(cfg):
    gs=graphs(30,cfg); tt=graphs(27,cfg)
    y=np.arange(len(gs))%2
    key=('fixture',0,'oof',1,0)
    for kind in ('target','source','perm'):
        pa=a.problem(b,gs,y,tt,cfg,key[:4],.35,kind)
        assert pa[0][2].shape[0]==(len(gs) if kind=='source' else len(tt))
    pack=torch.tensor(pa[0][2])
    z0=torch.zeros(len(tt),requires_grad=True)
    eq=pack.clone(); eq[:,2]=eq[:,1]
    assert torch.autograd.grad(a.loss(z0,eq),z0)[0].abs().max()==0
    assert torch.autograd.grad(a.loss(z0,pack),z0)[0].abs().max()>1e-9
    # Modifying hidden categories must leave visible context untouched.
    cuts=np.array([-.5,0.,.5]) if cfg[2] else None
    def get(v):return a.view(v,list(a.tokens(v,cfg,cuts)),.35,np.random.default_rng(1))
    view=get(tt)
    other=[]
    for g,mask in zip(tt,view.masks):
        g={k:v.copy() for k,v in g.items()};g['x'][mask]=(g['x'][mask]+1)%cfg[0]
        if cfg[2]:g['cont'][mask]+=12.
        other.append(g)
    assert np.allclose(get(other).context,view.context) and not np.allclose(get(other).answer,view.answer)
    net,stats=b.train(gs,y,cfg,'cpu',1,51)
    x=b.encode(net,gs,stats,'cpu')[0]
    scale,w=b.head(x,y)
    snap={k:t.clone() for k,t in net.state_dict().items()}
    def adapt(dest,kind):
        net.load_state_dict(snap)
        a.train(b,net,dict(w=w,stats=stats,scale=scale),gs,y,dest,cfg,'cpu',key,recipe(e=2,kind=kind),{})
        return b.encode(net,gs,stats,'cpu')[0].copy()
    clean=adapt(tt,'target')
    assert all(torch.equal(v,snap[k]) for k,v in net.state_dict().items() if not k.startswith(('layers.1.','layers.2.')))
    assert np.isfinite(clean).all() and np.max(abs(x-clean))>1e-7
    assert np.array_equal(clean,adapt(tt,'target'))
    alt=graphs(len(tt),cfg)
    assert not np.allclose(clean,adapt(alt,'target'))
    assert np.array_equal(adapt(tt,'source'),adapt(alt,'source'))
    print('CPU feature, target dependence, source control, reproducibility OK',cfg)
if __name__=='__main__':
    for cfg in [(3,0,True),(14,3,False),(37,0,False)]: test(cfg)
    assert PRIMARY in GRID and len(p.METHODS)==4+3*len(GRID)
    assert len(p.DATA) in (1,3)
    print('CPU synthetic checks OK')
GRAPHCPF17_5
cat > harness.py <<'GRAPHCPF17_6'
from check import *
cfg=(3,0,True)
gs=list(map(features,graphs(34,cfg)))
tt=list(map(features,graphs(25,cfg)))
y=np.arange(len(gs))%2
key=('PROTEINS',0)
db={}
bank=b.source_bank(key,gs,y,list(range(len(y))),cfg,'cpu',1,db.__setitem__)
import json
bank=json.loads(p.dump(bank))
base=list(b.deploy(key,gs,y,cfg,'cpu',bank,tt,1,db.__getitem__))
for i in GRID: GRID[i]['epochs']=1
res=list(adapt17.deploy(key,gs,y,cfg,'cpu',bank,tt,1,db.__getitem__))
for k,(j,pred,d) in enumerate(res):
    assert set(pred)==set(p.METHODS)
    assert all(np.allclose(pred[f],v,atol=0,rtol=0) for f,v in base[k][1].items())
    assert set(d['v17'])==set(GRID)
    for name,dd in d['v17'].items():
        p.validate_diagnostics(dd,bank,k,len(tt),dd['ranks'])
        for label,pre,post in [(dd,name+'_pre',name),(d,'v3_pre',m.STACK)]:
            pr=np.asarray(pred[pre+'/fixed']);po=np.asarray(pred[post+'/fixed'])
            dc=label['changes'][m.STACK]
            assert int(np.sum((pr>=.5)!=(po>=.5)))==dc['flips']
            expected=pr*np.exp(dc['delta'])/(1-pr+pr*np.exp(dc['delta']))
            assert np.allclose(expected,po,atol=2e-12,rtol=0)
    p.dump(d)
print('PASS synthetic V3+V17 deployment, OOF and final 6 members per model, all arms',len(GRID))
GRAPHCPF17_6
    "$PY" -B stage17.py "$REPO" "$code" "$SELF" "$PROFILE" "$TTL" "$mode" "$which" "$SCOPE"
    cp grid.json "$lane/grid.json"
    "$PY" -B check.py | tee "$lane/logs/synthetic.log"
    if [[ $mode == smoke ]]; then "$PY" -B harness.py | tee "$lane/logs/replay.log"; fi
    sha256sum src/*.py run.sh check.py summary17.py stage17.py grid.json harness.py > "$lane/code.sha256"
)
for sh in "${shifts[@]}"; do stage_lane "$sh"; done
if [[ $mode != run ]]; then
  echo 'Checks completed on synthetic graphs. No real data access.'
  exit 0
fi
command -v nvidia-smi >/dev/null; command -v timeout >/dev/null
for gpu in "${cards[@]}"; do nvidia-smi -i "$gpu" >"$JOB/gpu-$gpu.log"; done
printf '%s\n' "$SCOPE $SHIFT $PROFILE $GPU $WORKERS $HOURS" > "$JOB/settings.txt"
export GRAPHCPF_START=$("$PY" -BS -c 'import time;print(time.time())')
campaign() (
  local sh=$1 gpu=$2 phase=$3 lane="$JOB/$1"
  cd "$lane/snapshot/experiments/GraphCPF-v17"
  part() {
    local ds=$1 verb=$2 remain
    shift 2
    local args=("$verb" --work-dir "$lane/runs/$ds")
    if [[ $verb != freeze ]]; then args+=(--dataset "$ds" --raw-dir "$DATA/$ds"); fi
    sha256sum --check --status "$lane/code.sha256"
    remain=$("$PY" -BS -c 'import sys,time; r=float(sys.argv[1])+int(sys.argv[2])-time.time()
if r<=0: raise SystemExit("campaign deadline expired")
print(r)' "$GRAPHCPF_START" "$TTL")
    echo "$(date -u +%FT%TZ) $sh $ds $verb"
    timeout --signal=KILL "$remain" "$PY" -Bu -m src.pipeline_v3 "${args[@]}" "$@" 2>&1 | tee "$lane/logs/$ds.$verb.log"
  }
  if [[ $phase == fit ]]; then
    "$PY" -B -c 'from src import pipeline_v3 as p; p.gpu_identity(int(__import__("sys").argv[1]))' "$gpu"
    for ds in "${datasets[@]}"; do part "$ds" preflight; done
    for ds in "${datasets[@]}"; do
      part "$ds" prepare-sources
      part "$ds" run --gpu-index "$gpu" --workers "$WORKERS" --sources 0,1,2,3
      part "$ds" freeze
    done
  else
    digests=()
    for ds in "${datasets[@]}"; do
      blind="$lane/runs/$ds.receipts/blind"
      digest=$(cat "$blind/blind.sha256")
      [[ "$digest" =~ ^[a-f0-9]{64}$ ]] || exit 1
      printf '%s  %s\n' "$digest" "$blind/$ds.json" | sha256sum --check -
      digests+=("$digest")
      for other in "${datasets[@]}"; do
        if [[ $ds != "$other" ]]; then
          dst="$lane/runs/$other.receipts/blind/$ds.json"
          [[ ! -e "$dst" ]] || exit 1
          cp -- "$blind/$ds.json" "$dst"
        fi
      done
    done
    for ds in "${datasets[@]}"; do
      part "$ds" score --freezes "${digests[@]}"
      part "$ds" verify --freezes "${digests[@]}"
      grep -F "INDEPENDENT VERIFY dataset=$ds rescored=True units=60 outputs=$((60*(4+3*arms)))" "$lane/logs/$ds.verify.log" > "$lane/logs/$ds.verified"
    done
  fi
  sha256sum --check --status "$lane/code.sha256"
)
if (( ${#cards[@]} == 2 )); then
  campaign node "${cards[0]}" fit & n_pid=$!
  campaign edge "${cards[1]}" fit & e_pid=$!
  ok=1; wait "$n_pid" || ok=0; wait "$e_pid" || ok=0
  [[ $ok == 1 ]] || { echo "One shift failed. No scoring." >&2; exit 1; }
else
  for sh in "${shifts[@]}"; do campaign "$sh" "${cards[0]}" fit; done
fi
for sh in "${shifts[@]}"; do
  for ds in "${datasets[@]}"; do
    blind="$JOB/$sh/runs/$ds.receipts/blind"
    printf '%s  %s\n' "$(cat "$blind/blind.sha256")" "$blind/$ds.json" | sha256sum --check -
  done
done
for sh in "${shifts[@]}"; do campaign "$sh" "${cards[0]}" score; done
"$PY" -B "$JOB/${shifts[0]}/snapshot/experiments/GraphCPF-v17/summary17.py" "$JOB" "${shifts[@]}" | tee "$JOB/summary.log"
echo "Verified results in $JOB/summary/"
