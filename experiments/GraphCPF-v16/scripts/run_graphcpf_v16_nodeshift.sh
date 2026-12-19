#!/usr/bin/env bash
# GraphCPF V16 | runs on the Linux GPU host containing the GraphCPF checkout.
# No checkout edits. V3 src files are pinned to c5fe9dd8f63a74848417450e6162fc395a7a21f8.
set -Eeuo pipefail
umask 077
usage() {
  cat <<'HELP'
Usage (from chx739/TQG-GDA GraphCPF root)
  bash run_graphcpf_v16.sh plan
  bash run_graphcpf_v16.sh check       # stages code and synthetic tests only
  GPU=0 PROFILE=full bash run_graphcpf_v16.sh run
Options
  REPO=$PWD            GraphCPF checkout or detached worktree at c5fe9dd
  DATA=/root/autodl-tmp/datasets       raw TU dataset folders
  PY=/root/miniconda3/envs/gda/bin/python  (fallback python3)
  DEPS=/root/autodl-tmp/graphcpf-sota-deps  as in V3
  OUT=/root/autodl-tmp/graphcpf-v16   parent for unique run directories
  GPU=0 WORKERS=4 HOURS=12 PROFILE=full|quick
All three datasets freeze before any scoring. Full is 54 recipes, quick 8.
Both include the fixed primary r20_u100_l03_c40 and six controls.
V3 hardware contract: idle RTX 4080 SUPER, Linux x86_64 with Landlock.
HELP
}
MODE=${1:-plan}
case "$MODE" in
  plan|-h|--help) usage; exit 0 ;;
  check|run) ;;
  *) usage >&2; exit 2 ;;
esac
[[ $# -eq 1 ]] || { usage >&2; exit 2; }
REPO=$(cd "${REPO:-$PWD}" && pwd -P)
SELF=$(realpath -- "$0")
PROFILE=${PROFILE:-full}
GPU=${GPU:-0}
WORKERS=${WORKERS:-4}
HOURS=${HOURS:-12}
[[ $PROFILE == quick || $PROFILE == full ]] || exit 2
[[ $GPU =~ ^[0-9]+$ && $WORKERS =~ ^[1-4]$ && $HOURS =~ ^([1-9]|[1-9][0-9])$ ]] || exit 2
[[ -d "$REPO/experiments/GraphCPF-sota-v3/src" ]] || { echo "Set REPO to the GraphCPF checkout" >&2; exit 2; }
if [[ -z "${PY:-}" ]]; then
  PY=/root/miniconda3/envs/gda/bin/python
  [[ -x "$PY" ]] || PY=$(command -v python3)
fi
PY=$(command -v "$PY")
[[ "$PY" = /* ]] || PY=$(realpath "$PY")
if [[ $MODE == run ]]; then
  DATA=$(cd "${DATA:-/root/autodl-tmp/datasets}" && pwd -P)
  OUT=${OUT:-/root/autodl-tmp/graphcpf-v16}
else
  OUT=${OUT:-${TMPDIR:-/tmp}/graphcpf-v16-check}
fi
mkdir -p -- "$OUT"
OUT=$(cd "$OUT" && pwd -P)
[[ "$OUT/" != "$REPO/"* ]] || { echo "Use OUT outside the repository" >&2; exit 2; }
JOB=$(mktemp -d "$OUT/job_XXXXXXXX")
echo "JOB=$JOB"
trap 'echo "Stopped at line $LINENO. Logs kept in $JOB" >&2' ERR
CODE="$JOB/snapshot/experiments/GraphCPF-v16"
mkdir -p "$CODE/src" "$JOB/logs" "$JOB/runs"
export PYTHONPATH="${DEPS:-/root/autodl-tmp/graphcpf-sota-deps}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_CACHE_DISABLE=1
TTL=$((3600 * HOURS))
cd "$CODE"
printf '%s\n' "$PROFILE $GPU $WORKERS $TTL" > "$JOB/runtime.txt"
cat > src/rank16.py <<'RANK16_PY'
"""V16 scoring on frozen V3 streams. No target labels enter this module."""
import itertools
import numpy as np

PROFILE = "__PROFILE__"
PRIMARY = "r20_u100_l03_c40"
def configs():
    axes = ((0,20,40),(50,100,175),(0,3,8),(20,40))
    if PROFILE == 'quick':
        axes = ((0,20),(50,100),(3,8),(40,))
    return {f"r{a:02}_u{b:03}_l{c:02}_c{d:02}":(a/100,b/100,c/100,d/100)
            for a,b,c,d in itertools.product(*axes)}

GRID = configs()
AUX = ("e6_source", "v3_pre", "r16_zero", "r16_rank")
EXTRA = tuple(n+"/fixed" for n in (*AUX,*GRID))
if PRIMARY not in GRID:
    raise ValueError('Missing primary')

def source_operator(m, members, y, statuses):
    n=len(y)
    # Same feature basis and LR as V3, replacing the target moments by the
    # training moments. Only the C block remains, the transfer block is zero.
    base, corrected = [], []
    for a in members:
        W,C = a["W"],a["C"]
        z = a["x"][n:] @ a["w"][:-1]+a["w"][-1]
        base.append(z)
        if W.shape[1] < 2:
            corrected.append(z)
            continue
        x = m.operator_features(np.concatenate((W,W[:n])),
                                np.concatenate((C,C[:n])),n,n)[:-n]
        w = m.lr(x[:n], y, a["offset"], statuses)
        corrected.append(z+np.clip(x[n:]@w,-1,1))
    return m.e6(np.stack(corrected))-m.e6(np.stack(base))

def design(raw, scales, omitted=False, center=None):
    a,u,local = scales
    A,U,_,D,O,L = raw.T
    b=a*A
    r=np.clip(np.column_stack((local*L-b,D,a*O)),-1,1)
    if omitted:
        r[:,0]=0
    used=r.mean(0) if center is None else np.asarray(center).copy()
    if omitted:
        used[0]=0
    return b,np.column_stack((u*U-b,r-used)),r

def fit_weights(m,b,x,y,folds,status):
    # Equal source mass. Cross-fit the final stacking weights on four folds.
    zeros=np.zeros(4)
    ones=np.ones(len(y))
    groups=[(b[f],(b+x[:,0])[f],x[f],y[f],ones[f]) for f in folds]
    g=np.stack([m.fold_loss(zeros,*group)[1] for group in groups])
    se=g.std(axis=0,ddof=1)/np.sqrt(len(groups))
    def loss(w):
        l,gr=zip(*(m.fold_loss(w,*group) for group in groups))
        return (np.mean(l)+.5*(se@w)+.0001*(w@w),
                np.mean(gr,axis=0)+.5*se+.0002*w)
    return m.optimize(loss,zeros,status,[(0,1)]*4)

def fit(m,raw,y,folds,scales,omit,status):
    m.validate_folds(folds,len(y))
    b=np.empty(len(y)); x=np.empty((len(y),4))
    xs=np.empty_like(x); rs=np.empty((len(y),3))
    for f,o in zip(folds,omit):
        b[f],x[f],_=design(raw[f,:6],scales,o)
        sr=raw[f,:6].copy()
        sr[:,4]=raw[f,6]
        _,xs[f],rs[f]=design(sr,scales,o)
    full=fit_weights(m,b,x,y,folds,status)
    pure=fit_weights(m,b,xs,y,folds,status)
    held=np.stack([fit_weights(m,b,x,y,[f for i,f in enumerate(folds) if i!=j],status)
                   for j in range(len(folds))])
    return dict(full=full,pure=pure,held=held,center=rs.mean(0),b=b,x=x)

def uncertainty(prior):
    # Q is the stabilized U moment, not V3's nonlinear action q.
    if prior.get("Q") is None:
        return None
    d=float(prior["d_eff"])
    t=np.clip(prior["pi"]+np.array(prior["mj"])/d,.02,.98)
    s=max(.025,float(np.sqrt(prior["v"])/d),
          float(1.4826*np.median(np.abs(t-np.median(t)))))
    return float(prior["Q"]),s

def mass(y,z,q,a):
    # Top-a class-1 mass on an empirical ROC, with fractional tied groups.
    j=np.argsort(-z,kind='stable')
    yy=y[j]; zz=z[j]
    pos=int(yy.sum()); neg=len(yy)-pos
    if min(pos,neg)<1:
        raise ValueError("missing class in OOF block")
    end=np.r_[zz[:-1]!=zz[1:],True]
    tp=np.cumsum(yy)[end]*q/pos
    fp=np.cumsum(1-yy)[end]*(1-q)/neg
    return np.interp(a,np.r_[0,tp+fp],np.r_[0,tp])

def source_curve(y, folds, z, q, alpha):
    return np.stack([mass(y[f],z[f],q,alpha) for f in folds])

def moves(a):
    yield "anchor", np.zeros(4)
    if a:
        for i,key in enumerate(("U","L","D","O")):
            for sign in (1,-1):
                step=np.zeros(4); step[i]=sign*a
                yield key+("+" if sign>0 else "-"),step

def source_scores(model,folds,step):
    z=np.empty_like(model["b"])
    for f,w in zip(folds,model["held"]):
        z[f]=model["b"][f]+model["x"][f]@np.clip(w+step,0,1)
    return z

def options(z,ref):
    # Return feasible k, Hamming change rate and the least logit shift to
    # realize k. Do not split ties. A hard cap controls extreme logit motion.
    n=len(z)
    idx=np.argsort(-z,kind="stable")
    zz=z[idx]
    ks=np.r_[0,1+np.flatnonzero(zz[1:]!=zz[:-1]),n]
    hits=np.r_[0,np.cumsum(ref[idx])][ks]
    flips=(ks+int(ref.sum())-2*hits)
    lower=np.r_[-np.inf,-zz][ks]
    upper=np.r_[-zz,np.inf][ks]
    # Zero stays zero whenever feasible. Stay inside half-open endpoints.
    shift=np.maximum(lower,np.minimum(0.,np.nextafter(upper,-np.inf)))
    ok=(np.abs(shift)<=np.log(8.)) & (shift<upper) & (shift>=lower)
    return ks[ok],flips[ok],shift[ok]

def search(y,folds,model,b,x,prior,grid):
    n=len(b)
    z0=b+x@model["full"]
    ref=z0>=0
    a0=ref.mean()
    zero=(0.,0,int(ref.sum()),0.,"anchor",z0)
    best={k:zero for k in grid}
    qi=uncertainty(prior)
    if qi is None:
        return z0,best
    Q,s=qi
    zsrc=source_scores(model,folds,np.zeros(4))
    for a in sorted(set(v[0] for v in grid.values())):
        for name,step in moves(a):
            z=b+x@np.clip(model["full"]+step,0,1)
            ks,flips,shift=options(z,ref)
            if not len(ks):
                continue
            D=flips/n
            alpha=ks/n
            zs=source_scores(model,folds,step)
            for radius in sorted(set(v[1] for v in grid.values() if v[0]==a)):
                robust=np.full(len(ks),np.inf)
                for q in np.unique(np.clip(Q+radius*s*np.array([-1.,0,1]),.02,.98)):
                    h=source_curve(y,folds,zs,q,alpha)
                    h0=source_curve(y,folds,zsrc,q,a0)[:,None]
                    diff=2*(h-h0)-(alpha-a0)
                    # Fold variability is a shrinkage heuristic, not a CI.
                    lo=diff.mean(0)-.5*diff.std(0,ddof=1)/np.sqrt(len(folds))
                    robust=np.minimum(robust,np.clip(lo,-D,D))
                for key,(r,u,l,c) in grid.items():
                    if r!=a or u!=radius:
                        continue
                    gain=np.where(D<=c+1e-12,robust-l*D,-np.inf)
                    hi=gain.max()
                    if hi<=1e-10 or hi<best[key][0]-1e-12:
                        continue
                    take=np.flatnonzero(gain>=hi-1e-12)
                    i=take[np.lexsort((ks[take],np.abs(shift[take]),flips[take]))[0]]
                    old=best[key]
                    if (hi>old[0]+1e-12 or
                        (int(flips[i]),abs(shift[i]))<(old[1],abs(old[3]))):
                        best[key]=(float(gain[i]),int(flips[i]),int(ks[i]),float(shift[i]),name,z)
    return z0,best

def extra(m,model,y,folds,raw,scales,omit,prior,legacy_lam):
    b,x,_=design(raw[:,:6],scales,omit)
    sr=raw[:,:6].copy()
    sr[:,4]=raw[:,6]
    _,sx,_=design(sr,scales,omit,model["center"])
    pure=b+sx@model["pure"]
    av,uv,M=m.design(raw[:,:6],scales,omit)
    legacy=m.pool_logits(av,uv,M[:,m.ACTIVE[m.STACK]],legacy_lam)
    z0,best=search(y,folds,model,b,x,prior,GRID)
    scores=dict(e6_source=pure,v3_pre=legacy,r16_zero=z0,r16_rank=best[PRIMARY][-1])
    trace={}
    for key,(gain,flips,k,shift,move,z) in best.items():
        v=z+shift
        if int((v>=0).sum())!=k or int(((v>=0)!=(z0>=0)).sum())!=flips:
            raise ArithmeticError("tied threshold or flip mismatch")
        scores[key]=v
        trace[key]=dict(gain=gain,flips=flips,k=k,shift=shift,move=move)
    return {name+"/fixed":m.probability(v).tolist() for name,v in scores.items()},trace
RANK16_PY
cat > summary16.py <<'SUMMARY16_PY'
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
    header=['# GraphCPF V16 · Node Shift','',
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
SUMMARY16_PY
cat > stage16.py <<'STAGE_PY'
from pathlib import Path
import sys, hashlib, json, shutil, ast
repo, root, script = (Path(v).resolve() for v in sys.argv[1:4])
profile,ttl,mode = sys.argv[4:]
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
r=src/'rank16.py'
r.write_text(sub(r.read_text(),'__PROFILE__',profile))
p=src/'backbone_v3.py'
s=sub(p.read_text(),'from . import methods_v3 as m','from . import methods_v3 as m\nfrom . import rank16 as rk')
s=sub(s,'    def raw(role, j, statuses):','    def raw(role, j, statuses, extra_status):')
s=sub(s,'        if not np.isfinite(result).all():','''        srcop=rk.source_operator(m,members,y[R],extra_status)
        result=np.column_stack((result,srcop))
        if not np.isfinite(result).all():''')
s=sub(s,'    oof = np.empty((len(y), 6))','    extra_status=[]\n    oof = np.empty((len(y), 7))')
s=sub(s,'raw("oof", j, statuses)','raw("oof", j, statuses, extra_status)')
s=sub(s,'m.design(oof[V], scales, omitted)','m.design(oof[V,:6].copy(), scales, omitted)')
s=sub(s,'''    for j in range(5):
        final = []
        _, rows = raw("final", j, final)''','''    omitted_folds=[bank["plan"][f"oof-{j}"]["local"]["beta"] is None for j in range(5)]
    model=rk.fit(m,oof,y,folds,scales,omitted_folds,extra_status)
    common=dict(weights=model["full"].tolist(),pure=model["pure"].tolist(),
                center=model["center"].tolist(),held=model["held"].tolist(),
                solvers=extra_status,uncertainty=rk.uncertainty(prior))
    for j in range(5):
        final = []
        more=[]
        _, rows = raw("final", j, final, more)''')
s=sub(s,'        pred, changes = m.predict(rows, scales, weights, prior, omitted)','''        pred, changes = m.predict(rows[:,:6].copy(), scales, weights, prior, omitted)
        add,trace=rk.extra(m,model,y,folds,rows,scales,omitted,prior,weights[m.STACK])
        pred.update(add)''')
s=sub(s,'                changes=changes,','''                changes=changes,
                r16_common=common, r16_trace=trace, r16_solvers=more,''')
p.write_text(s)
p=src/'pipeline_v3.py'
s=p.read_text()
s=sub(s,'from . import methods_v3 as methods','from . import methods_v3 as methods\nfrom . import rank16 as rk')
s=sub(s,'CODE.append(ROOT / "run.sh")','CODE.extend([ROOT / "run.sh", SRC / "rank16.py", ROOT / "grid.json", ROOT / "summary16.py"])')
s=sub(s,'for policy in ("fixed",))','for policy in ("fixed",)) + rk.EXTRA')
s=sub(s,'and proof["outputs"] == 120','and proof["outputs"] == 60 * len(METHODS)')
s=sub(s,'                validate_diagnostics(diag, bank, k, len(ids[t]), ranks)','''                validate_diagnostics(diag, bank, k, len(ids[t]), ranks)
                n_t=len(ids[t])
                common=diag["r16_common"]
                validate_solvers(common["solvers"],7+sum(ranks[f"oof-{j}"] for j in SEEDS))
                validate_solvers(diag["r16_solvers"],ranks[f"final-{k}"])
                for key,sh in (("weights",(4,)),("pure",(4,)),("held",(5,4))):
                    x=np.array(common[key])
                    require(x.shape==sh and ((x>=0)&(x<=1)).all(),"rank weights")
                info=diag["r16_trace"]
                require(set(info)==set(rk.GRID),"grid coverage")
                before=np.array(obj["probabilities"]["r16_zero/fixed"])>=.5
                for key,(a,u,l,c) in rk.GRID.items():
                    v=info[key]
                    z=np.array(obj["probabilities"][key+"/fixed"])>=.5
                    diff=int((z!=before).sum())
                    require(len(z)==n_t and v["k"]==int(z.sum()) and
                            v["flips"]==diff and diff<=n_t*c+1e-9 and
                            abs(v["shift"])<=np.log(8.)+1e-12 and
                            0<=v["gain"]<=diff/n_t+1e-10 and
                            v["move"] in {name for name,_ in rk.moves(a)},
                            "V16 decision record")
                    if diag["prior"]["Q"] is None or not diff:
                        require(obj["probabilities"][key+"/fixed"]==obj["probabilities"]["r16_zero/fixed"],"V16 fallback")''')
s=sub(s,'("weights", "standard_errors", "prior", "oof_solvers")','("weights", "standard_errors", "prior", "oof_solvers","r16_common")')
s=sub(s,'    result["prior"] = {}','''    result["prior"] = {}
    result["v16"]=dict(primary=rk.PRIMARY,grid=rk.GRID,records={})''')
s=sub(s,'                units_data[s, t, k] = unit["probabilities"]','''                units_data[s, t, k] = unit["probabilities"]
                result["v16"]["records"][f"{s}->{t}:{k}"]=unit["diagnostics"]["r16_trace"]''')
s=sub(s,'# GraphCPF SOTA v3 ·','# GraphCPF V16 ·')
s=sub(s,'K=0 uses one fixed policy. Track 1 is v15_sota_v3 and Track 2 is stacked_sota_v3.',
        'K=0; fixed V16 primary: "+rk.PRIMARY+". V3 Track 1 is the legacy comparator for the paired columns. The prior.q and abstention fields describe V3 only.')
s=sub(s,'Prior diagnostics','Legacy V3 prior diagnostics',s.count('Prior diagnostics'))
s=s.replace('4500',ttl) if all('4500' not in line or len(line)<125 and 'pins' not in line for line in s.splitlines()) else s
if 'DEADLINE = campaign_start + '+ttl not in s:
    raise ValueError("unexpected timer")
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
# Verify that extending the global watchdog cannot change an input hash.

def data(t):
    return ast.literal_eval(next(n.value for n in ast.parse(t).body
                       if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='DATA'))
plans=data(s)
# Node Shift asset table intentionally uses node_* indices
if mode=='run':
    target=root.parents[1]/'data'
    target.mkdir()
    for plan in plans.values():
        for name,d in plan['pins'].items():
            if name.startswith('node_'):
                x=(repo/'data'/name).read_bytes()
                if hashlib.sha256(x).hexdigest()!=d:
                    raise ValueError('Bad index '+name)
                (target/name).write_bytes(x)
for file in [*src.glob('*.py'),root/'summary16.py']:
    compile(file.read_bytes(),str(file),'exec')
print("V3 content pins and staged syntax OK",flush=True)
STAGE_PY
cat > synthetic.py <<'SYNTHETIC_PY'
"""Numerical interface tests with synthetic arrays only."""
from pathlib import Path
import sys,ast,json,types
import numpy as np
from src import rank16 as rk
src=Path("src")
# Import just the numerical V3 routines. No graph or GPU package needed.
def extract(file,names,namespace):
    tree=ast.parse((src/file).read_bytes())
    sub=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if len(sub)!=len(names):
        raise ValueError("unresolved methods")
    exec(compile(ast.Module(body=sub,type_ignores=[]),file,'exec'),namespace)
    return types.SimpleNamespace(**{k:namespace[k] for k in names})
from scipy.special import expit, logit
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from scipy.stats import rankdata
mx=dict(np=np,expit=expit,logit=logit,cho_factor=cho_factor,cho_solve=cho_solve,
        minimize=minimize,rankdata=rankdata)
m=extract('methods_v3.py',set(('probability design pool_logits fold_loss lr solve optimize '
          'operators operator_features e6 odds validate_folds bbse shift fusion size_weights predict '
          'primitive branches ridge temperature').split()),mx)
t=ast.parse((src/'methods_v3.py').read_bytes())
for n in t.body:
    if isinstance(n,ast.Assign) and n.lineno in (14,15):
        exec(compile(ast.Module(body=[n],type_ignores=[]),'cfg','exec'),mx)
m.ACTIVE=mx['ACTIVE'];m.STACK=mx['STACK']
mx['local_logits']=lambda graphs,split: np.array([g['l'] for g in graphs])
mx['transform']=lambda graphs,model: np.array([[g['d']] for g in graphs])
def check(ok):
    if not ok: raise ValueError('synthetic check')
rng=np.random.default_rng(173)
# Exact ROC prefix, all ties and extreme quantiles.
yf=np.array([1,1,0,0])
for q in (.15,.55,.9):
    a=np.linspace(0,1,31)
    check(np.allclose(rk.mass(yf,np.arange(4.,0,-1),q,a),np.minimum(q,a)))
    check(np.allclose(rk.mass(yf,np.zeros(4),q,a),q*a))
for _ in range(30):
    z=rng.integers(-3,4,30)/2
    ref=rng.random(30)>.5
    for k,n,d in zip(*rk.options(z,ref)):
        pred=z+d>=0
        check(k==pred.sum() and n==np.count_nonzero(pred!=ref))
# Fake frozen members, real V3 feature construction, fusion and V16 decisions.
N,T=100,31
y=np.tile([0,1],N//2)
folds=list(np.split(np.arange(N),5))
Y=np.r_[y,rng.integers(0,2,T)]
members=[]
for _ in range(6):
    h=rng.normal(size=(N+T,2,2))
    W=h@h.transpose(0,2,1)
    x=rng.normal(size=(N+T,384)); x[:,0]+=Y*1.25-.75
    u=rng.normal(size=(N+T,640)); u[:,0]+=Y*1.5-.8
    members.append(dict(W=W,C=rng.normal(size=W.shape),x=x,u=u,w=np.r_[1.,np.zeros(384)],
         wu=np.r_[1.,np.zeros(640)],offset=rng.normal(size=N),D=None,omega=0))
def fake(k):
    return [dict(x=[1]*(i%8+1),d=rng.normal(),l=rng.normal()) for i in range(k)]
graphs=fake(N); target=fake(T)
def replay_sample(mem,tgt):
    oof=np.empty((N,7))
    rows=None
    for f in [*folds,None]:
        if f is None:
            train=np.arange(N); test=np.array([],int)
        else:
            train=np.setdiff1d(np.arange(N),f);test=f
        order=np.r_[train,test,np.arange(N,N+len(tgt))]
        ms=[{**a,**{k:a[k][order] for k in ('W','C','x','u')},'offset':a['offset'][train]} for a in mem]
        raw=m.branches(ms,[graphs[i] for i in test]+tgt,y[train],len(tgt),[],dict(local={},dictionary={},theta=[.5]))
        st=[]
        op=rk.source_operator(m,ms,y[train],st)
        check(len(st)==6)
        v=np.column_stack((raw,op))
        if f is None: rows=v
        else: oof[test]=v[:len(f)]
    return oof,rows
sc=[1.,.85,1.1]
def test(mem,tgt):
    oof,rows=replay_sample(mem,tgt)
    st=[]
    model=rk.fit(m,oof,y,folds,sc,[False]*5,st)
    check(len(st)==7)
    manual=dict(pi=.5,mj=[.09]*5,d_eff=.4,v=.0001,Q=.72)
    pr,tr=rk.extra(m,model,y,folds,rows,sc,False,manual,[.5]*4)
    check(set(pr)==set(rk.EXTRA) and len(tr)==len(rk.GRID))
    check(all(np.isfinite(v).all() for v in pr.values()))
    for k,det in tr.items():
        pre=np.array(pr["r16_zero/fixed"])>=.5
        post=np.array(pr[k+"/fixed"])>=.5
        check(post.sum()==det['k'] and np.sum(pre!=post)==det['flips'])
        check(det['flips']<=rk.GRID[k][-1]*len(tgt)+1e-9)
    off,_=rk.extra(m,model,y,folds,rows,sc,False,dict(Q=None),[.5]*4)
    check(all(off[k+'/fixed']==off['r16_zero/fixed'] for k in rk.GRID))
    return np.array(pr['e6_source/fixed']),sum(z['flips']>0 for z in tr.values())
p,n=test(members,target)
# Only the first target graph remains the same.
for a in members:
    for k in ('x','u','W','C'):
        a[k][N+1:]*=1.8
p2,_=test(members,target[:1]+fake(T-1))
check(abs(p[0]-p2[0])<1e-10)
check(n>0)
data=dict(grid=rk.GRID,primary=rk.PRIMARY,profile=rk.PROFILE,controls=rk.AUX,
          metrics=['ACC','AUC','NLL'],variants=2+len(rk.EXTRA))
Path('grid.json').write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
print('Synthetic checks OK. Grid',len(rk.GRID),'changed',n,'total outputs per dataset',60*data['variants'])
SYNTHETIC_PY
"$PY" -B stage16.py "$REPO" "$CODE" "$SELF" "$PROFILE" "$TTL" "$MODE"
"$PY" -B synthetic.py | tee "$JOB/logs/synthetic.log"
sha256sum src/*.py run.sh synthetic.py summary16.py stage16.py grid.json > "$JOB/code.sha256"
cp grid.json "$JOB/"
if [[ "$MODE" == check ]]; then
  printf 'CHECK OK. No training or real data access. Staged files: %s\n' "$CODE"
  exit 0
fi
command -v timeout >/dev/null
nvidia-smi -i "$GPU" | tee "$JOB/logs/gpu.log"
"$PY" -B -c 'from src import pipeline_v3 as p; p.gpu_identity(int(__import__("sys").argv[1]))' "$GPU"
datasets=(Mutagenicity NCI1 PROTEINS)
START=$("$PY" -BS -c 'import time;print(time.time())')
export GRAPHCPF_START=$START
runpart() {
  local ds=$1 phase=$2 remaining
  shift 2
  local work="$JOB/runs/$ds"
  local args=("$phase" --work-dir "$work")
  if [[ $phase != freeze ]]; then args+=(--dataset "$ds" --raw-dir "$DATA/$ds"); fi
  sha256sum --check --status "$JOB/code.sha256"
  remaining=$("$PY" -BS -c 'import time,sys; n=float(sys.argv[1])+int(sys.argv[2])-time.time()
if n<=0: raise SystemExit("shared deadline expired")
print(n)' "$START" "$TTL")
  printf '\n%s %s %s\n' "$(date -u +%FT%TZ)" "$ds" "$phase"
  timeout --signal=KILL "$remaining" "$PY" -uB -m src.pipeline_v3 "${args[@]}" "$@" 2>&1 |
      tee "$JOB/logs/$ds.$phase.log"
}
for ds in "${datasets[@]}"; do runpart "$ds" preflight; done
for ds in "${datasets[@]}"; do
  runpart "$ds" prepare-sources
  runpart "$ds" run --gpu-index "$GPU" --workers "$WORKERS" --sources 0,1,2,3
  runpart "$ds" freeze
done
digests=()
for ds in "${datasets[@]}"; do
  blind="$JOB/runs/$ds.receipts/blind"
  digest=$(cat "$blind/blind.sha256")
  [[ "$digest" =~ ^[a-f0-9]{64}$ ]] || exit 1
  printf '%s  %s\n' "$digest" "$blind/$ds.json" | sha256sum --check -
  digests+=("$digest")
  for other in "${datasets[@]}"; do
    if [[ $ds != "$other" ]]; then
      dst="$JOB/runs/$other.receipts/blind/$ds.json"
      [[ ! -e "$dst" ]] || exit 1
      cp -- "$blind/$ds.json" "$dst"
    fi
  done
done
for ds in "${datasets[@]}"; do
  runpart "$ds" score --freezes "${digests[@]}"
  runpart "$ds" verify --freezes "${digests[@]}"
  grep -F "INDEPENDENT VERIFY dataset=$ds rescored=True units=60" "$JOB/logs/$ds.verify.log" > "$JOB/logs/$ds.verified"
done
sha256sum --check --status "$JOB/code.sha256"
"$PY" -B summary16.py "$JOB" | tee "$JOB/logs/summary.log"
printf '\nVerified outputs: %s/summary/\n' "$JOB"
