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
