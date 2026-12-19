"""Source-private training. One batch of ten independent GINE networks and ten WL fits."""
from inputs5 import *
import torch as t
import time
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit
from scipy.linalg import cholesky,solve_triangular
from torch import nn
from torch.nn import functional as F
t.set_num_threads(1);t.cuda.init();t.backends.cuda.matmul.allow_tf32=True
dummy=nn.Linear(1,1).cuda();opt=t.optim.AdamW(dummy.parameters(),fused=True)
dummy(t.ones(1,1,device='cuda')).sum().backward();opt.step()
print(t.cuda.get_device_name(),t.cuda.get_device_properties(0).uuid)
sh,ds,arg=sys.argv[1:];S=int(arg)
src,out,y,read,cert=isolate('train5',sh,ds,S)
start=time.time()
meta=json.loads((T/'prep'/ds/'meta.json').read_bytes())
data=dict(np.load(io.BytesIO(checked(T/'prep'/ds/'features.npz',meta['digest']))))
features,colors,lab,g,a,b,e,cont,deg=[data[k] for k in ('features','colors','lab','g','a','b','e','cont','deg')]
N=int(g.max()+1);sizes=np.bincount(g)
ids=[np.load(p) for p in shards(sh,ds)]
assert np.array_equal(np.sort(np.concatenate(ids)),np.arange(N)) and len(ids[S])==len(y)
others=[i for i in range(4) if i!=S]
fold=read(others[0])['fold']
for i in others:
    h=read(i)
    assert np.array_equal(fold,h['fold']) and np.array_equal(h['ss'],sizes[ids[S]]) and np.array_equal(h['tt'],sizes[ids[i]])
folds=[np.flatnonzero(fold==i) for i in range(5)]
assert set(fold)==set(range(5))
extra=np.c_[features,np.eye(7)[deg.clip(0,6)],cont]
def gpu(z):return t.as_tensor(z,device="cuda")
class Graph:
    def __init__(self,i,rows=None):
        if rows is None:rows=np.arange(len(ids[i]))
        m=np.full(N,-1)
        m[ids[i][rows]]=np.arange(len(rows))
        take=m[g]>=0
        idx=take.cumsum()-1
        ed=take[a]
        self.rows=gpu(rows)
        self.g=gpu(m[g[take]])
        self.n=gpu(sizes[ids[i][rows]].astype('f'))[None,:,None]
        self.a=gpu(idx[a[ed]])
        self.b=gpu(idx[b[ed]])
        self.e=gpu(e[ed])
        self.lab=gpu(lab[take])
        self.x=gpu(extra[take].astype("f"))
def scatter(x,idx,n):
    return x.new_zeros(10,n,x.size(2)).index_add_(1,idx,x)
class Linear(nn.Module):
    def __init__(self,u,v):
        super().__init__()
        self.W=nn.Parameter(t.stack([t.empty(u,v).uniform_(-1/u**.5,1/u**.5,generator=rng) for rng in generators]))
        self.b=nn.Parameter(t.zeros(10,1,v))
    def forward(self,x):return x@self.W+self.b
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.node=nn.Parameter(t.stack([t.randn(int(lab.max()+1),128,generator=r) for r in generators]))
        self.edge=nn.Parameter(t.stack([t.randn(int(e.max()+1),128,generator=r) for r in generators])) 
        self.start=Linear(batches[0].x.size(1),128)
        self.layers=nn.ModuleList([nn.Sequential(Linear(128,128),nn.ReLU(),Linear(128,128)) for _ in range(3)])
        self.scale=nn.Parameter(t.ones(3,10,1,128))
        self.offset=nn.Parameter(t.zeros(3,10,1,128))
        self.heads=nn.ModuleList([Linear(d,1) for d in ([384] if mode=="Sqrt" else [384,384,768])])
    def forward(self,B):
        v=self.node[:,B.lab]+self.start(B.x)
        edge=self.edge[:,B.e] if self.edge is not None else None
        blocks=[]
        for j,layer in enumerate(self.layers):
            msg=v[:,B.a]
            if edge is not None:msg=msg+edge
            agg=scatter(msg.relu(),B.b,len(B.g))
            v=(F.layer_norm(layer(v+agg),(128,))*self.scale[j]+self.offset[j]).relu()
            if mode=='Sqrt':
                blocks.append(scatter(v,B.g,B.n.size(1))/B.n.sqrt())
            else:
                mx=v.new_zeros(10,B.n.size(1),128).scatter_reduce_(1,B.g[None,:,None].expand_as(v),v,'amax',include_self=False)
                soft=(scatter((2*v).exp(),B.g,B.n.size(1))/B.n).log()*.5
                blocks.extend([mx,soft])
        if mode=='Sqrt':views=[t.cat(blocks,2)]
        else:views=[t.cat(blocks[::2],2),t.cat(blocks[1::2],2),t.cat(blocks,2)]
        return t.cat([head(F.dropout(view,.25,self.training)) for head,view in zip(self.heads,views)],2)
mode='Sqrt'
Y=gpu(y.astype('f'))[None].expand(10,-1).clone()
mask=t.ones_like(Y)
for j,f in enumerate(folds):
    mask[j,gpu(f)]=0
    Y[j,gpu(f)]=0
t.manual_seed(0)
seeds=[(j+5)%10 for j in range(10)]
generators=[t.Generator().manual_seed(v) for v in seeds]
rng=np.random.default_rng(142)
batches=[Graph(S,rows) for rows in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/192)))]
net=Net().cuda()
opt=t.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001,fused=True)
sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,100*len(batches),eta_min=.00002)
losses=[]
for epoch in range(100):
    for ix in rng.permutation(len(batches)):
        batch=batches[ix];opt.zero_grad(set_to_none=True)
        logits=net(batch).squeeze(2)
        loss=F.binary_cross_entropy_with_logits(logits,Y[:,batch.rows],reduction='none')
        mask_j=mask[:,batch.rows]
        obj=(loss*mask_j).sum(1)/mask_j.sum(1)
        obj.sum().backward();opt.step();sched.step()
    if epoch in (0,24,49,74,99):
        losses.append(obj.detach().cpu().numpy())
        print('RingGINE epoch',epoch+1,'loss',losses[-1].mean(),'elapsed',round(time.time()-start,2))
net.eval()
with t.no_grad():
    ringout=[np.concatenate([net(Graph(i,q))[:,:,0].double().cpu().numpy()
            for q in np.array_split(np.arange(len(idset)),int(np.ceil(len(idset)/192)))],axis=1) for i,idset in enumerate(ids)]
del net,opt,batches,batch,sched
t.cuda.empty_cache()
# Track A data.py was absent. Use the finite kernel map and explicit unit L2
# logistic regression with a free intercept. All statistics here are label-free.
bits=features.astype(float)
if cont.shape[1]:bits=np.c_[bits,np.maximum(cont,0),np.maximum(-cont,0)]
def aggregate(bits):
    z=np.zeros((N,bits.shape[1]))
    np.add.at(z,g,bits)
    return z/sizes[:,None]
def matrix(col):
    return sp.csr_matrix((np.ones(len(g)),(g,col)),shape=(N,int(col.max())+1))
counts=[matrix(col) for col in colors.T]
def scaled(m):
    return sp.diags(1/np.maximum(np.sqrt(m.multiply(m).sum(1).A1),1e-12))@m
def binary(m):
    u=m.copy();u.data[:]=1
    return u
def rate(m):
    u=sp.diags(1/sizes)@m
    u.data=np.sqrt(u.data)
    return u
def kernel(X):
    return (X@X[ids[S]].T).toarray()
# Presence and square-root relative frequencies each contribute per WL depth.
pres=sp.hstack([scaled(binary(q)) for q in counts[:4]],format='csr')*.5
freq=sp.hstack([rate(q) for q in counts[:4]],format='csr')*.5
ring=counts[-1]
mx=np.zeros((N,bits.shape[1]))
np.maximum.at(mx,g,bits)
flags=aggregate(bits)[:,:bits.shape[1]]
chem=sp.hstack([scaled(binary(ring)),rate(ring),sp.csr_matrix(mx*.8),sp.csr_matrix(np.sqrt(flags))],format='csr')
pk,fk,ck=kernel(pres),kernel(freq),kernel(chem)
kernel_total=6*pk+6*fk+ck
L=cholesky(kernel_total[ids[S]]+1.e-7*np.eye(len(y)),lower=True)
X=solve_triangular(L,kernel_total.T,lower=True).T
wl=[];steps=[];wcoef=[]
for j,seed in enumerate(seeds):
    ix=np.flatnonzero(fold!=j)
    z=X[ids[S][ix]];ys=y[ix]
    wt=np.random.default_rng(seed).uniform(.8,1.2,len(ix))
    def loss(theta):
        w=theta[:-1]
        v=z@w+theta[-1]
        r=wt*(expit(v)-ys)
        return wt@np.logaddexp(0,(1.-2.*ys)*v)+.5*(w@w),np.r_[z.T@r+w,r.sum()]
    res=minimize(loss,np.zeros(z.shape[1]+1),jac=True,method='L-BFGS-B',options=dict(maxiter=600,ftol=1.e-12,gtol=1.e-7))
    assert res.success,res.message
    steps.append(res.nit);wcoef.append(res.x)
    wl.append(X@res.x[:-1]+res.x[-1])
    print('NormWL fit',j,'train',len(ix),'steps',res.nit,'elapsed',round(time.time()-start,2))
wl=np.stack(wl)
for name,arr in [('RingGINE',ringout),('NormWL',[wl[:,v] for v in ids])]:
    for i,z in enumerate(arr):assert z.shape==(10,len(ids[i])) and np.isfinite(z).all()
assert np.isfinite(losses).all()
np.savez(out/'bank.npz',fold=fold,seeds=seeds,loss=losses,steps=steps,coef=wcoef,
         trainmask=mask.cpu().numpy(),ring_oof=ringout[S][fold,np.arange(len(y))],
         wl_oof=wl[fold,ids[S]],**{f'ring{i}':v for i,v in enumerate(ringout)},
         **{f'wl{i}':wl[:,v] for i,v in enumerate(ids)})
print('completed',src,'RingGINE fits 10 NormWL fits 10 batches',len(np.unique(np.arange(int(np.ceil(len(y)/192))))),'seconds',round(time.time()-start,2))
