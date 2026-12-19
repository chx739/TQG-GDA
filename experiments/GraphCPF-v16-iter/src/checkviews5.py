"""Independent post-freeze reconstruction from TU topology and fitted coefficients."""
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.special import expit
from scipy.linalg import solve_triangular
import json
D=Path('/root/autodl-tmp')
T=Path(__file__).resolve().parent
def verify_features(ds):
    p=T/'prep'/ds
    raw=D/'datasets'/ds
    def read(key):return np.loadtxt(raw/f'{ds}_{key}.txt',delimiter=',',dtype=int)
    meta=json.loads((p/'meta.json').read_text())
    f=dict(np.load(p/'features.npz'))
    a,b=read('A').T-1
    raw_e=read('edge_labels')+1 if (raw/f'{ds}_edge_labels.txt').exists() else np.ones(len(a),int)
    lab=read('node_labels');g=read('graph_indicator')-1
    for key,v in [('a',a),('b',b),('e',raw_e),('lab',lab),('g',g),('deg',np.bincount(a,minlength=len(lab)))]:
        assert np.array_equal(f[key],v),key
    assert np.all(g[a]==g[b]) and np.array_equal(f['colors'][:,0],lab)
    if (raw/f'{ds}_node_attributes.txt').exists():
        x=np.loadtxt(raw/f'{ds}_node_attributes.txt',delimiter=',').reshape(len(lab),-1)
        assert np.array_equal(np.sign(x)*np.log1p(abs(x))/3.,f['cont'])
    else:assert f['cont'].shape==(len(lab),0)
    adj=[{} for _ in lab]
    for i,j,k in zip(a.tolist(),b.tolist(),raw_e.tolist()):adj[i][j]=k
    assert all(i!=j and adj[j][i]==k for i,row in enumerate(adj) for j,k in row.items())
    # Re-enumerate cycles with the maximum vertex as root and the reverse orientation.
    total=np.zeros(4,int);bits=np.zeros((len(lab),4),int)
    for root in range(len(lab)):
        todo=[(root,)]
        while todo:
            path=todo.pop()
            neighbors=adj[path[-1]]
            if len(path)>=3 and root in neighbors and path[-1]<path[1]:
                total[len(path)-3]+=1
                for i in path:bits[i,len(path)-3]+=1
            if len(path)<6:
                todo.extend(path+(v,) for v in neighbors if v<root and v not in path and len(adj[v])>1)
    assert total.tolist()==meta['rings']
    assert np.array_equal(f['features'][:,:4],bits>0)
    assert np.array_equal(f['features'][:,6],bits.sum(1)>1)
    # Check that the color partitions are in bijection with the WL tuples.
    for depth in range(1,5):
        mapping={};inverse={}
        prev=f['colors'][:,depth-1].tolist()
        for i,row in enumerate(adj):
            sig=(prev[i],tuple(sorted((c,prev[v]) for v,c in row.items()))) if depth<4 else (int(lab[i]),tuple(f['features'][i,:7]))
            code=int(f['colors'][i,depth])
            assert mapping.setdefault(sig,code)==code and inverse.setdefault(code,sig)==sig
    return f,meta

def kernel_features(f):
    # Sparse feature map with each frequency and binary block normalized separately.
    g=f['g'];n=np.bincount(g);G=len(n)
    pres=[];freq=[]
    for c in f['colors'].T:
        counts=sp.coo_matrix((np.ones(len(g)),(g,c))).tocsr()
        rates=counts.multiply((1./n)[:,None]).tocsr()
        rates.data=np.sqrt(rates.data)
        freq.append(rates)
        counts.data.fill(1.)
        pres.append(counts.multiply(1/np.sqrt(counts.sum(1).A1)[:,None]).tocsr())
    features=np.c_[f['features'].astype(float),np.maximum(0,f['cont']),np.maximum(0,-f['cont'])]
    means=np.zeros((G,features.shape[1]));mx=means.copy()
    np.add.at(means,g,features);np.maximum.at(mx,g,features)
    chem=sp.hstack([pres[4],freq[4],sp.csr_matrix(.8*mx),sp.csr_matrix(np.sqrt(means/n[:,None]))],format='csr')
    return [(1.5,sp.hstack(parts[:4],format='csr')) for parts in [pres,freq]]+[(1.,chem)]

def verify_fits(bank,blocks,ids,s,y):
    fold=bank['fold']
    assert np.array_equal(np.unique(fold),np.arange(5))
    assert np.array_equal(bank['seeds'],(np.arange(10)+5)%10)
    assert np.array_equal(bank['trainmask'],(fold[None,:]!=np.arange(10)[:,None]))
    assert np.isfinite(bank['loss']).all() and bank['loss'].shape==(5,10)
    for name in ['wl','ring']:
        for i,idx in enumerate(ids):
            v=bank[f'{name}{i}']
            assert v.shape==(10,len(idx)) and np.isfinite(v).all()
        assert np.array_equal(bank[f'{name}_oof'],bank[f'{name}{s}'][fold,np.arange(len(y))])
    gram=sum(w*(X@X[ids[s]].T).toarray() for w,X in blocks)
    tri=np.linalg.cholesky(gram[ids[s]]+1.e-7*np.eye(len(y)))
    design=solve_triangular(tri,gram.T,lower=True).T
    coef=bank['coef'];z=design@coef[:,:-1].T+coef[:,-1]
    err=max(np.abs(z[idx].T-bank[f'wl{i}']).max() for i,idx in enumerate(ids))
    assert err<1e-5,err
    grads=[]
    for j in range(10):
        keep=fold!=j;train=ids[s][keep]
        u=np.random.default_rng((j+5)%10).uniform(.8,1.2,len(train))
        r=u*(expit(z[train,j])-y[keep])
        grads.append(max(abs(r.sum()),np.max(abs(design[train].T@r+coef[j,:-1]))))
    assert max(grads)<.005,max(grads)
    return float(err),float(max(grads))
