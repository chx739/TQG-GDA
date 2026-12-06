"""Source-only WL geometry and size-difference quadratic penalties."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix,diags

from s10_laplacian import feature_counts,laplacian,neighbors,operator,psd,scale_operator,wl_features


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    val: np.ndarray


def size_folds(ids,sizes,fraction):
    order=np.lexsort((ids,sizes))
    cut=int(np.floor(len(order)*fraction))
    # Tied sizes are resolved by ascending graph ID in the common sort.
    return {'up':Fold(order[:cut],order[cut:]),'down':Fold(order[-cut:] if cut else order[:0],
                                                         order[:-cut] if cut else order)}


def weighted_affinities(w,sizes,cfg):
    w=w.tocoo()
    log=np.log1p(sizes)
    diff=(log[w.row]-log[w.col])/(log.std()+cfg['size_scale_floor'])
    gap=np.abs(sizes[w.row]-sizes[w.col])
    keep=cfg['gap'][-1]
    for delta in cfg['gap']:
        keep=delta
        if w.nnz and float(np.mean(gap>=delta))>=cfg['min_gap_edge_fraction']:
            break
    def sparse(weight):
        out=csr_matrix((w.data*weight,(w.row,w.col)),shape=w.shape)
        out.eliminate_zeros()
        return out
    size=sparse(diff**2)
    same=sparse(np.exp(-diff**2/(2*cfg['same_sigma']**2)))
    hard=sparse(gap>=keep)
    return size,same,hard,dict(delta=keep,iso_edges=w.nnz//2,
                               nonzero_size_fraction=size.nnz/w.nnz if w.nnz else 0.,
                               nonzero_gap_fraction=hard.nnz/w.nnz if w.nnz else 0.)


def one_geometry(graphs,ids,sizes,depths,cfg):
    # Each call only sees the designated training graphs of one fit.
    if set(graphs)!=set(ids):
        raise PermissionError('WL geometry received a graph outside its training roster')
    colors=feature_counts(((int(g),graphs[int(g)]) for g in sorted(ids)),max(depths))
    result={}
    for depth in depths:
        rows={g:colors[g][:depth+1] for g in ids}
        phi,_=wl_features(rows,ids,np.empty(0,dtype=ids.dtype),depth)
        w=neighbors(phi,ids,cfg['k'])
        result[depth]=(w,weighted_affinities(w,sizes,cfg))
    return result


def geometry(graphs,source,plan):
    ids,sizes=source.ids,source.sizes
    if set(graphs)!=set(ids) or len(graphs)!=len(ids):
        raise PermissionError('Graph geometry must contain exactly the source training IDs')
    cfg=plan['wl']
    depth=cfg['depth']
    if cfg['operator']!='pool_centered_normalized':
        raise ValueError('Unregistered operator')
    splits=size_folds(ids,sizes,plan['cv']['train_fraction'])
    full=one_geometry(graphs,ids,sizes,(depth,*cfg['ablation_depths']),cfg)
    folds={}
    for name,split in splits.items():
        ix=split.train
        if len(ix):
            local={g:graphs[g] for g in ids[ix]}
            folds[name]=one_geometry(local,ids[ix],sizes[ix],(depth,),cfg)
    return {'ids':ids,'sizes':sizes,'full':full,'splits':splits,'folds':folds}


def contrastive(size,same,gamma,floor):
    matrix=size.copy() if gamma==0 else psd(size-gamma*same)
    return np.zeros_like(matrix) if np.trace(matrix)<floor else matrix


def principal_similarity(size,same,k):
    val,l=np.linalg.eigh(size)
    other,r=np.linalg.eigh(same)
    n=min(k,np.count_nonzero(val>1e-10),np.count_nonzero(other>1e-10))
    if not n:
        return None,0
    return float(np.linalg.svd(l[:,-n:].T@r[:,-n:],compute_uv=False).mean()),int(n)


def supported_operator(z,w):
    if not w.nnz:
        return np.zeros((z.shape[1],z.shape[1]))
    # With no incident retained edge there is no evidence for a size penalty.
    # Keep S10a's pool centering and the normalized operator on the support.
    isolated=(np.asarray(w.sum(1)).ravel()==0).astype(float)
    l=laplacian(w)-diags(isolated)
    center=z-z.mean(0)
    return psd(center.T@(l@center)/len(z))


def operators(z,geometry,plan):
    cfg=plan['wl']
    floor=cfg['trace_floor']
    d=cfg['depth']
    w,(size,same,hard,diag)=geometry[d]
    if cfg['new_isolate_diagonal']!='support_only':
        raise ValueError('Unregistered isolated-vertex convention')
    iso=operator(z,w)
    ds,dt,gap=[supported_operator(z,k) for k in (size,same,hard)]
    ns,nt=[scale_operator(p,1.,floor) for p in (ds,dt)]
    angle,n=principal_similarity(ns,nt,cfg['axes'])
    meta=dict(**diag,trace_size=float(np.trace(ds)),trace_same=float(np.trace(dt)),
              trace_iso=float(np.trace(iso)),principal_cosine=angle,principal_axes=n)
    meta['isolates_size']=int(np.count_nonzero(size.getnnz(axis=1)==0))
    meta['isolates_gap']=int(np.count_nonzero(hard.getnnz(axis=1)==0))
    mats={'iso_wl_lap':scale_operator(iso,1.,floor),'size_weighted_wl':ns,
          'hard_gap_wl':scale_operator(gap,1.,floor)}
    for gamma in plan['grid']['gamma']:
        mats[f'contrastive_wl_debias/{gamma:g}']=contrastive(ns,nt,gamma,floor)
    for depth,record in geometry.items():
        if depth!=d:
            raw=supported_operator(z,record[1][0])
            mats[f'size_weighted_wl_h{depth}']=scale_operator(raw,1.,floor)
    return mats,nt,meta
