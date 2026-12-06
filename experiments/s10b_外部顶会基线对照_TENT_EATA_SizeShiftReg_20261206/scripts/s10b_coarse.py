"""Deterministic normalized heavy-edge contraction and multi-kernel MMD."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Contraction:
    membership: np.ndarray
    edges: np.ndarray
    edge_map: np.ndarray
    count: int


def contract(n, edges, ratio):
    """Merge connected groups by normalized heavy-edge weight with ID ties.

    Preserve each connected component. A disconnected graph may retain more
    supernodes than the requested size when no legal edge remains.
    """
    if not 0 < ratio <= 1 or n < 1:
        raise ValueError('Invalid graph size or coarsening ratio')
    src,dst=edges
    if (np.any(src<0) or np.any(dst<0) or np.any(src>=n) or np.any(dst>=n)
            or np.any(src==dst)):
        raise ValueError('Expected loop-free, graph-local edges')
    if n<4:
        return Contraction(np.arange(n),edges.copy(),np.arange(len(src)),n)
    adjacency = {tuple(sorted((i,j))): 1 for i,j in zip(src.tolist(),dst.tolist(),strict=True)}
    groups={i:[i] for i in range(n)}
    target=n if n<4 else max(2,int(ratio*n))
    while len(groups)>target and adjacency:
        degree=Counter()
        for (u,v),wt in adjacency.items():
            degree[u]+=wt
            degree[v]+=wt
        u,v=min(adjacency,key=lambda edge:(-adjacency[edge]**2/(degree[edge[0]]*degree[edge[1]]),edge))
        groups[u].extend(groups.pop(v))
        updated=Counter()
        for (i,j),wt in adjacency.items():
            a,b=(u if i==v else i),(u if j==v else j)
            if a!=b:
                updated[min(a,b),max(a,b)]+=wt
        adjacency=dict(updated)
    membership=np.empty(n,dtype=np.int64)
    for i,cluster in enumerate(sorted(groups.values(),key=min)):
        membership[cluster]=i
    # Preserve direction when present. S7 uses a single unoriented bond
    # record and inserts reverse edges only after this aggregation.
    grouped=[(int(membership[u]),int(membership[v])) for u,v in zip(src,dst,strict=True)]
    keys=sorted({(u,v) for u,v in grouped if u!=v})
    lut={edge:i for i,edge in enumerate(keys)}
    edge_map=np.array([lut.get(edge,-1) for edge in grouped],dtype=np.int64)
    return Contraction(membership,np.asarray(keys,dtype=np.int64).reshape(-1,2).T,edge_map,len(groups))


def contract_undirected(n,edges,ratio):
    result=contract(n,edges,ratio)
    if n<4:
        return result
    merged=sorted({tuple(sorted(pair)) for pair in result.edges.T.tolist()})
    indices={edge:i for i,edge in enumerate(merged)}
    mapped=np.array([indices[tuple(sorted(result.edges[:,i]))] if i>=0 else -1
                     for i in result.edge_map],dtype=np.int64)
    return Contraction(result.membership,np.asarray(merged,dtype=np.int64).reshape(-1,2).T,mapped,result.count)


def group_mean(x, index, sizes):
    out=x.new_zeros((len(sizes),x.shape[1]))
    return out.index_add(0,index,x)/sizes[:,None].to(x)


def mmd2(x,y,bandwidths,floor):
    """Nonnegative V statistic using a detached pooled median squared distance."""
    if x.shape!=y.shape or not len(x):
        raise ValueError('MMD expects a paired nonempty mini-batch')
    z=torch.cat((x,y))
    sq=(z*z).sum(1)
    distance=(sq[:,None]+sq[None,:]-2*(z@z.T)).clamp_min(0.)
    with torch.no_grad():
        a,b=torch.triu_indices(len(z),len(z),offset=1,device=z.device)
        ordered=distance.detach()[a,b].sort().values
        median=(.5*(ordered[(len(ordered)-1)//2]+ordered[len(ordered)//2])).clamp_min(floor)
    n=len(x)
    factors=z.new_tensor(bandwidths)
    kernel=torch.exp(-distance[None,:,:]/(2*median*factors[:,None,None]))
    return (kernel[:,:n,:n]+kernel[:,n:,n:]-kernel[:,:n,n:]-kernel[:,n:,:n]).mean().clamp_min(0.)
