"""Compact graph stores and the exact pre-head paths of the frozen GINEs."""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_max_pool

from s10b_coarse import contract,contract_undirected,group_mean


def ptr(lengths):
    return np.r_[0,np.cumsum(lengths,dtype=np.int64)]


def cat(parts,axis=0):
    return np.concatenate(parts,axis=axis)


def pack(ids,records):
    x,e,b=zip(*records,strict=True)
    return dict(ids=np.asarray(ids,dtype=np.int64),x=cat(x),edges=cat(e,1),bonds=cat(b),
                n_ptr=ptr([len(v) for v in x]),e_ptr=ptr([v.shape[1] for v in e]))


def spread(pointer,idx):
    counts=pointer[idx+1]-pointer[idx]
    offsets=ptr(counts)
    rows=np.arange(offsets[-1])+np.repeat(pointer[idx]-offsets[:-1],counts)
    return rows,counts,offsets[:-1]


def coarse_arrays(raw,train_ids,ratios,mut):
    lut={int(g):i for i,g in enumerate(raw['ids'])}
    coarse={}
    for k,ratio in enumerate(ratios):
        parts=[]
        for g in train_ids:
            i=lut[g]
            start,end=raw['n_ptr'][i:i+2]
            ea,eb=raw['e_ptr'][i:i+2]
            method=contract_undirected if mut else contract
            parts.append(method(int(end-start),raw['edges'][:,ea:eb],ratio))
        sizes=[p.count for p in parts]
        counts=[p.edges.shape[1] for p in parts]
        mapping=cat([p.membership for p in parts])
        coarse.update({f'c{k}_{name}':value for name,value in dict(
            n_ptr=ptr(sizes),e_ptr=ptr(counts),groups=mapping,edge_map=cat([p.edge_map for p in parts]),
            edges=cat([p.edges for p in parts],1),
            node_sizes=cat([np.bincount(p.membership,minlength=p.count) for p in parts]),
            edge_sizes=cat([np.bincount(p.edge_map[p.edge_map>=0],minlength=p.edges.shape[1]) for p in parts])).items()})
    return coarse


@dataclass(frozen=True)
class Batch:
    x: torch.Tensor
    edges: torch.Tensor
    bonds: torch.Tensor
    counts: torch.Tensor
    graph: torch.Tensor
    degree: torch.Tensor


@dataclass(frozen=True)
class Coarse:
    groups: torch.Tensor
    edge_rows: torch.Tensor
    edge_groups: torch.Tensor
    node_sizes: torch.Tensor
    edge_sizes: torch.Tensor
    edges: torch.Tensor
    counts: torch.Tensor
    graph: torch.Tensor
    degree: torch.Tensor


def degrees(edges,n):
    incoming=np.bincount(edges[1],minlength=n)
    return np.column_stack((incoming+np.bincount(edges[0],minlength=n),incoming))


class Graphs:
    def __init__(self,data,device):
        self.d=data
        self.device=device
        self.index={int(g):i for i,g in enumerate(data['ids'])}
        self.train_index={int(g):i for i,g in enumerate(data.get('train_ids',[]))} if 'c0_n_ptr' in data else {}
        self.train_n_ptr=ptr([data['n_ptr'][self.index[g]+1]-data['n_ptr'][self.index[g]] for g in self.train_index])
        self.train_e_ptr=ptr([data['e_ptr'][self.index[g]+1]-data['e_ptr'][self.index[g]] for g in self.train_index])

    def tensor(self,x):
        return torch.from_numpy(np.ascontiguousarray(x)).to(self.device)

    def batch(self,ids,coarse=0):
        d=self.d
        idx=np.array([self.index[int(g)] for g in ids],dtype=np.int64)
        nr,n,start=spread(d['n_ptr'],idx)
        er,ne,_=spread(d['e_ptr'],idx)
        edges=d['edges'][:,er]+np.repeat(start,ne)
        graph=np.repeat(np.arange(len(ids),dtype=np.int64),n)
        raw=Batch(*(self.tensor(x) for x in (d['x'][nr],edges,d['bonds'][er],n,graph,degrees(edges,len(nr)))))
        if coarse==0:
            return raw,()
        if any(int(g) not in self.train_index for g in ids):
            raise PermissionError('Coarse geometry is restricted to source training graphs')
        ci=np.array([self.train_index[int(g)] for g in ids],dtype=np.int64)
        tnr,_,_=spread(self.train_n_ptr,ci)
        ter,_,_=spread(self.train_e_ptr,ci)
        result=[]
        for k in range(coarse):
            prefix=f'c{k}_'
            nr,nc,start=spread(d[prefix+'n_ptr'],ci)
            er,ec,start_e=spread(d[prefix+'e_ptr'],ci)
            g=d[prefix+'groups'][tnr]+np.repeat(start,n)
            local_edge=d[prefix+'edge_map'][ter]
            keep=local_edge>=0
            edge_groups=(local_edge+np.repeat(start_e,ne))[keep]
            edges=d[prefix+'edges'][:,er]+np.repeat(start,ec)
            graph=np.repeat(np.arange(len(ids),dtype=np.int64),nc)
            result.append(Coarse(*(self.tensor(x) for x in
                                   (g,np.flatnonzero(keep),edge_groups,d[prefix+'node_sizes'][nr],
                                    d[prefix+'edge_sizes'][er],edges,nc,graph,degrees(edges,len(nr))))))
        return raw,tuple(result)


def initial(model,batch,kind):
    if kind=='mut':
        return batch.x, F.one_hot(batch.bonds[:,0],model.encoder.num_edge_types).to(batch.x)
    from neural import BOND_DIMS
    if kind=='strict_gine':
        x=model.atoms(batch.x[:,0])
        return x,F.one_hot(batch.bonds[:,0],BOND_DIMS[0]).to(x)
    x=model.atoms(batch.x+model.offsets)
    return x,torch.cat([F.one_hot(batch.bonds[:,i],d) for i,d in enumerate(BOND_DIMS)],dim=1).to(x)


def encode(model,h,bonds,edges,counts,graph,kind,degree=None):
    if kind=='mut':
        # S7 counts a single unordered edge once at each of its endpoints.
        d=torch.bincount(edges.reshape(-1),minlength=len(h)) if degree is None else degree[:,0]
        h=torch.cat((h,d.to(h).log1p()[:,None]),dim=1)
        edges=torch.cat((edges,edges.flip(0)),dim=1)
        bonds=torch.cat((bonds,bonds),dim=0)
        layers=model.encoder.convs
        norms=model.encoder.norms
    else:
        if kind=='full_gine':
            d=h.new_zeros((len(h),1)).index_add(0,edges[1],h.new_ones((edges.shape[1],1))) if degree is None else degree[:,1,None].to(h)
            h=torch.cat((h,d.log1p()),dim=1)
        layers,norms=model.layers,model.norms
    pooled=[]
    for layer,norm in zip(layers,norms,strict=True):
        h=norm(layer(h,edges,bonds)).relu()
        if kind=='mut':
            pooled.extend(pool(h,graph,size=len(counts)) for pool in (global_mean_pool,global_max_pool))
        elif kind=='strict_gine':
            maximum=h.new_full((len(counts),h.shape[1]),-torch.inf).scatter_reduce(
                0,graph[:,None].expand_as(h),h,reduce='amax',include_self=True)
            pooled.extend((torch.segment_reduce(h,'mean',lengths=counts,unsafe=True),maximum))
        else:
            pooled.extend(torch.segment_reduce(h,op,lengths=counts,unsafe=True) for op in ('mean','max'))
    return torch.cat(pooled,dim=1)


def embeddings(model,batch,kind,coarse=()):
    x,bonds=initial(model,batch,kind)
    if not coarse:
        return encode(model,x,bonds,batch.edges,batch.counts,batch.graph,kind,batch.degree),[]
    # All views are disconnected and every normalization is per node.
    # A single message-passing launch sequence evaluates all three views.
    features,attrs,edges,counts,graphs=[x],[bonds],[batch.edges],[batch.counts],[batch.graph]
    degree=[batch.degree]
    node_offset=len(x)
    graphs_per_view=len(batch.counts)
    for g in coarse:
        cx=group_mean(x,g.groups,g.node_sizes)
        ce=group_mean(bonds[g.edge_rows],g.edge_groups,g.edge_sizes)
        graphs.append(g.graph+len(features)*graphs_per_view)
        features.append(cx)
        attrs.append(ce)
        edges.append(g.edges+node_offset)
        counts.append(g.counts)
        degree.append(g.degree)
        node_offset+=len(cx)
    z=encode(model,torch.cat(features),torch.cat(attrs),torch.cat(edges,dim=1),
             torch.cat(counts),torch.cat(graphs),kind,torch.cat(degree))
    original,*small=z.split(graphs_per_view)
    return original,small


def logits(model,batch,kind):
    return model.head(embeddings(model,batch,kind)[0])


@torch.no_grad()
def predict(model,store,ids,kind,batch_size):
    model.eval()
    values=[]
    for start in range(0,len(ids),batch_size):
        raw,_=store.batch(ids[start:start+batch_size])
        out=logits(model,raw,kind).double()
        values.append(out[:,1]-out[:,0])
    score=torch.cat(values).cpu().numpy()
    if not np.isfinite(score).all():
        raise FloatingPointError('Nonfinite logits')
    return score
