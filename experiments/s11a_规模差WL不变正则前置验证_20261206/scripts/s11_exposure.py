"""Source-only composition of the frozen S10a exposure components."""
from dataclasses import dataclass

import numpy as np

from s10_assets import rooted_counts
from s10_exposure import Template, event_loss, fit_template, probability, select
from s10_linear import Axes, Scaler


def packed(a):
    return dict(dtype=a.dtype.str,values=a)


def unpack(d):
    return np.asarray(d['values'],dtype=d['dtype'])


def scaler_dict(scale):
    return dict(mean=packed(scale.mean),scale=packed(scale.scale))


def scaler_from(value):
    return Scaler(unpack(value['mean']),unpack(value['scale']))


def tuple_vocab(vocab):
    return tuple(item if isinstance(item,str) else (item[0],tuple(map(tuple,item[1])),item[2]) for item in vocab)


def counts_for(raw,ids,vocab):
    lut={v:i for i,v in enumerate(vocab)}
    other=lut['OTHER']
    ix,sizes=raw.nodes(ids)
    n=len(vocab)
    keys=raw.signatures[ix]*3+raw.ring[ix]
    unique,inverse=np.unique(keys,return_inverse=True)
    codes=[]
    for key in unique:
        atom,neighborhood=raw.vocabulary[key//3]
        codes.append(lut.get((atom,tuple(map(tuple,neighborhood)),key%3),other))
    graph=np.repeat(np.arange(len(ids)),sizes)
    tab=np.bincount(graph*n+np.asarray(codes)[inverse],minlength=n*len(ids))
    return tab.reshape(-1,n)


@dataclass(frozen=True)
class Exposure:
    axes: Axes
    vocab: tuple
    models: tuple
    positive: bool
    index: int

    def predict(self,raw,row):
        tab=counts_for(raw,row.ids,self.vocab)
        x=self.axes(row.mean)
        q=np.column_stack([probability(m.log_hazard(tab,row.sizes,x),self.positive) for m in self.models])
        return q[:,self.index] if self.index<len(self.models) else q.mean(1)

    def to_dict(self):
        return dict(scaler=scaler_dict(self.axes.scaler),vectors=packed(self.axes.vectors),
                    scales=packed(self.axes.scales),vocab=self.vocab,models=[vars(m) for m in self.models],
                    positive=self.positive,index=self.index)

    @classmethod
    def from_dict(cls,value):
        axes=Axes(scaler_from(value['scaler']),unpack(value['vectors']),unpack(value['scales']))
        models=tuple(Template(m['alpha'],m['background'],np.asarray(m['theta']),np.asarray(m['coef']),
                              m['bias'],m['converged']) for m in value['models'])
        return cls(axes,tuple_vocab(value['vocab']),models,value['positive'],value['index'])


def fitted(raw,train,cal,y,yc,dataset,cfg,limit,rng):
    vocab,[(nv,ns),(cv,cs)]=rooted_counts(raw,(train.ids,cal.ids),train.ids)
    if not np.array_equal(nv,train.sizes) or not np.array_equal(cv,cal.sizes):
        raise PermissionError('Source chemical graph sizes differ from the embedding roster')
    axes=Axes.fit(train.mean,cfg['background_axes'])
    s,c=axes(train.mean),axes(cal.mean)
    positive=dataset=='mol'
    ye,yce=(y,yc) if positive else (1-y,1-yc)
    models=[fit_template(ns,train.sizes,s,ye,a,b,cfg['ridge']) for a in cfg['alpha'] for b in (False,True)]
    z=np.column_stack([m.log_hazard(cs,cal.sizes,c) for m in models])
    loss=event_loss(yce[:,None],z)[0]
    best=int(loss.mean(0).argmin())
    diff=loss-loss[:,[best]]
    se=diff.std(0,ddof=1)/np.sqrt(len(yc))
    keep=np.flatnonzero(diff.mean(0)<=se+1e-14)
    probs=probability(z[:,keep],positive)
    candidates=np.column_stack((probs,probs.mean(1)))
    idx,regret=select(candidates,(np.arange(len(yc)),),rng,limit)
    est=Exposure(axes,vocab,tuple(models[i] for i in keep),positive,idx)
    return est,dict(active=keep,source_index=idx,source_regrets=regret,
                    converged=[m.converged for m in models],calibration_nll=loss.mean(0))
