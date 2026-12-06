"""Balanced sampled node-density ratios and graph-level weighted pooling."""
import numpy as np

from s10_linear import Scaler, logistic_head


def density_fit(source, target, ridge):
    if not len(source) or not len(target):
        raise ValueError('Both node domains need sampled nodes')
    scaler = Scaler.fit(source.astype(np.float64,copy=False))
    x = np.concatenate((scaler(source),scaler(target)),dtype=np.float64)
    y = np.r_[np.ones(len(source)),np.zeros(len(target))]
    w = np.r_[np.full(len(source),.5/len(source)),np.full(len(target),.5/len(target))]
    return scaler, logistic_head(x,y,ridge,weights=w)


def weights(u, model, bounds):
    scale,head = model
    coef = head.coef / scale.scale
    bias = head.bias - scale.mean @ coef
    return np.exp(np.clip(u @ coef + bias, *np.log(bounds)))


def pooled(u, sizes, w):
    starts = np.r_[0,np.cumsum(sizes[:-1])]
    return np.add.reduceat(u*w[:,None],starts,axis=0)/np.add.reduceat(w,starts)[:,None]
