"""Synthetic disjoint source, calibration and target grants."""
from types import SimpleNamespace

import numpy as np

from s11_assets import Features,Source
from s11_blind import ISO
from s11_io import PLAIN,units
from s10_laplacian import feature_counts,neighbors,operator,scale_operator,wl_features
from s10_linear import Scaler,logistic_head,select_ridge
from s9_assets import Anchor,Scores
from s9_features import extract_raw
from s9_math import fusion


def fake_graph(g):
    n=5+g%6
    atoms=np.resize(np.array([0,1,2+g%2]),n)
    edges=[(i,i+1) for i in range(n-1)]
    if g%3:
        edges.append((0,n-1))
    return atoms,edges,np.arange(len(edges))%3


def features(ids,kind):
    rng=np.random.default_rng(55+int(ids[0])+int(kind=='mol'))
    x=rng.normal(size=(len(ids),7)).astype(np.float32)
    return Features(ids,5+ids%6,x[:,:3],x)


class ToyArchive:
    def __init__(self,ids):
        self.ids=ids

    def expected(self,*args):
        return self.ids

    def raw_label_meta(self):
        return 'toy'


class ToyAssets:
    pins={}
    label_digest='synthetic'
    old_plan={'exposure':dict(alpha=[0,.5,1],ridge=.0001,background_axes=2)}

    def __init__(self,folder,plan):
        self.folder,self.plan=folder,plan
        self.truth=np.arange(19,dtype=np.int8)%2
        self.hids=list(range(150,169))
        archive=ToyArchive(self.hids)
        mol=SimpleNamespace(roles={'H3_H':self.hids})
        self.upstream=SimpleNamespace(base=SimpleNamespace(mut=SimpleNamespace(archive=archive),mol=mol))

    def verify_inputs(self):
        return None

    def source(self,u):
        s,c=[features(ids,u.dataset) for ids in (np.arange(50),np.arange(50,70))]
        raw=extract_raw(self.source_graphs(u,np.r_[s.ids,c.ids]))
        return Source(s,c,(s.ids%2).astype(np.int8),(c.ids%2).astype(np.int8),raw)

    def source_graphs(self,u,ids):
        for g in ids:
            yield g,fake_graph(g)

    def target(self,u):
        a,h=[features(ids,u.dataset) for ids in (np.arange(100,123),np.array(self.hids))]
        ref=np.arange(len(a.ids))[::2] if u.dataset=='mut' else np.arange(len(a.ids))
        sa,wa=a.mean[:,0],a.mean[:,1]
        def scores(r):
            g,w=r.mean[:,0],r.mean[:,1]
            rr=fusion(g,w,sa[ref],wa[ref])
            return Scores(r.ids,g,w,rr,3.*rr-1.5,g,(rr>=.5).astype(np.int8))
        anchor=Anchor(list(range(50)),list(range(50,70)),scores(a),scores(h),ref,3.,-1.5,{'fixture':0.})
        return anchor,a,h,extract_raw(self.source_graphs(u,np.r_[a.ids,h.ids]))

    def baseline(self,u):
        src=self.source(u)
        _,a,h,_=self.target(u)
        s,c=src.train,src.cal
        cfg=self.plan['wl']
        z=Scaler.fit(s.mean_max)
        rho,base=select_ridge(z(s.mean_max),src.y,z(c.mean_max),src.yc,self.plan['rho'])
        colors=feature_counts(self.source_graphs(u,np.r_[s.ids,a.ids]),cfg['depth'])
        xs,_=wl_features(colors,s.ids,a.ids,cfg['depth'])
        w=neighbors(xs,s.ids,cfg['k'])
        d=operator(z(s.mean_max),w)
        iso=logistic_head(z(s.mean_max),src.y,rho,scale_operator(d,1.,cfg['trace_floor']))
        out=dict(a_ids=a.ids,h_ids=h.ids)
        for tag in ('A','H'):
            r=a if tag=='A' else h
            for name,head in (('excess_covariance|S|single',base),('target_wl_laplacian/1|S|single',iso)):
                out[name+'__'+tag]=head(z(r.mean_max))
        return out

    def label_inputs(self,folder,plan,token):
        from s11_seal import blind_seal
        got,snap=blind_seal(folder,plan,self,verify=True,snapshot=True)
        if token!=got:
            raise PermissionError('Synthetic seal mismatch')
        return {(u.dataset,u.backbone,u.case):self.truth for u in units(plan)},snap


def toy_plan(plan):
    plan['mutagenicity']=dict(splits=['node'],cases=['P3'],seeds=[3405])
    plan['molhiv']=dict(backbones=['full_gine'],cases=['H3'])
    plan['wl']['k']=4
    plan['bootstrap']=7
    plan['rho']=[.01]
    for key in ('iso','size','debias','gap'):
        plan['grid'][key]=[1.]
    return plan
