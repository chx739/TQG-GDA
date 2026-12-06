"""Test-only source and anchor grants with no real label paths."""
import numpy as np

from s10b_io import prepared,read_npz,source_key
from s9_assets import Anchor,Scores
from s9_math import fusion


class FakeAssets:
    pins={}
    label_digest='synthetic'

    def __init__(self,folder):
        self.folder=folder

    def source_info(self,u):
        ids={'train':np.arange(12),'val':np.arange(12,20)}
        if u.dataset=='mut':
            ids['cal']=np.arange(20,28)
        return ids,{r:array%2 for r,array in ids.items()}

    def anchor(self,u):
        z=read_npz(prepared(self.folder,source_key(u),'target'))
        a,h=z[u.case+'_A'],z[u.case+'_H']
        g_a,g_h=z[u.case+'_A_scores'],z[u.case+'_H_scores']
        w_a,w_h=np.cos(a/4),np.cos(h/4)
        ref=np.arange(0,len(a),2) if u.dataset=='mut' else np.arange(len(a))
        def row(i,g,w):
            r=fusion(g,w,g_a[ref],w_a[ref])
            return Scores(i,g,w,r,4*r-2,g,r>.5)
        s,_=self.source_info(u)
        return Anchor(s['train'].tolist(),s.get('cal',s['val']).tolist(),row(a,g_a,w_a),row(h,g_h,w_h),
                      ref,4.,-2.,{'fixture':0.})

    def role_sizes(self,u,a,h):
        return tuple(4+i%3 for i in (a,h))

    def read_labels(self,folder,plan,token):
        from s10b_io import units
        from s10b_seal import blind_manifest
        digest,snapshot=blind_manifest(folder,plan,self,verify=True,return_snapshot=True)
        if digest!=token:
            raise PermissionError('Invalid synthetic snapshot token')
        return {(u.dataset,u.backbone,u.case):np.arange(15,dtype=np.int8)%2 for u in units(plan)},snapshot
