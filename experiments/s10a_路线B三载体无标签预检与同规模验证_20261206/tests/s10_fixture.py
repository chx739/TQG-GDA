"""Deterministic dual-dataset fixture with held labels unavailable during fitting."""
import numpy as np

from s9_assets import Anchor, Scores
from s9_math import fusion
from s10_assets import Data, Role


class FakeAssets:
    def __init__(self,folder,plan):
        self.pins = {'synthetic':'unlabelled'}
        self.label_digest = 'synthetic-label-digest'
        self.folder,self.plan=folder,plan

    def data(self,u):
        rng = np.random.default_rng(97 if u.dataset=='mut' else 98)
        roles = []
        y = []
        for i,n in enumerate((96,48,35,41)):
            g = np.arange(n)
            x = rng.normal(size=(n,9))
            z = rng.normal(size=(n,9))
            v = rng.integers(9,18,size=n)
            counts = np.stack([rng.multinomial(num,np.full(7,1/7)) for num in v])
            r = Role(g+i*100,v,counts,x,z,x+.1*z,np.column_stack((x,z)),x[:,0]-z[:,1],x[:,2]+.02*z[:,2])
            labels = ((x[:,0]-.25*z[:,2]+.2*rng.normal(size=n))>0).astype(np.int8)
            y.append(labels)
            roles.append(r)
        s,c,a,h = roles
        ref = np.arange(len(a.ids))[::2] if u.dataset=='mut' else np.arange(len(a.ids))
        def score(role):
            rank=fusion(role.gine,role.wl,a.gine[ref],a.wl[ref])
            return Scores(role.ids,role.gine,role.wl,rank,4.*rank-2,role.gine,(rank>.5).astype(np.int8))
        anchor = Anchor(s.ids.tolist(),c.ids.tolist(),score(a),score(h),ref,4.,-2.,{'fixture':0.})
        return Data(tuple(roles),y[0],y[1],anchor,np.linspace(-.5,.5,9),tuple(range(7)))

    def anchor(self,u):
        return self.data(u).anchor

    def role_sizes(self,u,a_ids,h_ids):
        return tuple(r.sizes for r in self.data(u).roles[-2:])

    def y(self,u):
        role = self.data(u).roles[-1]
        return np.resize(np.array([0,1,0,0,1,1,0]),len(role.ids))

    def node(self,u,data):
        node = {}
        for tag,r in zip(('source','cal','A','H'),data.roles,strict=True):
            node['ids_'+tag]=r.ids
            node['replay_'+tag]=r.gine
            node['error_'+tag]=np.array(0.)
            if tag!='source':
                for name in ('node_dr_all','node_dr_neg'):
                    for i in range(3):
                        node[f'{name}_{i}_{tag}'] = r.mean + .06*(i+1)*np.roll(r.mean,1,axis=1)
                        node[f'{name}_{i}_converged'] = np.array(True)
        node['source_sample_n']=np.array([200,90])
        node['target_sample_n']=np.array([300,150,150])
        return node

    def geometry(self,data):
        return {g:[{0:1+(g%4),1:1},{g%4:3},{g%9:1}] for r in (data.roles[0],data.roles[2]) for g in r.ids}

