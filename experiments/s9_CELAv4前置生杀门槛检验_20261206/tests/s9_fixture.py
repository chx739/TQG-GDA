"""Synthetic assets for actual source training and independent verification tests."""
import gzip
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from s9_assets import Anchor,Assets,GraphRoles,Scores
from s9_io import load,sha
from s9_math import fusion

TRAIN=list(range(24))
CAL=list(range(24,36))
A0=list(range(36,48))
H0=list(range(48,60))
A3=list(range(60,72))
H3=list(range(72,84))
MUT_A=A3
MUT_H=H3


def init_labels(folder):
    raw=folder/'mut_labels.txt'
    raw.write_bytes(b'0\n1\n'*42)
    with gzip.open(folder/'mol_labels.csv.gz','wb') as f:
        f.write(b'0\n1\n'*42)


def raw_meta(path):
    from access import _identity
    return dict(path=str(path),identity=_identity(path.stat()),record_bytes=2,graph_count=84)


class ToyAssets:
    def __init__(self,folder,digest=None,mutate_h=False):
        self.folder=folder
        self.pins={}
        self.mutate_h=mutate_h
        self.mut=SimpleNamespace(archive=SimpleNamespace(expected=lambda split,case,role:MUT_H,
            raw_label_meta=lambda:raw_meta(folder/'mut_labels.txt')))
        path=folder/'mol_labels.csv.gz'
        self.mol=SimpleNamespace(raw_label_path=path,raw_label_sha=digest or sha(path),graph_count=84,
            roles={'train':TRAIN,'val':CAL,'H0_A':A0,'H0_H':H0,'H3_A':A3,'H3_H':H3})

    read_labels=Assets.read_labels

    def anchor(self,unit):
        a,h=(A0,H0) if unit.case=='H0' else (A3,H3)
        def scores(ids):
            ids=np.asarray(ids)
            return 1.3*(ids%2)-.65+np.sin(ids), .7*(ids%2)-.35+np.cos(ids)
        ga,wa=scores(a)
        alpha,intercept=1.9,-.95
        def rows(ids):
            g,w=scores(ids)
            r=fusion(g,w,ga,wa)
            logits=alpha*r+intercept
            return Scores(np.asarray(ids),g,w,r,logits,g*1.1,(logits>=0).astype(np.int8))
        return Anchor(TRAIN,CAL,rows(a),rows(h),np.arange(len(a)),alpha,intercept,{'base':0.})

    def source_labels(self,unit,anchor):
        return tuple(np.asarray(ids)%2 for ids in (anchor.train,anchor.cal))

    def graph_roles(self,u):
        a=self.anchor(u)
        return GraphRoles(a.train,a.cal,a.a.ids.tolist(),a.h.ids.tolist())

    def graphs(self,unit,ids):
        for gid in ids:
            n=7+gid%3
            if self.mutate_h and gid in H0+H3:
                n+=3
            atoms=np.arange(n)%3
            edges=[(i,i+1) for i in range(n-1)]
            if gid%2:
                edges.append((0,4))
            if gid%4==0:
                edges.append((1,5))
            yield gid,(atoms,edges,[gid%3]*len(edges))


def main():
    from s9_features import extract_raw
    from s9_io import model_units
    from s9_train import prepare_raw,raw_path,source_job

    folder=Path(sys.argv[1])
    plan=load(folder/'configs/plan.json')
    toy=ToyAssets(folder,digest=sys.argv[2])
    graphs={}
    keys=['mut-node-3405','mol-3405']
    prepare_raw(folder,toy,plan)
    for key in keys:
        roster=model_units(plan,key)
        ids=set()
        for unit in roster:
            a=toy.anchor(unit)
            ids.update(a.train+a.cal+a.a.ids.tolist()+a.h.ids.tolist())
        u=roster[0]
        graphs[u.graph_key]=(u,sorted(ids))
        source_job(folder,toy,plan,key)
    different=ToyAssets(folder,digest=sys.argv[2],mutate_h=True)
    alt=folder/'perturbed'
    unit,ids=graphs['node']
    key=unit.source_key
    extract_raw(different.graphs(unit,ids)).save(raw_path(alt,'node'))
    source_job(alt,different,plan,key)
    from s9_train import model_path
    for name in ('weights.pt','source.json'):
        assert sha(model_path(folder,key,name))==sha(model_path(alt,key,name))


if __name__=='__main__':
    main()
