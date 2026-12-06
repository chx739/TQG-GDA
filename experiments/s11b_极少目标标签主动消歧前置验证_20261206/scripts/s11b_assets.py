"""Frozen S10a assets and independent active/evaluation label grants."""
from dataclasses import dataclass
from pathlib import Path
from io import BytesIO
import json
import re

import numpy as np

from s11b_io import ROOT,S10A,check,load,read_arrays,units
from s11b_oracle import Grant,LabelFile,LabelSpec
from s11b_preflight import S10_SHA,registered_s10a,verified_bytes
from s10_assets import Assets as Upstream



@dataclass(frozen=True)
class Assets:
    base: Upstream
    pins: dict
    original: dict
    upstream_plan: dict
    source_veto: frozenset
    source_roles: dict

    @classmethod
    def open(cls,plan):
        path=S10A/'blind_manifest.json'
        if plan['s10a_blind_sha256']!=S10_SHA or plan['independent_test'] is not False:
            raise PermissionError('Unregistered S10a lineage')
        doc=registered_s10a()
        old=load(check(S10A/'configs/plan.json',doc['code']['configs/plan.json']))
        if (list(units(old))!=list(units(plan)) or [vars(u) for u in units(plan)]!=doc['units']
                or doc['independent_test'] is not False or not doc['diagnostic_only']
                or old['laplacian']['wl_depth']!=plan['wl_depth']):
            raise PermissionError('Incompatible frozen S10a registration')
        for name,digest in doc["code"].items():
            verified_bytes(S10A/name,digest)
        base=Upstream.open(old)
        if base.pins!=doc['upstream'] or base.label_digest!=doc['mol_raw_label_sha256']:
            raise PermissionError('S10a upstream bindings differ')
        pins=base.pins.copy()
        pins[str(path.relative_to(ROOT))]=S10_SHA
        for section in ('code','files'):
            for name,digest in doc[section].items():
                p=check(S10A/name,digest)
                pins[str(p.relative_to(ROOT))]=digest
        archive=base.base.mut.archive
        from access import S7_RUN
        source={}
        for split in old['mutagenicity']['splits']:
            for seed in old['mutagenicity']['seeds']:
                p=S7_RUN/'models'/split/str(seed)/'B.json'
                body=verified_bytes(p,archive.s7_member(p))
                # The pinned S7 JSON contains calibration outcomes too. Decode
                # only its uniquely delimited role object for the global veto.
                matches=list(re.finditer(rb'(?m)^  "roles": ',body))
                if len(matches)!=1:
                    raise PermissionError('Invalid frozen S7 role block')
                model_roles,_=json.JSONDecoder().raw_decode(body[matches[0].end():].decode())
                source[split,seed]=frozenset(i for r in ('train','val','cal') for i in model_roles[r])
        return cls(base,pins,doc,old,frozenset().union(*source.values()),source)

    def verify_inputs(self):
        for name,checksum in self.pins.items():
            check(ROOT/name,checksum)

    def data(self,u):
        return self.base.data(u)

    def graphs(self,u,ids):
        return self.base.graphs(u,ids)

    def anchor(self,u):
        return self.base.anchor(u)

    def role_sizes(self,u,a_ids,h_ids):
        return self.base.role_sizes(u,a_ids,h_ids)

    def frozen_scores(self,u):
        path=S10A/'results/blind'/f'{u.name}.npz'
        raw=verified_bytes(path,self.original['files'][path.relative_to(S10A).as_posix()])
        keys=['a_ids','h_ids']
        for name in ('excess_covariance','target_wl_laplacian/1','exposure_partial_id'):
            for role in ('A','H'):
                keys.extend(f'{name}|S|single__{r}' for r in (role,role+'_logit'))
        return read_arrays(BytesIO(raw),keys)

    def source_prior(self,u):
        path=S10A/'results/blind'/f'{u.name}.json'
        raw=verified_bytes(path,self.original['files'][path.relative_to(S10A).as_posix()])
        return json.loads(raw)['pi_s']

    def label_spec(self,dataset):
        if dataset=='mut':
            d=self.base.base.mut.archive.raw_label_meta()
            if d['record_bytes']!=2:
                raise PermissionError('TU labels do not use registered two-byte records')
            return LabelSpec(Path(d['path']),d['registered_sha256'],d['graph_count'],False,tuple(d['identity']))
        mol=self.base.base.mol
        return LabelSpec(mol.raw_label_path,mol.raw_label_sha,mol.graph_count,True)

    def label_digests(self):
        return {dataset:self.label_spec(dataset).sha256 for dataset in ('mut','mol')}

    def rosters(self,u):
        base=self.base.base
        if u.dataset=='mut':
            archive=base.mut.archive
            s=self.source_roles[u.backbone,u.seed]
            a,h=(archive.expected(u.backbone,u.case,r) for r in ('A','H'))
            veto=set(archive.held)
        else:
            r=base.mol.roles
            s=r['train']+r['val']
            a,h=(r[u.case+'_'+role] for role in ('A','H'))
            veto=set(r['H0_H']+r['H3_H'])
        if len(set(a))!=len(a) or len(set(h))!=len(h) or (set(a)&set(h)) or (set(a)|set(h))&set(s):
            raise PermissionError('Frozen source, A and H rosters overlap')
        if not set(h)<=veto:
            raise PermissionError('H is outside the global evaluation veto')
        source=self.source_veto if u.dataset=="mut" else frozenset(s)
        return a,h,Grant(frozenset(a),frozenset(veto),source)

    def evaluation_labels(self,folder,plan,expected):
        from s11b_seal import blind_seal
        if not isinstance(expected,str):
            raise PermissionError('An original S11B blind digest is required')
        token,snapshot=blind_seal(folder,plan,self,verify=True,snapshot=True)
        if token!=expected:
            raise PermissionError('Original S11B blind digest differs')
        try:
            self.verify_inputs()
        except (ValueError,OSError) as error:
            raise PermissionError('Changed upstream input before H access') from error
        grants={}
        for u in units(plan):
            a,h,grant=self.rosters(u)
            if not np.array_equal(snapshot[u.name][1]['H_ids'],h):
                raise PermissionError('Blind score order differs from registered H grant')
            grants[u.dataset,u.backbone,u.case]=h
        labels={}
        for dataset in ('mut','mol'):
            member={k:v for k,v in grants.items() if k[0]==dataset}
            if not member:
                continue
            ids=sorted({i for v in member.values() for i in v})
            with LabelFile(self.label_spec(dataset),ids) as reader:
                all_y=reader.read(ids)
            lut=dict(zip(ids,all_y,strict=True))
            labels.update({k:np.asarray([lut[i] for i in v],dtype=np.int8) for k,v in member.items()})
        return labels,snapshot
