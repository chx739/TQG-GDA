"""Pin S10a blind lineage, expose source-only fitting and separate target transforms."""
from dataclasses import dataclass
from io import BytesIO

import numpy as np

from s11_io import ROOT,S8B,S8C,S9,S10A,check,load,read_arrays,units
from s10_assets import Assets as Upstream, indices, s8b_feature_files
from s9_features import Raw
from s8c_extract import feature_path
from s9_assets import _read_mol_labels
from access import _records

S10_SHA='e8e90611ec4acbd95ca8009adaa45616ad474e52a441845144d1f41fe3a0058a'
MODULES=('assets','linear','laplacian','exposure','stats','io','seal')


@dataclass(frozen=True)
class Features:
    ids: np.ndarray
    sizes: np.ndarray
    mean: np.ndarray
    mean_max: np.ndarray

    def take(self,rows):
        return Features(*(v[rows] for v in vars(self).values()))


@dataclass(frozen=True)
class Source:
    train: Features
    cal: Features
    y: np.ndarray
    yc: np.ndarray
    chemical: Raw


def trim_raw(raw,ids):
    ix,sizes=raw.nodes(ids)
    signatures=raw.signatures[ix]
    vocab,new=np.unique(signatures,return_inverse=True)
    return Raw(np.asarray(ids),np.r_[0,np.cumsum(sizes)],raw.atoms[ix],new,raw.ring[ix],
               raw.degrees[ix],raw.shell[ix],[raw.vocabulary[v] for v in vocab])


@dataclass(frozen=True)
class Assets:
    upstream: Upstream
    pin: dict
    pins: dict
    old_plan: dict

    @classmethod
    def open(cls,plan):
        manifest=S10A/'blind_manifest.json'
        if plan['s10a_blind_sha256']!=S10_SHA or plan['independent_test'] is not False:
            raise PermissionError('Unregistered S10a lineage')
        frozen=load(check(manifest,S10_SHA))
        plan_path=check(S10A/'configs/plan.json',frozen['code']['configs/plan.json'])
        old=load(plan_path)
        if (list(units(old))!=list(units(plan)) or frozen['units']!=[vars(u) for u in units(plan)] or
                frozen['independent_test'] is not False or not frozen['diagnostic_only'] or
                old['laplacian']['operator']!=plan['wl']['operator'] or old['laplacian']['k']!=plan['wl']['k'] or
                old['laplacian']['wl_depth']!=plan['wl']['depth'] or old['laplacian']['rho']!=plan['rho'] or
                old['laplacian']['trace_floor']!=plan['wl']['trace_floor']):
            raise PermissionError('S11A and sealed S10a anchor protocols disagree')
        base=Upstream.open(old)
        if frozen['upstream']!=base.pins or frozen['mol_raw_label_sha256']!=base.label_digest:
            raise PermissionError('Frozen S10a upstream bindings differ')
        pins=dict(base.pins)
        pins[str(manifest.relative_to(ROOT))]=S10_SHA
        for section in ('code','files'):
            for path,digest in frozen[section].items():
                p=S10A/path
                check(p,digest)
                pins[str(p.relative_to(ROOT))]=digest
        if any(str((S10A/f'scripts/s10_{name}.py').relative_to(ROOT)) not in pins for name in MODULES):
            raise PermissionError('An S10a helper is missing its frozen digest')
        return cls(base,frozen,pins,old)

    @property
    def label_digest(self):
        return self.upstream.label_digest

    def verify_inputs(self):
        for name,digest in self.pins.items():
            check(ROOT/name,digest)

    def raw(self,u,ids):
        path=self.upstream.member(S9/'results/cache'/f'{u.graph_key}.npz')
        self.upstream.member(path.with_suffix('.json'))
        return trim_raw(Raw.load(path),ids)

    def _features(self,u,roles):
        if u.dataset=='mut':
            path=s8b_feature_files(u)[0]
            data=read_arrays(self.upstream.member(path),('ids','full','sizes'))
            for name,ids in roles.items():
                ix=indices(data['ids'],ids)
                full=data['full'][ix]
                p=full.shape[1]//4
                yield Features(np.asarray(ids),data['sizes'][ix,0],full[:,2*p:3*p],full[:,2*p:])
        else:
            wl=self.upstream.member(S8C/'results/wl.npz')
            sizes=read_arrays(wl,[f'{r}__sizes' for r in roles])
            for name,ids in roles.items():
                p=self.upstream.member(feature_path(S8C,u.backbone,name))
                data=read_arrays(p,('ids','full'))
                if not np.array_equal(data['ids'],ids):
                    raise PermissionError('Frozen S8c feature roster differs')
                full=data['full']
                p=full.shape[1]//4
                yield Features(np.asarray(ids),sizes[name+'__sizes'][:,0],full[:,2*p:3*p],full[:,2*p:])

    def source(self,u):
        # No target representations, scores or role-specific A_r enter this object.
        base=self.upstream.base
        if u.dataset=='mut':
            _,m=base.mut.archive.s7_model('B',u.backbone,u.seed)
            train,cal=(m['roles'][key] for key in ('train','cal'))
            labels=base.mut.source_truth(u.backbone,train+cal)
            y,yc=(np.asarray([labels[g] for g in ids],dtype=np.int8) for ids in (train,cal))
        else:
            train,cal=(base.mol.roles[key] for key in ('train','val'))
            y,yc=(base.mol.source[key] for key in ('train','val'))
        s,c=self._features(u,{'train':train,'val':cal})
        if len(set(train+cal))!=len(train)+len(cal):
            raise PermissionError('Source and calibration rosters overlap')
        raw=self.raw(u,np.r_[s.ids,c.ids])
        if not np.array_equal(np.diff(raw.ptr),np.r_[s.sizes,c.sizes]):
            raise PermissionError('Frozen structural sizes disagree with source features')
        return Source(s,c,np.asarray(y),np.asarray(yc),raw)

    def source_graphs(self,u,ids):
        return self.upstream.graphs(u,ids)

    def target(self,u):
        anchor=self.upstream.anchor(u)
        roles={u.case+'_A':anchor.a.ids,u.case+'_H':anchor.h.ids}
        a,h=self._features(u,roles)
        sa,sh=self.upstream.role_sizes(u,a.ids,h.ids)
        if not np.array_equal(sa,a.sizes) or not np.array_equal(sh,h.sizes):
            raise PermissionError('Frozen structural sizes disagree with target assets')
        raw=self.raw(u,np.r_[a.ids,h.ids])
        if not np.array_equal(np.diff(raw.ptr),np.r_[a.sizes,h.sizes]):
            raise PermissionError('Frozen target chemistry disagrees with the graph sizes')
        return anchor,a,h,raw

    def baseline(self,u):
        path=S10A/'results/blind'/f'{u.name}.npz'
        check(path,self.pin['files'][path.relative_to(S10A).as_posix()])
        return read_arrays(path,('a_ids','h_ids','excess_covariance|S|single__A','excess_covariance|S|single__H',
                                 'target_wl_laplacian/1|S|single__A','target_wl_laplacian/1|S|single__H'))

    def label_inputs(self,folder,plan,token):
        from s11_seal import blind_seal
        if not isinstance(token,str):
            raise PermissionError('The complete S11A blind freeze is required')
        digest,snapshot=blind_seal(folder,plan,self,verify=True,snapshot=True)
        if digest!=token:
            raise PermissionError('The complete S11A blind freeze is required')
        try:
            self.verify_inputs()
        except (OSError,ValueError) as error:
            raise PermissionError('An upstream dependency changed after sealing') from error
        archive=self.upstream.base.mut.archive
        mol=self.upstream.base.mol
        grant={}
        for u in units(plan):
            ids=archive.expected(u.backbone,u.case,'H') if u.dataset=='mut' else mol.roles[u.case+'_H']
            if not np.array_equal(snapshot[u.name][1]['H_ids'],ids):
                raise PermissionError('Blind H graph order differs from the label authorization')
            grant[u.dataset,u.backbone,u.case]=list(ids)
        out={}
        molecular=_read_mol_labels(mol) if any(k[0]=='mol' for k in grant) else {}
        for k,ids in grant.items():
            if k[0]=='mut':
                y=_records(ids,set(ids),archive.raw_label_meta())
                out[k]=np.asarray([y[g] for g in ids],dtype=np.int8)
            else:
                out[k]=molecular[k[2]+'_H']
        return out,snapshot
