"""S8/S6 anchor identities, frozen source grants and S10b-gated H reads."""
from dataclasses import dataclass

import numpy as np

from s10b_io import ROOT,S8,S8B,S8C,S9,S10A,check,load,groups,read_npz,units
from s9_assets import Assets as FrozenAssets, _read_mol_labels
from s8c_io import S6
from access import _records, S7_RUN
from features import model_paths

FROZEN = {
    's8_sha256':'6e743d44e62cb0c3d73e21658d2bb81d5f26cc1b3912e31a5d6cf7a1de34e4a7',
    's8b_blind_sha256':'252a05547f7656f4256ab293ef7476261cfed1601fc3202bb9a661ea26f47215',
    's8c_blind_sha256':'74b80a8b6d7798b7831a4d0a250ed3504aad92a667643d84145df6160d068389',
    's6':{'a':'835231362fa926ba5b63fbee3d56d00eded8196863e42f2c1590ce804700f873',
          'b':'cfc2c3e024ab202d8ba030ea7845a844332986919a40263f50cfc58ceec29bf5'},
}
# The label readers are transitively bound by the S8/S8c asset pins. These
# source-only helpers are outside those manifests.
CODE = {
    'cela/warmup.py':'dcd962715327e1478ff552a35f0c945dbe6f2c8ba8e9a486d241efec84b6b7f8',
    'cela/model.py':'925c8dca329f4ba35d707eef858b83b6d801c3118a15da8fe7571b427fa43342',
    'cela/data.py':'e13b0d56bd9ce7e0036b2ac7e19f4365190c199df89ce7899dd84a36f8e07bc8',
    'experiments/s2_Mutagenicity单源P1与强基线_20261128/scripts/neural.py':
        '49d095b3970021d0f7224041c2dd9c546dc7efdded5fe4256afa2c7eaee19392',
    str((S9/'scripts/s9_assets.py').relative_to(ROOT)):'245dbd5c5586a115a6119bca8ad02da1cc02c98eb48dcac5d3cc2510b2caefa5',
    str((S9/'scripts/s9_io.py').relative_to(ROOT)):'a0bf872e3aceb5f4e36a03a11a0b51044dbcf2bd5cb44bda516a85c2324b6563',
    str((S9/'scripts/s9_math.py').relative_to(ROOT)):'40cea2f87d660e4fc1861b5bb65b5fa2d995389a6bffa0d0c0896d139a334ddc',
}
STATS_SHA='6a42a88a101dd35f74544a58fe7e489e565c4734f50434f211c9171ebe4ae4d2'


@dataclass(frozen=True)
class Assets:
    frozen: FrozenAssets
    pins: dict

    @classmethod
    def open(cls,plan):
        if any(plan[k]!=v for k,v in FROZEN.items()) or plan['independent_test'] is not False or plan['seed']!=3405:
            raise ValueError('Unexpected upstream registration')
        s9 = dict(FROZEN,seed=plan['seed'],mutagenicity=plan['mutagenicity'],molhiv=plan['molhiv'],
                  diagnostic_only=True,independent_test=False,gates={'oracle_rho':.01},cv={'rho':[.01]})
        base = FrozenAssets.open(s9)
        pins = base.pins.copy()
        manifest=S8B/'results/blind_manifest.json'
        pins[str(manifest.relative_to(ROOT))]=plan['s8b_blind_sha256']
        size_files=load(check(manifest,plan['s8b_blind_sha256']))['files']
        if load(manifest)['s8_sha256']!=plan['s8_sha256']:
            raise ValueError('S8b size lineage differs')
        stats = S10A/'scripts/s10_stats.py'
        pins[str(stats.relative_to(ROOT))]=STATS_SHA
        for name,digest in CODE.items():
            pins[name]=digest
        if load(S8C/'configs/plan.json')['s6']!=plan['s6']:
            raise ValueError('S8c S6 registration differs')
        for key,roster in groups(plan).items():
            first=roster[0]
            if first.dataset=='mut':
                archive=base.mut.archive
                p,meta=archive.s7_model('B',first.backbone,first.seed)
                path=S7_RUN/'models'/first.backbone/str(first.seed)/'B-models/gine_meanmax/source.pt'
                pins[str(p.relative_to(ROOT))]=archive.s7_member(p)
                pins[str(path.relative_to(ROOT))]=archive.s7_member(path)
                sizes=f'results/features/{first.backbone}-{first.seed}.npz'
                pins[str((S8B/sizes).relative_to(ROOT))]=size_files[sizes]
                for name in ('train','val','cal'):
                    if set(meta['roles'][name])-archive.allowed_source(first.backbone):
                        raise PermissionError('Unregistered S7 source role')
        for name,digest in pins.items():
            if ROOT/name==base.mol.raw_label_path or (ROOT/name).name.endswith('_graph_labels.txt'):
                raise PermissionError('A raw label file cannot be a blind input')
            check(ROOT/name,digest)
        return cls(base,pins)

    def member(self,p):
        return check(p,self.pins[str(p.relative_to(ROOT))])

    def anchor(self,u):
        return self.frozen.anchor(u)

    @property
    def label_digest(self):
        return self.frozen.mol.raw_label_sha

    def source_info(self,u):
        if u.dataset=='mut':
            a=self.frozen.mut.archive
            _,obj=a.s7_model('B',u.backbone,u.seed)
            ids={r:obj['roles'][r] for r in ('train','val','cal')}
            union=sum(ids.values(),[])
            truth=self.frozen.mut.source_truth(u.backbone,union)
            return ids,{r:np.array([truth[i] for i in seq],dtype=np.int64) for r,seq in ids.items()}
        mol=self.frozen.mol
        return {r:mol.roles[r] for r in ('train','val')},{r:mol.source[r] for r in ('train','val')}

    def mut_reference(self,u):
        path,_=model_paths(S8,u.backbone,u.seed,'B')
        return read_npz(self.member(path),('ids','gine'))

    def role_sizes(self,u,a,h):
        if u.dataset=='mut':
            path=S8B/'results/features'/f'{u.backbone}-{u.seed}.npz'
            z=read_npz(self.member(path),('ids','sizes'))
            lut=dict(zip(z['ids'],z['sizes'][:,0],strict=True))
            return tuple(np.asarray([lut[g] for g in seq]) for seq in (a,h))
        data=read_npz(self.member(self.frozen.mol.graph_path),('node_ptr',))
        sizes=np.diff(data['node_ptr'])
        return sizes[a],sizes[h]

    def read_labels(self,folder,plan,token):
        from s10b_seal import blind_manifest
        if not isinstance(token,str):
            raise PermissionError('The complete S10b blind freeze is required')
        digest,snapshot=blind_manifest(folder,plan,self,verify=True,return_snapshot=True)
        if digest!=token:
            raise PermissionError('The complete S10b blind freeze is required')
        try:
            for name,digest in self.pins.items():
                check(ROOT/name,digest)
        except (OSError,ValueError) as error:
            raise PermissionError('Upstream dependency changed after blind freeze') from error
        archive=self.frozen.mut.archive
        authorized={}
        for u in units(plan):
            ids=(archive.expected(u.backbone,u.case,'H') if u.dataset=='mut'
                 else self.frozen.mol.roles[u.case+'_H'])
            if not np.array_equal(snapshot[1][u.name+'__ids_H'],ids):
                raise PermissionError('Frozen scoring order differs from the H label grant')
            authorized[u.dataset,u.backbone,u.case]=list(ids)
        result={}
        mol=_read_mol_labels(self.frozen.mol) if plan['molhiv']['backbones'] else {}
        for key,ids in authorized.items():
            if key[0]=='mut':
                y=_records(list(ids),set(ids),archive.raw_label_meta())
                result[key]=np.asarray([y[g] for g in ids],dtype=np.int8)
            else:
                result[key]=mol[key[2]+'_H']
        return result,snapshot
