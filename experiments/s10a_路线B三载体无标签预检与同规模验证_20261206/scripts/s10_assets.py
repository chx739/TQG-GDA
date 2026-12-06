"""Read frozen structural inputs and authorize scoring only against S10a's seal."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from s10_io import ROOT, S8, S8B, S8B_MANIFEST, S8C, S9, check, load, read_arrays, units
from s9_assets import Assets as Upstream, _read_mol_labels
from s9_features import Raw
from s8c_extract import feature_path
from access import _records, S2
from features import Inputs, source_manifest

FROZEN_DIGESTS = {
    's8_sha256':'6e743d44e62cb0c3d73e21658d2bb81d5f26cc1b3912e31a5d6cf7a1de34e4a7',
    's8b_sha256':'252a05547f7656f4256ab293ef7476261cfed1601fc3202bb9a661ea26f47215',
    's8c_sha256':'74b80a8b6d7798b7831a4d0a250ed3504aad92a667643d84145df6160d068389',
    's9_sha256':'dd0d51dc63733932ddc65b6b7b66e922d19e2f54186f92a85ac8b1d317b25083',
}

def s8b_feature_files(unit):
    stem = S8B/'results/features'/f'{unit.backbone}-{unit.seed}'
    return stem.with_suffix('.npz'),stem.with_suffix('.json')

@dataclass(frozen=True)
class Role:
    ids: np.ndarray
    sizes: np.ndarray
    counts: np.ndarray
    mean: np.ndarray
    maximum: np.ndarray
    q90: np.ndarray
    mean_max: np.ndarray
    gine: np.ndarray
    wl: np.ndarray


@dataclass(frozen=True)
class Data:
    roles: tuple
    y: np.ndarray
    y_cal: np.ndarray
    anchor: object
    head_mean: np.ndarray
    vocabulary: tuple


def indices(ids, required):
    order = {int(g): i for i, g in enumerate(ids)}
    return np.array([order[int(g)] for g in required], dtype=np.int64)


def tu_edges(edges,bonds,n):
    records,pairs=set(),{}
    for (i,j),bond in zip(edges,bonds,strict=True):
        i,j,bond=int(i),int(j),int(bond)
        key=(min(i,j),max(i,j))
        if not 0<=key[0]<key[1]<n or (i,j) in records or (key in pairs and pairs[key]!=bond):
            raise ValueError('Invalid TU structural edge')
        records.add((i,j))
        pairs[key]=bond
    keys=sorted(pairs)
    return keys,[pairs[k] for k in keys]


def rooted_counts(raw, roster, train):
    # Retain ring-role intersections of frozen S9 root signatures.
    linear = raw.signatures.astype(np.int64) * 3 + raw.ring
    s,_ = raw.nodes(train)
    freq = Counter(linear[s].tolist())
    def signature(code):
        atom,neighbors=raw.vocabulary[code//3]
        return (atom,tuple(map(tuple,neighbors)),code%3)
    vocab = sorted(freq, key=lambda code: (-freq[code], signature(code)))[:31]
    other = len(vocab)
    lut = np.full(len(raw.vocabulary)*3, other, dtype=np.int32)
    lut[vocab] = np.arange(len(vocab))
    out = []
    for ids in roster:
        i, sizes = raw.nodes(ids)
        graph = np.repeat(np.arange(len(ids)), sizes)
        width = other + 1
        table = np.bincount(graph*width + lut[linear[i]], minlength=len(ids)*width)
        out.append((sizes, table.reshape(-1, width)))
    return (*map(signature,vocab),'OTHER'),out


@dataclass(frozen=True)
class Assets:
    base: Upstream
    b: dict
    nine: dict
    pins: dict

    @classmethod
    def open(cls, plan, *, verify_all=True, restrict=None):
        upstream_plan = load(S9/'configs/plan.json')
        if (list(units(plan)) != list(units(upstream_plan)) or plan['seed'] != 3405
                or any(plan[k]!=v for k,v in FROZEN_DIGESTS.items())):
            raise ValueError('Unexpected S10a roster')
        # Frozen digests come from the registration, with no diagnostic labels
        # or evaluation outputs in the blind input index.
        paths = {S8/'manifest_frozen.json': plan['s8_sha256'], S8B_MANIFEST: plan['s8b_sha256'],
                 S8C/'blind_manifest.json': plan['s8c_sha256'], S9/'blind_manifest.json': plan['s9_sha256']}
        docs = {p:load(check(p, digest)) for p,digest in paths.items()}
        b, nine = docs[S8B_MANIFEST], docs[S9/'blind_manifest.json']
        if (plan['independent_test'] is not False or not plan['diagnostic_only']
                or b['s8_sha256'] != plan['s8_sha256'] or docs[S8C/'blind_manifest.json']['s6'] != plan['s6']
                or nine['units'] != [vars(u) for u in units(plan)] or not nine['diagnostic_only']):
            raise ValueError('S10a lineage is not registered')
        for key, p in (('s8_sha256',S8/'manifest_frozen.json'),('s8c_blind_sha256',S8C/'blind_manifest.json')):
            if upstream_plan[key] != paths[p] or nine['upstream'][str(p.relative_to(ROOT))] != paths[p]:
                raise ValueError('S9 lineage differs from S10a registration')
        for name in ('configs/plan.json','scripts/s9_io.py','scripts/s9_assets.py','scripts/s9_features.py','scripts/s9_math.py'):
            check(S9/name,nine['code'][name])
        base = Upstream.open(upstream_plan, verify_all=verify_all)
        if nine['mol_raw_label_sha256'] != base.mol.raw_label_sha:
            raise ValueError('Molecular raw label digest differs')
        pins = {str(p.relative_to(ROOT)):d for p,d in paths.items()}
        pins.update(base.pins)
        pins.update({str((S9/name).relative_to(ROOT)):digest for name,digest in nine['code'].items()
                     if name in ('configs/plan.json','scripts/s9_io.py','scripts/s9_assets.py',
                                 'scripts/s9_features.py','scripts/s9_math.py')})
        for unit in units(plan) if restrict is None else restrict:
            members = [(S9, nine, f'results/cache/{unit.graph_key}.{suffix}') for suffix in ('npz','json')]
            if unit.dataset == 'mut':
                members.extend((S8B,b,p.relative_to(S8B).as_posix()) for p in
                               s8b_feature_files(unit))
            else:
                roles = ['train','val',unit.case+'_A',unit.case+'_H']
                members.extend((S8C,base.s8c,feature_path(S8C,unit.backbone,r).relative_to(S8C).as_posix())
                               for r in roles)
                members.append((S8C,base.s8c,'results/wl.npz'))
            for folder, manifest, name in members:
                p = folder/name
                key, digest = str(p.relative_to(ROOT)), manifest['files'][name]
                if verify_all and key not in pins:
                    check(p,digest)
                pins[key] = digest
        return cls(base,b,nine,pins)

    def member(self, path):
        return check(path,self.pins[str(path.relative_to(ROOT))])

    def verify_inputs(self):
        for path,digest in self.pins.items():
            check(ROOT/path,digest)

    def anchor(self, unit):
        return self.base.anchor(unit)

    def role_sizes(self, unit, a_ids, h_ids):
        path=self.member(S9/'results/cache'/f'{unit.graph_key}.npz')
        z=read_arrays(path,('ids','ptr'))
        size=np.diff(z['ptr'])
        return size[indices(z['ids'],a_ids)],size[indices(z['ids'],h_ids)]

    @property
    def label_digest(self):
        return self.base.mol.raw_label_sha

    def data(self, unit):
        a = self.base.anchor(unit)
        roster = (a.train, a.cal, a.a.ids, a.h.ids)
        raw_path = self.member(S9/'results/cache'/f'{unit.graph_key}.npz')
        self.member(raw_path.with_suffix('.json'))
        raw = Raw.load(raw_path)
        vocab, counts = rooted_counts(raw, roster, a.train)
        if unit.dataset == 'mut':
            path = s8b_feature_files(unit)[0]
            z = read_arrays(self.member(path), ('ids','sizes','full','q90','gine','wl','head_delta'))
            head = z['head_delta'][128:192]
            zs = []
            for r in roster:
                ix = indices(z['ids'], r)
                zs.append({k:z[k][ix] for k in ('full','q90','gine','wl','sizes')})
        else:
            names = ['train','val',unit.case+'_A',unit.case+'_H']
            w = read_arrays(self.member(S8C/'results/wl.npz'),
                            [f'{s}__{k}' for s in names for k in ('score','sizes')])
            zs = []
            for name,r in zip(names,roster,strict=True):
                z = read_arrays(self.member(feature_path(S8C,unit.backbone,name)), ('ids','full','q90','score','w'))
                if not np.array_equal(z['ids'], r):
                    raise ValueError('S8c feature roster differs')
                head = z['w'][256:384]
                zs.append(dict(full=z['full'],q90=z['q90'],gine=z['score'],wl=w[name+'__score'],
                               sizes=w[name+'__sizes']))
        roles = []
        for ids,(sizes,tab),z in zip(roster,counts,zs,strict=True):
            if not np.array_equal(z['sizes'][:,0],sizes):
                raise ValueError('S9 and S8b/S8c graph sizes disagree')
            d = z['full'].shape[1]//4
            mean,maxi = z['full'][:, 2*d:3*d],z['full'][:, 3*d:]
            roles.append(Role(np.asarray(ids),sizes,tab,mean,maxi,z['q90'],z['full'][:,2*d:],z['gine'],z['wl']))
        for want,got in zip((a.a,a.h),roles[2:],strict=True):
            if not np.array_equal(want.gine,got.gine) or not np.array_equal(want.wl,got.wl):
                raise ValueError('Frozen score anchors and features differ')
        y, yc = self.base.source_labels(unit,a)
        return Data(tuple(roles),y,yc,a,head,vocab)

    def graphs(self, unit, ids):
        if unit.dataset == 'mol':
            yield from self.base.graphs(unit, ids)
            return
        # NumPy-only TU structural reader for base Python. Each graph span
        # remains bound to the same byte digest as the upstream loader.
        archive = self.base.mut.archive
        inputs = Inputs(archive)
        path, manifest = source_manifest(archive,inputs,unit.backbone,unit.seed)
        index = inputs.read((path.parent/manifest['tu_index']).resolve(),archive.s3['feature_index_sha256'])
        cfg = inputs.read(S2/'config.json',archive.s2['config_sha256'])
        directory = Path(cfg['datasets']['Mutagenicity']['raw_dir'])
        with ((directory/'Mutagenicity_A.txt').open('rb') as adjacency,
              (directory/'Mutagenicity_edge_labels.txt').open('rb') as bond,
              (directory/'Mutagenicity_node_labels.txt').open('rb') as atoms):
            for gid in ids:
                record = index[str(gid)]
                arrays = []
                for field, stream in (('A',adjacency),('edge_labels',bond),('node_labels',atoms)):
                    start, n, digest = record['spans'][field]
                    stream.seek(start)
                    buf = stream.read(n)
                    if len(buf) != n or sha256(buf).hexdigest() != digest:
                        raise PermissionError(f'TU structural byte grant differs for {gid}')
                    width = 2 if field == 'A' else 1
                    arrays.append(np.loadtxt(BytesIO(buf), delimiter=',',dtype=np.int64,ndmin=2)
                                  if n else np.empty((0,width),dtype=np.int64))
                edges, bonds, labels = arrays
                e,b = tu_edges(edges-record['first_node'],bonds[:,0],len(labels))
                yield gid, (labels[:,0],e,b)

    def read_labels(self, folder, plan, token):
        from s10_seal import blind_manifest
        if not token or blind_manifest(folder, plan, self, verify=True) != token:
            raise PermissionError('The complete S10a blind freeze is required')
        try:
            self.verify_inputs()
        except (OSError, ValueError) as error:
            raise PermissionError('S10a upstream inputs changed after sealing') from error
        archive = self.base.mut.archive
        result = {}
        for u in units(plan):
            key = (u.dataset,u.backbone,u.case)
            if u.dataset == 'mut' and key not in result:
                ids = archive.expected(u.backbone, u.case, 'H')
                truth = _records(list(ids),set(ids),archive.raw_label_meta())
                result[key] = np.array([truth[i] for i in ids],dtype=np.int8)
        target = _read_mol_labels(self.base.mol)
        for u in units(plan):
            if u.dataset == 'mol':
                result[u.dataset,u.backbone,u.case] = target[u.case+'_H']
        return result
