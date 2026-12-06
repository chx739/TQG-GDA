"""Pinned upstream inputs, frozen scores, and two separately authorized H readers."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
from hashlib import file_digest
import os
from pathlib import Path

import numpy as np

from s9_io import ROOT, S8, S8B, S8C, check, load, max_error, units
from access import _records
from common import Unit as S8Unit
from features import Inputs, model_paths, raw_graphs
from residual import ranking, reference_values
from s8c_assets import Assets as S6Assets
from s9_features import undirected
from s9_math import fusion, platt

S8C_SHA = '74b80a8b6d7798b7831a4d0a250ed3504aad92a667643d84145df6160d068389'
S8_SHA = '6e743d44e62cb0c3d73e21658d2bb81d5f26cc1b3912e31a5d6cf7a1de34e4a7'
S8B_LOADER_SHA = '6acfedc82329bdbe6a0c499536b82cc98887318ae9a1f87eae889c8b8a2c7ddc'
S8C_MEMBERS = ('results/blind_artifacts.json','results/blind_predictions.npz')


@dataclass(frozen=True)
class Scores:
    ids: np.ndarray
    gine: np.ndarray
    wl: np.ndarray
    rank: np.ndarray
    fusion: np.ndarray
    gine_cal: np.ndarray
    fixed_calls: np.ndarray


@dataclass(frozen=True)
class Anchor:
    train: list
    cal: list
    a: Scores
    h: Scores
    refs: np.ndarray
    alpha: float
    intercept: float
    errors: dict


@dataclass(frozen=True)
class GraphRoles:
    train: list
    cal: list
    adaptation: list
    held: list


def _scores(ids,g,w,r,f,c,b):
    arrays = [np.asarray(v) for v in (ids,g,w,r,f,c,b)]
    if not all(v.shape == (len(ids),) and np.isfinite(v).all() for v in arrays):
        raise ValueError('Invalid upstream score arrays')
    return Scores(*arrays)


@dataclass(frozen=True)
class Assets:
    mut: FrozenS8
    mol: S6Assets
    s8c: dict
    s8c_meta: dict
    pins: dict

    @classmethod
    def open(cls, plan, *, verify_all=True):
        loader = check(S8B/'scripts/s8b_assets.py', S8B_LOADER_SHA)
        from s8b_assets import FrozenS8

        if (plan['s8_sha256'] != S8_SHA or plan['s8c_blind_sha256'] != S8C_SHA
                or plan['seed'] != 3405 or plan['gates']['oracle_rho'] not in plan['cv']['rho']
                or plan['independent_test'] is not False or not plan['diagnostic_only']):
            raise ValueError('Unregistered upstream or evaluation designation')
        roster = plan['mutagenicity']
        s8_plan = dict(s8_sha256=S8_SHA,independent_test=False,diagnostic_only=True,track='B',
                       splits=roster['splits'],cases=roster['cases'],seeds=roster['seeds'])
        mut = FrozenS8.open(s8_plan)
        cfg = load(S8C/'configs/plan.json')
        mol = S6Assets.open(cfg)
        s8c = load(check(S8C/'blind_manifest.json',S8C_SHA))
        if (s8c['s6'] != cfg['s6'] or s8c['assets'] != mol.digest_map
                or s8c['raw_label_sha256'] != mol.raw_label_sha):
            raise ValueError('S8c blind lineage does not bind the S6 inputs')
        if len(units(plan)) != 34 or plan['molhiv'] != {'cases':['H0','H3'],'backbones':['full_gine','strict_gine']}:
            raise ValueError('Expected all 34 registered units')
        pins = dict(mut.manifest['inputs'],**mol.digest_map)
        pins[str(loader.relative_to(ROOT))] = S8B_LOADER_SHA
        for folder, manifest, frozen, pins_key in (
                (S8,mut.manifest,S8_SHA,'manifest_frozen.json'),(S8C,s8c,S8C_SHA,'blind_manifest.json')):
            pins[str((folder/pins_key).relative_to(ROOT))] = frozen
            members = manifest['files'].copy()
            if folder == S8C:
                members.update(manifest['code'])
            for name,digest in members.items():
                path = folder/name
                if path.resolve() == mol.raw_label_path.resolve() or path.name.endswith('_graph_labels.txt'):
                    raise PermissionError('Evaluation label archives are forbidden inputs to blind replay')
                if verify_all or (folder == S8C and name in S8C_MEMBERS):
                    check(path,digest)
                pins[str(path.relative_to(ROOT))] = digest
        if verify_all:
            for name,digest in s8c['dependencies'].items():
                check(ROOT/name,digest)
                pins[name] = digest
        meta = load(S8C/'results/blind_artifacts.json')
        if meta['roles'] != mol.roles:
            raise ValueError('S8c/S6 rosters differ')
        return cls(mut,mol,s8c,meta,pins)

    def anchor(self,unit):
        if unit.dataset == 'mut':
            return self.mut_anchor(unit)
        return self.mol_anchor(unit)

    def mut_item(self,unit):
        return self.mut.unit(S8Unit('B',unit.backbone,unit.case,unit.seed))

    def graph_roles(self,unit):
        if unit.dataset == 'mut':
            r=self.mut_item(unit)['roles']
            return GraphRoles(r['source'],r['calibration'],r['target'],r['evaluation'])
        r=self.mol.roles
        return GraphRoles(r['train'],r['val'],r[unit.case+'_A'],r[unit.case+'_H'])

    def mut_anchor(self,unit):
        item = self.mut_item(unit)
        roles = item['roles']
        main = item['suites']['main']
        ref = main['source']['reference']
        alpha = main['source']['temperature']['alpha']
        path,_=model_paths(S8,unit.backbone,unit.seed,'B')
        with np.load(check(path,self.mut.member(path)),allow_pickle=False) as f:
            ids,gine,wl=(f[k] for k in ('ids','gine','wl'))
        positions={gid:i for i,gid in enumerate(ids.tolist())}

        def indices(roster):
            return np.array([positions[i] for i in roster],dtype=np.int64)

        ref_ids = list(map(int,ref['reference_ids']))
        ri = indices(ref_ids)
        if ranking.fit_reference(ref_ids,gine[ri],wl[ri]) != ref:
            raise ValueError('S8 rank reference replay differs')
        c = indices(roles['calibration'])
        y = self.mut.source_truth(unit.backbone,roles['calibration'])
        a_g,b_g = platt(gine[c],np.array([y[i] for i in roles['calibration']]))

        def fetch(ids):
            ix = indices(ids)
            g,w = gine[ix],wl[ix]
            r,b,cut = reference_values(ref,ids,g,w)
            return _scores(ids,g,w,r,alpha*(r-cut),a_g*g+b_g,b),cut

        a,cut = fetch(roles['target'])
        h,_ = fetch(roles['evaluation'])
        metrics = main['methods']
        errors = {k:max_error(k,v,s,1e-12) for k,v,s in (
            ('gine',h.gine,metrics['gine']['score']),('wl',h.wl,metrics['wl']['score']),
            ('rank',h.rank,metrics['fixed_fusion']['score']),('base',h.fusion,metrics['fixed_fusion']['logit']),
            ('cut',cut,main['source']['t0']))}
        if not np.array_equal(h.fixed_calls,metrics['fixed_fusion']['natural']):
            raise ValueError('S8 natural boundary decisions differ')
        position = {gid:i for i,gid in enumerate(a.ids.tolist())}
        return Anchor(roles['source'],roles['calibration'],a,h,np.array([position[i] for i in ref_ids]),
                      alpha,-alpha*cut,errors)

    def mol_anchor(self,unit):
        role, ar = unit.case+'_H',unit.case+'_A'
        model = unit.backbone
        cfg = self.s8c_meta['models'][model]
        alpha,beta = (cfg['base_calibration'][key] for key in ('alpha','beta'))
        ga,gb = (cfg['gine_calibration'][key] for key in ('alpha','beta'))
        with np.load(S8C/'results/blind_predictions.npz',allow_pickle=False) as f:
            scores = {}
            for tag,suffix in (('h',''),('a','__reference')):
                scores[tag] = [f[f'{model}__{role}__{key}{suffix}'] for key in (
                    'gine_raw','wl_raw','fixed_fusion_rank','fixed_fusion_cal')]
        g,w,r,s = scores['a']
        a = _scores(self.mol.roles[ar],g,w,r,s,ga*g+gb,(s>=0).astype(np.int8))
        g,w,r,s = scores['h']
        h = _scores(self.mol.roles[role],g,w,r,s,ga*g+gb,(s>=0).astype(np.int8))
        errors = {}
        for tag,row in (('a',a),('h',h)):
            rank = fusion(row.gine,row.wl,a.gine,a.wl)
            errors[f'{tag}_rank'] = max_error('S8c midrank',rank,row.rank,1e-12)
            errors[f'{tag}_base'] = max_error('S8c Platt',alpha*rank+beta,row.fusion,1e-12)
        for name,saved in ((model,h.gine),('wl',h.wl)):
            errors[name] = max_error(name,saved,self.mol.predictions[name]['scores'][role]['score'],1e-12)
        return Anchor(self.mol.roles['train'],self.mol.roles['val'],a,h,np.arange(len(a.ids)),alpha,beta,errors)

    def source_labels(self,unit,anchor):
        if unit.dataset == 'mol':
            return self.mol.source['train'],self.mol.source['val']
        ids = anchor.train + anchor.cal
        y = self.mut.source_truth(unit.backbone,ids)
        return tuple(np.asarray([y[i] for i in role],dtype=np.int8) for role in (anchor.train,anchor.cal))

    def graphs(self,unit,ids):
        if unit.dataset == 'mut':
            archive = self.mut.archive
            records = raw_graphs(archive,Inputs(archive),unit.backbone,unit.seed,ids)
            for gid in ids:
                yield gid,records[gid][:3]
            return
        with np.load(self.mol.graph_path,allow_pickle=False) as f:
            atoms,edges,bonds,pn,pe = (f[k] for k in ('x','edge_index','edge_attr','node_ptr','edge_ptr'))
        for gid in ids:
            nei = slice(pe[gid],pe[gid+1])
            pairs,types = undirected(edges[:,nei],bonds[nei,0])
            yield gid,(atoms[pn[gid]:pn[gid+1],0],pairs,types)

    def read_labels(self,folder,plan,token):
        from s9_seal import blind_seal

        if not isinstance(token,str) or blind_seal(folder,plan,self,verify=True) != token:
            raise PermissionError('The complete registered S9 blind freeze is required')
        archive = self.mut.archive
        result = {}
        for split in plan['mutagenicity']['splits']:
            for case in plan['mutagenicity']['cases']:
                ids = archive.expected(split,case,'H')
                labels = _records(list(ids),set(ids),archive.raw_label_meta())
                result['mut',split,case] = np.array([labels[gid] for gid in ids],dtype=np.int8)
        target = _read_mol_labels(self.mol)
        for u in units(plan):
            if u.dataset=='mol':
                result['mol',u.backbone,u.case] = target[u.case+'_H']
        return result


def _read_mol_labels(mol):
    """Called only after the complete S9 blind-manifest grant."""
    target = {r:mol.roles[r] for r in ('H0_H','H3_H')}
    allow = set(target['H0_H']+target['H3_H'])
    if allow.intersection(mol.roles['H0_A']+mol.roles['H3_A']+mol.roles['train']+mol.roles['val']):
        raise PermissionError('The S6 target grant overlaps another role')
    result = {}
    with os.fdopen(os.open(mol.raw_label_path,os.O_RDONLY|os.O_NOFOLLOW),'rb') as stream:
        def identity():
            stamp = os.fstat(stream.fileno())
            return stamp.st_size,stamp.st_mtime_ns,stamp.st_ctime_ns
        before = identity()
        if file_digest(stream,'sha256').hexdigest()!=mol.raw_label_sha:
            raise PermissionError('S6 raw-label archive changed')
        stream.seek(0)
        count = 0
        with gzip.GzipFile(fileobj=stream) as records:
            for gid,record in enumerate(records):
                count += 1
                if gid in allow:
                    code = record.strip()
                    if code not in (b'0',b'1'):
                        raise ValueError('Invalid evaluation label')
                    result[gid] = code[0]-48
        if before != identity() or count != mol.graph_count or set(result)!=allow:
            raise PermissionError('S6 raw-label identity or authorized roster changed')
    return {role:np.array([result[gid] for gid in ids],dtype=np.int8) for role,ids in target.items()}
