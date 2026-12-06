"""Immutable receipts bind test, data, code, unit rosters and both phases."""
import hashlib

import numpy as np

from s10_blind import families, fusion_calls, fusion_cut, methods, variants
from s10_io import blind_files, encode, eval_file, load, node_file, read_arrays, save, sha, units
from s10_stats import q5


def hashes(folder, paths):
    result = {}
    root = folder.resolve()
    for p in sorted(set(paths)):
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root):
            raise PermissionError(f'Missing or unsafe artifact {p}')
        result[p.relative_to(folder).as_posix()] = sha(p)
    return result


def code_hashes(folder):
    names = ('README.md','EXPERIMENT_DESIGN.md','configs/plan.json','run.sh','.gitignore')
    return hashes(folder,[folder/n for n in names]+[p for name in ('scripts','tests')
                                                  for p in (folder/name).glob('*.py')])


def receipt(folder, count, transcript):
    return dict(count=count,transcript=transcript,
                code_sha256=hashlib.sha256(encode(code_hashes(folder))).hexdigest())


def binding(path, payload, verify):
    if verify:
        if path.is_symlink() or not path.is_file() or path.read_bytes() != encode(payload):
            raise PermissionError(f'Invalid or altered {path.name}')
    else:
        save(path,payload)
    return sha(path)


def validate_unit(folder, unit, assets, plan):
    mp, npz = blind_files(folder,unit)
    m,f = load(mp),read_arrays(npz)
    a = assets.anchor(unit)
    if m['unit'] != vars(unit) or m['anchor'] != a.errors or set(m['methods']) != set(methods(plan)):
        raise PermissionError('Blind method, unit or anchor differs')
    if (set(m['notes']) != set(families(plan)) or
            any(set(views)!=set(variants(family)) for family,views in m['notes'].items())):
        raise PermissionError('Incomplete carrier diagnostics')
    if not np.array_equal(f['h_ids'],a.h.ids) or not np.array_equal(f['a_ids'],a.a.ids):
        raise PermissionError('Frozen target IDs differ')
    if not np.array_equal(f['ref'],a.refs):
        raise PermissionError('Frozen reference IDs differ')
    for name, ar, he in (('gine_raw',a.a.gine,a.h.gine),('wl_raw',a.a.wl,a.h.wl),
                         ('fixed_fusion',a.a.rank,a.h.rank)):
        if not np.array_equal(f[name+'__A'],ar) or not np.array_equal(f[name+'__H'],he):
            raise PermissionError('Frozen baseline scores differ')
    if (not np.array_equal(f['fixed_fusion__H_logit'],a.h.fusion)
            or not np.array_equal(f['fixed_fusion__H_call'],a.h.fixed_calls)):
        raise PermissionError('Frozen baseline calls or logits differ')
    if not 0<m['pi_s']<1 or not np.isclose(m['pi_s'],f['oracle_sy'].mean(),rtol=0,atol=0):
        raise PermissionError('Invalid frozen source prior')
    for name,row in m['methods'].items():
        for role,n in (('A',len(a.a.ids)),('H',len(a.h.ids))):
            for key in (name+'__'+role,name+'__'+role+'_logit'):
                if f[key].shape!=(n,) or not np.isfinite(f[key]).all():
                    raise PermissionError('Incomplete predictions')
        cut = float(np.quantile(f[name+'__A'][a.refs],1-m['pi_s'])) if unit.dataset=='mol' else int((a.h.gine>0).sum())
        call = f[name+'__H_call']
        if row['cut']!=cut or call.shape!=a.h.ids.shape or not np.isin(call,(0,1)).all():
            raise PermissionError('Invalid frozen score budget or decision')
        if row['calibrated']!=(name!='wl_raw' or unit.dataset=='mut'):
            raise PermissionError('Invalid calibration eligibility')
        needs_boundary=unit.dataset=='mut' and '|' in name and name.rsplit('|',1)[-1] in ('wl','gine')
        if needs_boundary!=(row['natural_boundary'] is not None):
            raise PermissionError('Missing or unexpected natural rank boundary')
        if row['natural_boundary'] is not None:
            ix=a.refs
            expected=fusion_cut(f[name+'__A'][ix],f[name+'__tie_a'][ix],a.a.ids[ix],a.a.gine[ix])
            if list(expected)!=row['natural_boundary']:
                raise PermissionError('Changed lexicographic natural boundary')
            expected_call=fusion_calls(f[name+'__H'],f[name+'__tie'],a.h.ids,expected)
        elif name=='fixed_fusion':
            expected_call=a.h.fixed_calls
        else:
            logits=f[name+'__H_logit']
            expected_call=logits>=0 if unit.dataset=='mol' else logits>0
        if not np.array_equal(call,expected_call):
            raise PermissionError('Frozen natural decisions disagree with their threshold')
    if not np.isin(f['oracle_sy'],[0,1]).all() or any(
            name not in f for name in ('oracle_source','oracle_h','oracle_exposure','oracle_bridge')):
        raise PermissionError('Missing or malformed frozen oracle design')
    actual_sizes=assets.role_sizes(unit,a.a.ids,a.h.ids)
    for role,target,actual_size in zip(('a','h'),(a.a,a.h),actual_sizes,strict=True):
        sizes = f[role+'_sizes']
        expected_q = q5(target.ids,sizes) if unit.dataset=='mol' and unit.case=='H3' else np.arange(len(sizes))
        if (not np.array_equal(sizes,actual_size) or not np.issubdtype(sizes.dtype,np.integer)
                or not np.all(sizes>0) or not np.array_equal(f[role+'_q5'],expected_q)):
            raise PermissionError('Invalid size stratum or Q5 roster')
        node=read_arrays(node_file(folder,unit),['ids_'+role.upper(),'replay_'+role.upper()])
        if (not np.array_equal(node['ids_'+role.upper()],target.ids)
                or not np.isfinite(node['replay_'+role.upper()]).all()
                or np.max(np.abs(node['replay_'+role.upper()]-target.gine))>=1e-5):
            raise PermissionError('Invalid frozen node replay')


def blind_manifest(folder,plan,assets,*,verify=False):
    path = folder/'blind_manifest.json'
    if verify and not path.is_file():
        raise PermissionError('The complete S10a blind manifest is required')
    try:
        code = code_hashes(folder)
        log = folder/'unit_tests.log'
        test = load(log)
        if (load(folder/'configs/plan.json') != plan or not test['count']>0
                or test!=receipt(folder,test['count'],test['transcript'])
                or not test['transcript'].endswith(f'{test["count"]} passed\n')):
            raise PermissionError('Invalid test receipt or plan')
        roster = units(plan)
        paths = [log]+[p for u in roster for p in (*blind_files(folder,u),node_file(folder,u))]
        payload = dict(schema=1,code=code,upstream=assets.pins,files=hashes(folder,paths),
                       mol_raw_label_sha256=assets.label_digest,
                       diagnostic_only=True,units=[vars(u) for u in roster],independent_test=False)
        token=binding(path,payload,True) if verify else None
        for unit in roster:
            validate_unit(folder,unit,assets,plan)
        return token if verify else binding(path,payload,False)
    except (OSError,ValueError,KeyError,TypeError) as error:
        raise PermissionError(f'Invalid S10a blind seal: {error}') from error


def diagnostic_manifest(folder,plan,token,*,verify=False):
    paths = [eval_file(folder,u) for u in units(plan)]
    paths += [folder/p for p in ('REPORT.md','results_summary.json','results_aggregate.json')]
    return binding(folder/'diagnostic_manifest.json',
                   dict(schema=1,blind_sha256=token, files=hashes(folder,paths)),verify)
