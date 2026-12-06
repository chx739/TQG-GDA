"""Require the full blind matrix and all upstream pins before granting H access."""
import hashlib

import numpy as np

from s9_io import ROOT, check, encode, load, save, sha, units
from s9_predict import SHUFFLES,SINGLES
from s9_train import compact_path,model_path,raw_path


def blind_path(folder,unit):
    return folder/'results/blind'/f'{unit.name}.json'


def evaluated_path(folder,unit):
    return folder/'results/diagnostic'/f'{unit.name}.json'


def code_hashes(folder):
    paths=[folder/name for name in ('README.md','EXPERIMENT_DESIGN.md','configs/plan.json','run.sh','.gitignore')]
    paths.extend(p for group in ('scripts','tests') for p in (folder/group).glob('*.py'))
    return digests(folder,paths)


def test_receipt(folder,tests,transcript=None):
    return dict(status='passed',tests=tests,transcript=transcript or f'{tests} passed\n',
                code_sha256=hashlib.sha256(encode(code_hashes(folder))).hexdigest())


def digests(folder,paths):
    out={}
    for path in sorted(set(paths)):
        if path.is_symlink() or not path.is_file():
            raise PermissionError(f'Missing regular artifact {path}')
        out[path.relative_to(folder).as_posix()]=sha(path)
    return out


def _bind(path,payload,verify):
    if verify:
        if path.is_symlink() or not path.is_file() or path.read_bytes()!=encode(payload):
            raise PermissionError(f'Changed or incomplete {path.name}')
    else:
        save(path,payload)
    return sha(path)


def checked_prediction(record,anchor,pi,dataset):
    h,a=(np.asarray(record[k]) for k in ('score','reference_score'))
    if (h.shape!=anchor.h.ids.shape or a.shape!=anchor.a.ids.shape or
            not np.isfinite(h).all() or not np.isfinite(a).all() or record['reference_role']!='A'):
        raise PermissionError('Invalid blind prediction/reference shape or values')
    if dataset=='mol' and record['threshold']!=float(np.quantile(a,1-pi)):
        raise PermissionError('Equal-rate cut does not match the sealed A reference')
    for key in ('logit','natural'):
        v=record[key]
        if v is not None and (np.asarray(v).shape!=h.shape or not np.isfinite(v).all() or
                              key=='natural' and not set(v).issubset({0,1})):
            raise PermissionError(f'Invalid blind {key}')
    if 'secondary' in record:
        score=np.asarray(record['secondary'])
        if score.shape!=h.shape or not np.isfinite(score).all():
            raise PermissionError('Invalid adapted fusion tie-break score')


def checked_compact(path,ids,J):
    keys={'ids','sizes','context','k','j','supported','U_obs','M0','M1','zero'}
    with np.load(path,allow_pickle=False) as f:
        sizes=f['sizes']
        n=int(sizes.sum())
        if (set(f.files)!=keys or f['ids'].tolist()!=ids.tolist() or f['sizes'].shape!=ids.shape
                or not np.issubdtype(sizes.dtype,np.integer) or np.any(sizes<=0)
                or f['zero'].shape!=ids.shape or not np.isfinite(f['zero']).all()):
            raise PermissionError('Bad compact roster or unexpected tensor payload')
        for name in ('context','k','j','supported'):
            if f[name].shape!=(n,):
                raise PermissionError('Bad compact node index shape')
        support,j=f['supported'],f['j']
        if support.dtype!=bool or not np.issubdtype(j.dtype,np.integer) or np.any((j[support]<0)|(j[support]>=J)):
            raise PermissionError('Invalid compact observed support')
        for name in ('U_obs','M0','M1'):
            m=f[name]
            if (m.shape!=(n,J) or np.any(np.isnan(m)|np.isposinf(m))
                    or not np.isfinite(m[support,j[support]]).all()):
                raise PermissionError('Bad compressed potential shape or values')


def blind_seal(folder,plan,assets,*,verify=False):
    path=folder/'blind_manifest.json'
    if verify and not path.is_file():
        raise PermissionError('The complete S9 blind manifest is required')
    try:
        code=code_hashes(folder)
        log=folder/'unit_tests.log'
        test=load(log)
        if (load(folder/'configs/plan.json')!=plan or test['tests']<1
                or test!=test_receipt(folder,test['tests'],test['transcript'])
                or not test['transcript'].endswith(f'{test["tests"]} passed\n')):
            raise PermissionError('Plan or test receipt changed')
        paths=[log]
        roster=units(plan)
        raw={raw_path(folder,u.graph_key) for u in roster}
        paths.extend(raw | {p.with_suffix('.json') for p in raw})
        for unit in roster:
            paths.extend((blind_path(folder,unit),model_path(folder,unit.source_key,'source.json'),
                          model_path(folder,unit.source_key,'weights.pt'),
                          compact_path(folder,unit,'A'),compact_path(folder,unit,'H')))
        payload=dict(schema=1,code=code,upstream=assets.pins,files=digests(folder,paths),
                     mol_raw_label_sha256=assets.mol.raw_label_sha,
                     units=[vars(u) for u in roster],diagnostic_only=True)
        if verify:
            token=_bind(path,payload,True)
            for name,digest in assets.pins.items():
                check(ROOT/name,digest)
        checked=set()
        for u in roster:
            item=load(blind_path(folder,u))
            a=assets.anchor(u)
            s=load(model_path(folder,u.source_key,'source.json'))
            pi=s['pi_s']
            source_labels,_=assets.source_labels(u,a)
            if (item['unit']!=vars(u) or item['ids']!=a.h.ids.tolist() or item['target_ids']!=a.a.ids.tolist()
                    or (s['train'],s['cal'])!=(a.train,a.cal) or item['source_prior']!=pi
                    or pi!=float(source_labels.mean()) or not np.isfinite(s['beta']) or s['beta']<0
                    or item['beta']!=s['beta'] or item['proofs']['anchors']!=a.errors
                    or set(item['methods'])!=set(SINGLES) or set(item['shuffled'])!=set(SHUFFLES)):
                raise PermissionError('S9 bound roster, source identity, or method matrix changed')
            g=a.h
            for name,value in (('fixed_fusion',g.rank),('gine_raw',g.gine),('wl_raw',g.wl)):
                if not np.array_equal(item['methods'][name]['score'],value):
                    raise PermissionError('S9 frozen baseline differs')
            fixed=item['methods']['fixed_fusion']
            if not np.array_equal(fixed['logit'],g.fusion) or not np.array_equal(fixed['natural'],g.fixed_calls):
                raise PermissionError('S9 frozen fusion calibration or calls differ')
            for row in item['methods'].values():
                checked_prediction(row,a,pi,u.dataset)
            for draws in item['shuffled'].values():
                if len(draws)!=plan['controls']['eta_shuffles']:
                    raise PermissionError('Incomplete shuffle controls')
                for row in draws:
                    checked_prediction(row,a,pi,u.dataset)
            for role,ids in (('A',a.a.ids),('H',a.h.ids)):
                p=compact_path(folder,u,role)
                if p not in checked:
                    checked_compact(p,ids,len(s['vocabulary']['shells']))
                    checked.add(p)
        return token if verify else _bind(path,payload,False)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise PermissionError(f'Invalid S9 blind freeze: {exc}') from exc


def diagnostic_seal(folder,plan,token,*,verify=False):
    paths=[evaluated_path(folder,u) for u in units(plan)]
    paths.extend(folder/f for f in ('REPORT.md','results_summary.json','results_aggregate.json'))
    return _bind(folder/'diagnostic_manifest.json',dict(schema=1,blind_sha256=token,files=digests(folder,paths)),verify)
