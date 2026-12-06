"""One authenticated byte snapshot for each score grant and report verification."""
import hashlib
from io import BytesIO
import json

import numpy as np

from s10_seal import code_hashes, hashes, receipt

from s11_blind import make_blind
from s11_fit import choose
from s11_io import (PRIMARY,PROTOCOLS,blind_paths,encode,load,model_rows,publish,read_arrays,
                    score_paths,source_groups,source_path,units)
from s11_operators import size_folds


def bind(path,payload,verify):
    expected=encode(payload)
    if verify:
        if path.is_symlink() or not path.is_file():
            raise PermissionError(f'Invalid {path.name}')
        value=path.read_bytes()
        if value!=expected:
            raise PermissionError(f'Changed {path.name}')
    else:
        value=expected
        publish(path,value)
    return hashlib.sha256(value).hexdigest()


def secure_bytes(folder,path,digests):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digests[path.relative_to(folder).as_posix()]:
        raise PermissionError(f'Changed authenticated artifact {path}')
    return raw


def equal_arrays(a,b):
    return a.keys()==b.keys() and all(a[k].dtype==b[k].dtype and np.array_equal(a[k],b[k],equal_nan=True) for k in a)


def fit_receipt(model,key,source,plan):
    s,c=source.train,source.cal
    if (model['key']!=key or model['train_ids']!=s.ids.tolist() or model['cal_ids']!=c.ids.tolist()
            or model['source_prior']!=float(source.y.mean()) or model['rho'] not in plan['rho']):
        raise PermissionError('Changed shared source fit roster or configuration')
    folds=size_folds(s.ids,s.sizes,plan['cv']['train_fraction'])
    for name,f in folds.items():
        note=model['folds'][name]
        if note['train_ids']!=s.ids[f.train].tolist() or note['val_ids']!=s.ids[f.val].tolist():
            raise PermissionError('Source fit did not use the registered size partitions')
    models=model_rows(plan)
    grid={k:v for k,v in models.items() if v[0] in PRIMARY}
    if set(model['heads'])!=set(models) or set(model['selection'])!={f'{k}/{p}' for k in PRIMARY for p in PROTOCOLS}:
        raise PermissionError('Incomplete shared source head matrix')
    for name in PROTOCOLS:
        criteria=model['source_criteria'][name]
        if set(criteria)!=set(grid) or not np.isfinite(list(criteria.values())).all():
            raise PermissionError('Missing or nonfinite source selection criteria')
        for family in PRIMARY:
            selected=choose(grid,{k:v for k,v in criteria.items() if grid[k][0]==family})
            row=model['selection'][family+'/'+name]
            if (row['model']!=selected or (row['lam'],row['gamma'])!=grid[selected][1:]
                    or row['score']!=criteria[selected] or row['effective_lambda'] not in (0.,row['lam'])):
                raise PermissionError('Shared head selection differs from its source validation criteria')
    gate=model['gate']
    opt=plan['gate_exposure']
    expected=(gate['auc_gain'] is not None and gate['auc_gain']>=opt['min_auc_gain'] and gate['nll_change']<=0.)
    gate_model=f'contrastive_wl_debias/{opt["lambda"]:g}/gamma={opt["gamma"]:g}'
    if (gate['on']!=expected or expected!=(gate['reference'] is not None) or gate['contrastive']!=gate_model):
        raise PermissionError('Source exposure gate differs from the registered thresholds')
    if gate['reason']=='thresholds':
        a,b=set(gate['template_train_ids']),set(gate['template_cal_ids'])
        if (a&b or a|b!=set(s.ids[folds['up'].train])
                or gate['validation_ids']!=s.ids[folds['up'].val].tolist()):
            raise PermissionError('Exposure gate template fit accessed the outer size validation fold')


def blind_seal(folder,plan,assets,*,verify=False,snapshot=False):
    path=folder/'blind_manifest.json'
    if verify and not path.is_file():
        raise PermissionError('The complete S11A blind freeze is required')
    if snapshot and not verify:
        raise PermissionError('A label snapshot requires a sealed manifest')
    try:
        regs=source_groups(plan)
        log=folder/'unit_tests.log'
        tests=load(log)
        if (load(folder/'configs/plan.json')!=plan or tests['count']<1 or
                tests!=receipt(folder,tests['count'],tests['transcript']) or
                not tests['transcript'].endswith(f'{tests["count"]} passed\n')):
            raise PermissionError('S11A test or code binding differs')
        files=[log,*[source_path(folder,k) for k in regs]]
        files.extend(p for u in units(plan) for p in blind_paths(folder,u))
        digests=hashes(folder,files)
        payload=dict(schema=1,independent_test=False,diagnostic_only=True,code=code_hashes(folder),
                     files=digests,upstream=assets.pins,mol_raw_label_sha256=assets.label_digest,
                     units=[vars(u) for u in units(plan)])
        token=bind(path,payload,True) if verify else None
        captures={}
        for key,roster in regs.items():
            model=json.loads(secure_bytes(folder,source_path(folder,key),digests))
            fit_receipt(model,key,assets.source(roster[0]),plan)
            for u in roster:
                j,n=blind_paths(folder,u)
                meta,arr=make_blind(u,model,assets.target(u),assets.baseline(u),plan)
                if secure_bytes(folder,j,digests)!=encode(meta):
                    raise PermissionError('Authenticated blind metadata differs from frozen predictions')
                actual=read_arrays(BytesIO(secure_bytes(folder,n,digests)))
                if not equal_arrays(arr,actual):
                    raise PermissionError('Authenticated blind arrays differ from frozen predictions')
                if snapshot:
                    captures[u.name]=(meta,actual)
        if snapshot:
            return token,captures
        return token if verify else bind(path,payload,False)
    except (OSError,ValueError,KeyError,TypeError) as error:
        raise PermissionError(f'Invalid S11A blind seal: {error}') from error


def diagnostic_seal(folder,plan,token,*,verify=False):
    expected=[folder/f for f in ('results_summary.json','results_aggregate.json','REPORT.md')]
    expected.extend(p for u in units(plan) for p in score_paths(folder,u))
    digests=hashes(folder,expected)
    checksum=bind(folder/'diagnostic_manifest.json',dict(schema=1,blind_sha256=token,files=digests),verify)
    return checksum,digests
