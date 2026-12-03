"""Single global freeze for both tracks, both datasets splits and both S3 partitions."""
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
import numpy as np
from access import EXP, S2_SHA, S3_ROSTER_SHA, archive, sha

RUN = EXP/'results'/'run-001'
MANIFEST = EXP/'manifest_frozen.json'
def load(p):
    return json.loads(Path(p).read_text())

def convert(obj):
    if isinstance(obj,np.ndarray): return obj.tolist()
    if isinstance(obj,np.generic): return obj.item()
    raise TypeError(type(obj).__name__)

def save(path,value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    data = (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False,default=convert)+'\n').encode()
    if path.exists():
        if path.read_bytes()!=data:
            raise FileExistsError(f'Refusing to change published file {path}')
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink()

def model_path(split,seed,track):
    return RUN/'models'/split/str(seed)/f'{track}.json'

def unit_paths():
    for split in ('node','edge'):
        for seed in range(3405,3410):
            for track in ('A','B'):
                for case in (('P0','P2','P3','S3','S3_alt') if split=='node' else ('P0','P2','P3')):
                    yield split,seed,track,case,RUN/'decisions'/f'{split}-{seed}-{track}-{case}.json'

def registered_code():
    return sorted([EXP/'run.sh',EXP/'README.md',EXP/'configs/plan.json',*EXP.glob('scripts/*.py'),*EXP.glob('tests/*.py')])

def code_hashes():
    return {str(p.relative_to(EXP)):sha(p) for p in registered_code()}

def register():
    path=RUN/'registration.json'
    if not path.exists():
        save(path,dict(start_unix=time.time(),code=code_hashes(),s2=S2_SHA,s3=S3_ROSTER_SHA))
    if load(path)['code'] != code_hashes():
        raise ValueError('Implementation or configuration differs from start')
    archive()

def build():
    if not (RUN/'registration.json').is_file() or load(RUN/'registration.json')['code']!=code_hashes():
        raise PermissionError('An authenticated preregistration is required')
    from decisions import FIXED,LAM
    from deploy import deployed
    expected_predictions=set()
    members = [EXP/'unit_tests.log',RUN/'registration.json']
    members.extend(registered_code())
    for split,seed,track,case,path in unit_paths():
        model = model_path(split,seed,track)
        members.extend([model,path,path.with_suffix('.oracle.json')])
        decision = load(path)
        supervised = load(path.with_suffix('.oracle.json'))
        if (decision['split'],decision['seed'],decision['track'],decision['case'])!=(split,seed,track,case):
            raise ValueError('Unit identity mismatch')
        if set(decision['judge_ids'])&set(decision['reference_ids']) or set(decision['H']) & (set(decision['reference_ids'])|set(decision['judge_ids'])):
            raise ValueError('Role overlap')
        if not set(supervised['ids']).issubset(decision['judge_ids']) or set(supervised['ids'])&archive()[3]:
            raise ValueError('Oracle label grant overlap')
        pred_path=RUN/'predictions'/path.name
        if load(pred_path)!=deployed(decision,supervised):
            raise ValueError('Deployed prediction disagrees with the selected rule')
        expected_predictions.add(pred_path)
        index=FIXED[LAM.index(supervised['selected_lambda'])]
        for typ,field in [('score','scores'),('action','actions')]:
            if supervised[f'frozen_holdout_{typ}'] != decision[field][index]:
                raise ValueError('Supervised selection does not match frozen prediction')
        if set(decision['structure']['by_scale']) != {'0','0.5','1','2'}:
            raise ValueError('Missing drift sensitivity')
        for field in ('scores','actions'):
            if set(decision[field])!={'ce','gine','mid','wl'} or any(len(v)!=len(decision['H']) for v in decision[field].values()):
                raise ValueError('Prediction shape or coverage error')
    members += [p for p in (RUN/'models').rglob('*') if p.is_file() and p.suffix in ('.pt','.json','.npz')]
    members += list((RUN/'predictions').glob('*.json'))
    if set((RUN/'predictions').glob('*.json')) != expected_predictions or len(expected_predictions)!=80:
        raise ValueError('Missing deployed prediction files')
    return dict(schema=1,units=80,primary_units=70,sensitivity_units=10,methods=7,
                files={str(p.relative_to(EXP)):sha(p) for p in sorted(set(members))})

def freeze():
    save(MANIFEST,build())
    print('GLOBAL FREEZE',sha(MANIFEST),flush=True)

def verify_seal(expected=None,full=True):
    if not MANIFEST.is_file() or (expected and sha(MANIFEST)!=expected):
        raise PermissionError('No matching S7 global freeze')
    if full and build()!=load(MANIFEST):
        raise PermissionError('Global S7 freeze no longer matches members')
    return sha(MANIFEST)

