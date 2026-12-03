"""Authenticated graph rosters and purpose-limited byte reads from the TU label archive."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
S2 = ROOT / 'experiments/s2_Mutagenicity单源P1与强基线_20261128/results/p1-001'
S3 = ROOT / 'experiments/s3_共享结构偏移与源损失诊断_20261129/results/dev-001/oracle'
S2_SHA = '6d32b7491141c2ca6d993da0f650a22bdcd00a5694076ac4e63d7edb40705352'
S3_ROSTER_SHA = 'd453cb607ec708750f206f33198f6483adec7b815e1d68ee3a20bb0b25a84a04'

def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda: f.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()

def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Archive digest changed: {path}')
    return json.loads(path.read_text())

@lru_cache(None)
def archive():
    freeze = checked(S2/'FROZEN.json', S2_SHA)
    roster = checked(S3/'roster.json', S3_ROSTER_SHA)
    input_receipt = checked(S2/'inputs/inputs.json', freeze['inputs_sha256'])
    sources = {}
    for split in ('node','edge'):
        key = f'mutagenicity_{split}/domains.json'
        sources[split] = set(checked(S2/'inputs'/key, input_receipt['files'][key])['1'])
    held = set(roster['roles']['eval']).union(*freeze['H'].values())
    if held & set(roster['roles']['fit']):
        raise ValueError('Development fit roster overlaps global evaluation')
    return freeze, roster, sources, held

def permitted_oracle_ids(split, case, ids):
    frozen, roster, sources, held = archive()
    A = roster['roles']['fit'] if case.startswith('S3') else frozen['A'][f'mutagenicity_{split}/t{int(case[1:])}']
    if not set(ids).issubset(A):
        raise ValueError('Not an adaptation fold')
    return [i for i in ids if i not in held and all(i not in p for p in sources.values())]

def _records(ids, allowed):
    ids = list(ids)
    if len(set(ids)) != len(ids) or any(type(i) is not int or i not in allowed for i in ids):
        raise PermissionError('Attempt to decode out-of-role labels')
    meta = archive()[1]['raw_label_archive']
    if meta['graph_count'] != 4337 or meta['record_bytes'] != 2 or meta['identity'][2] != 8674:
        raise ValueError('TU record layout changed')
    def identity(st):
        return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    fd = os.open(meta['path'], os.O_RDONLY | os.O_NOFOLLOW)
    try:
        def check_identity():
            if identity(os.fstat(fd)) != meta['identity'] or identity(os.stat(meta['path'])) != meta['identity']:
                raise ValueError('TU label archive identity changed')
        check_identity()
        result = {}
        for i in ids:
            record = os.pread(fd,2,2*i)
            if record not in (b'0\n',b'1\n'):
                raise ValueError('Unexpected raw TU class')
            result[i] = record[0]-48
        check_identity()
        return result
    finally:
        os.close(fd)

def read_source(split, ids):
    _, _, sources, held = archive()
    return _records(ids, sources[split]-held)

def read_oracle(split, case, ids):
    from folds import reference_fold
    if case not in ('P0','P2','P3','S3','S3_alt') or (case.startswith('S3') and split!='node'):
        raise PermissionError('Unknown diagnostic oracle')
    frozen,roster,_,_=archive()
    a=roster['roles']['fit'] if case.startswith('S3') else frozen['A'][f'mutagenicity_{split}/t{case[1:]}']
    plan=json.loads((EXP/'configs/plan.json').read_text())
    salt=plan['reference']['sensitivity' if case=='S3_alt' else 'primary']
    _,judgment=reference_fold(a,salt)
    eligible=permitted_oracle_ids(split,case,judgment)
    if list(ids)!=eligible: raise PermissionError('Oracle reads only its registered safe judgment IDs')
    return _records(ids,set(eligible))

@lru_cache(maxsize=1)
def _open_verified_seal(token):
    from seal import verify_seal
    if not isinstance(token,str) or len(token)!=64:
        raise PermissionError('Explicit verified global freeze digest is required')
    verify_seal(token,full=True)

def read_evaluation(split, case, ids, verified_manifest):
    from seal import verify_seal
    _open_verified_seal(verified_manifest)
    verify_seal(verified_manifest,full=False)
    frozen, roster, _, _ = archive()
    expected = roster['roles']['eval'] if case.startswith('S3') else frozen['H'][f'mutagenicity_{split}/t{int(case[1:])}']
    if list(ids) != list(expected):
        raise PermissionError('Evaluation roster/order differs from trusted archive')
    return _records(ids, set(expected))

