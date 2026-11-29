"""Prepare only authenticated S2 roles and source labels. Open H labels after freeze."""
import hashlib
import io
import json
from pathlib import Path

import torch

from cela.artifacts import digest, read_json, write_json
from cela.data import build_tu_index


def seal(root, stage, expected):
    record = read_json(root / 'seals' / f'{stage}.json')
    signature = {k: v for k, v in record.items() if k != 'digest'}
    actual = hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (record['stage'], record['digest'], actual) != (stage, expected, expected):
        raise PermissionError(f'unexpected historical seal: {root}/{stage}')
    return record['files']


def member(root, files, name):
    blob = (root/name).read_bytes()
    if hashlib.sha256(blob).hexdigest() != files[name]:
        raise PermissionError(f'historical member changed: {root}/{name}')
    return blob


def input_digest(entry):
    return entry['sha256'] if isinstance(entry, dict) else entry


def prepare(root, plan):
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    history = Path(plan['tsba'])/plan['historical']
    r7 = seal(history, 'R7_INPUT', plan['r7_input'])
    receipt = {}
    for setting, spec in plan['datasets'].items():
        local = root/setting
        local.mkdir()
        name, seed = spec['dataset'], plan['seed']
        archive = Path(plan['tsba'])/'r5'/setting/'attempt-001'
        r5 = seal(archive, 'R5_INPUT', spec['r5_input'])
        in_plan = json.loads(member(archive, r5, 'protocol/plan.json'))['input']
        raw = Path(in_plan['raw_directory'])
        label_meta_name = 'inputs/label_records.json'
        meta = json.loads(member(archive, r5, label_meta_name))
        class_values = {idx: int(label) for label, idx in meta['mapping'].items()}
        if sorted(class_values) != [0, 1]:
            raise ValueError('expected R5 binary class mapping')
        r5_role_name = f'roles/M0/seed{seed}.json'
        source = json.loads(member(archive, r5, r5_role_name))
        source_ids = dict(train=source['fit'], val=source['validation'])
        if [len(source_ids[r]) for r in ('train','val')] != spec['counts'][0]:
            raise PermissionError('source split count differs')
        source_files, source_hashes = {}, {}
        for role, old_role in (('train','fit'), ('val','validation')):
            origin = f'source_labels/M0/seed{seed}_{old_role}.pt'
            y = torch.load(io.BytesIO(member(archive, r5, origin)), weights_only=True, map_location='cpu')
            ids = source_ids[role]
            if y.dtype != torch.long or y.shape != (len(ids),) or y.bincount(minlength=2).tolist() != source['class_counts'][old_role]:
                raise PermissionError('source label sidecar malformed')
            source_files[role] = f'{role}-labels.json'
            write_json(local/source_files[role], {str(i):class_values[v] for i,v in zip(ids,y.tolist(),strict=True)})
            source_hashes[origin] = r5[origin]
        fields = ['A','graph_indicator','node_labels']
        if spec['typed']:
            fields.append('edge_labels')
        raw_hashes = {}
        for f in fields:
            key = f'{name}_{f}.txt'
            raw_hashes[key] = digest(raw/key)
            if raw_hashes[key] != input_digest(in_plan['files'][key]):
                raise PermissionError(f'input topology or exogenous attributes changed: {key}')
        seen = set(source_ids['train']) | set(source_ids['val'])
        directions = {}
        for target,count in zip(plan['targets'],spec['counts'][1:],strict=True):
            p = f'blocks/{setting}-M0_to_M{target}-seed-{seed}/manifest.json'
            m = json.loads(member(history,r7,p))
            if (m['setting'],m['seed'],m['source'],m['target']) != (setting,seed,0,target):
                raise PermissionError('historical task identity differs')
            ids = m['ids']
            aa, hh = ids['adapt'], ids['holdout']
            if (ids['source'] != source_ids['train'] or ids['validation'] != source_ids['val']
                    or [len(aa),len(hh)] != count or len(aa)+len(hh) != len(set(aa+hh))
                    or set(aa+hh) & seen or m['label_records'] != dict(relative_path=label_meta_name,sha256=r5[label_meta_name])):
                raise PermissionError(f'approved split differs: {setting}/M{target}')
            seen.update(aa+hh)
            path = local/f'M{target}.json'
            write_json(path,dict(dataset=name,roles=source_ids|dict(A=aa,H=hh),source_labels=source_files,
                typed_edges=spec['typed'],node_type_provenance='TU discrete atom type' if spec['typed'] else 'TU discrete node type',
                tu_index=f'M{target}-index.json'))
            build_tu_index(dict(dataset=name,manifest=path,raw_dir=raw),local/f'M{target}-index.json')
            directions[str(target)] = dict(historical_path=p,historical_sha256=r7[p],manifest_sha256=digest(path),
                                           index_sha256=digest(local/f'M{target}-index.json'))
        receipt[setting] = dict(archive=str(archive),raw_dir=str(raw),raw_sha256=raw_hashes,
            r5_role_sha256=r5[r5_role_name],historical_source_labels=source_hashes,
            labels_sha256={v:digest(local/v) for v in source_files.values()}, label_meta_sha256=r5[label_meta_name],
            directions=directions)
        print(f'INPUT {setting} source={spec["counts"][0]} targets={spec["counts"][1:]}',flush=True)
    write_json(root/'inputs.json',receipt)


def task_config(root, plan, setting, target, receipt):
    local = root/setting
    info = receipt[setting]
    d = info['directions'][str(target)]
    files = {f'M{target}.json':d['manifest_sha256'], f'M{target}-index.json':d['index_sha256'], **info['labels_sha256']}
    for name,sha in files.items():
        if digest(local/name)!=sha:
            raise PermissionError(f'prepared input changed: {setting}/{name}')
    return dict(data=dict(dataset=plan['datasets'][setting]['dataset'],manifest=str(local/f'M{target}.json'),
                          raw_dir=info['raw_dir']),settings=plan['cela'])


def score_labels(receipt, ids):
    path = Path(receipt['archive'])/'inputs/label_records.json'
    if digest(path) != receipt['label_meta_sha256']:
        raise PermissionError('historical scoring offset table changed')
    meta = read_json(path)
    result = []
    label_bytes = Path(meta['path']).read_bytes()
    if hashlib.sha256(label_bytes).hexdigest() != meta['sha256']:
        raise PermissionError('historical scoring label bytes changed')
    for gid in ids:
        off,n = meta['offsets'][gid]
        label = str(int(label_bytes[off:off+n]))
        result.append(meta['mapping'][label])
    return result
