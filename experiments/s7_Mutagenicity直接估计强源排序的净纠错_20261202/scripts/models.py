"""Prepare frozen GINE/WL scores and source-only calibration data for one S7 unit.

Run with the registered S2 torch interpreter. The companion access module grants
source label IDs after excluding every S2 H and S3 evaluation graph. All target
feature loads use the label-free target API, including both S3 development folds.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(EXPERIMENT / 'scripts'))
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np
import torch
from cela import data, pipeline
from cela.artifacts import digest, read_json, write_json
from experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts import inputs, neural, units, wl

S2 = REPO / 'experiments/s2_Mutagenicity单源P1与强基线_20261128/results/p1-001'
S3 = REPO / 'experiments/s3_共享结构偏移与源损失诊断_20261129/results/dev-001/oracle'
S2_SHA = '6d32b7491141c2ca6d993da0f650a22bdcd00a5694076ac4e63d7edb40705352'
S3_SHA = '39dacdf0b61c9f2d4478e41c755b7ac4f148802d3ad3b590f415ed3e93973ba0'
ROLE_SALT = 's7-source-B-20261202'
METHOD = 'gine_meanmax'


def require(truth, message):
    if not truth:
        raise ValueError(message)


def publish(path, obj):
    if path.exists():
        require(read_json(path) == obj, f'Existing run has changed at {path}')
    else:
        write_json(path, obj)


@contextmanager
def unit_lock(out):
    with (out / 'models.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


class Provenance:
    def __init__(self):
        self.paths = {}

    def record(self, path, expected=None):
        value = digest(path)
        if expected is not None:
            require(value == expected, f'Input digest mismatch at {path}')
        key = str(path.resolve().relative_to(REPO))
        self.paths[key] = value
        return value

    def read(self, path, expected=None):
        self.record(path, expected)
        return read_json(path)


def inventory(split, seed, files):
    setting = f'mutagenicity_{split}'
    frozen = files.read(S2 / 'FROZEN.json', S2_SHA)
    plan = files.read(S2 / 'config.json', frozen['config_sha256'])
    proto = files.read(S2 / 'protocol.json', frozen['protocol_sha256'])
    files.record(S2 / 'inputs/inputs.json', frozen['inputs_sha256'])
    s3_frozen = files.read(S3 / 'FROZEN.json', S3_SHA)
    s3 = files.read(S3 / 'roster.json', s3_frozen['roster_sha256'])
    require(s3['formal_freeze_sha256'] == S2_SHA and frozen['class_values'][setting] == [0, 1]
            and seed in s3_frozen['seeds'] and seed in plan['seeds'], 'Incorrect formal source or seed')
    for path in (Path(neural.__file__), Path(wl.__file__), Path(wl.__file__).with_name('wl_worker.py'),
                 Path(data.__file__), Path(inputs.__file__), Path(units.__file__)):
        files.record(path, proto['code'][str(path.relative_to(REPO))])
    files.record(Path(__file__))
    for name in ('warmup.py', 'model.py', 'pipeline.py', 'artifacts.py'):
        files.record(REPO / 'cela' / name)
    files.record(REPO / 'legacy/s2_20261126/scripts/source.py')
    # source_config(labels=False) verifies memberships and the feature index without touching labels.
    cfg = inputs.source(S2, plan, setting, seed, labels=False)
    manifest_path = Path(cfg['data']['manifest'])
    manifest = files.read(manifest_path)
    files.record((manifest_path.parent / manifest['tu_index']).resolve(), s3['feature_index_sha256'])
    registration = units.source_identity(S2, cfg, setting, seed)
    source_home = units.source_dir(S2, setting, seed)
    source = files.read(source_home / 'SOURCE.json', frozen['sources'][f'{setting}/P1-seed{seed}'])
    require(registration == source['identity'], 'S2 source registration mismatch')
    all_held = set(s3['roles']['eval']).union(*frozen['H'].values())
    require(len(all_held) == 1932, 'Joint evaluation ID roster changed')
    original = set(manifest['roles']['train'] + manifest['roles']['val'])
    require(len(original) == 1084 and len(original & all_held) == {'node':45, 'edge':46}[split],
            'Unexpected cross-setting P1/H graph overlaps')
    targets, configs = {}, {}
    for domain in (0, 2, 3):
        key = f'P{domain}'
        name = f'{setting}/t{domain}'
        target_cfg = inputs.target(S2, plan, setting, domain)
        tm = files.read(Path(target_cfg['data']['manifest']))
        targets[key] = {r:frozen[r][name] for r in ('A', 'H')}
        require(tm['roles'] == targets[key] and not original.intersection(tm['roles']['A'] + tm['roles']['H']),
                'Source and target roles differ from their frozen split')
        configs[key] = target_cfg
    if split == 'node':
        roles_s3 = s3['roles']
        require(len(roles_s3['fit']) == len(roles_s3['eval']) == 249
                and len(set(roles_s3['fit'] + roles_s3['eval'])) == 498
                and set(roles_s3['fit'] + roles_s3['eval']) <= set(targets['P0']['A']),
                'S3 roles differ from S2 P0-A')
        targets['S3'] = dict(A=roles_s3['fit'], H=roles_s3['eval'])
    return dict(setting=setting, plan=plan, source_home=source_home, registration=registration,
                frozen=frozen, s3_frozen=s3_frozen, source=source, cfg=cfg, manifest=manifest,
                all_held=all_held, original=original, targets=targets, configs=configs)


def roles_for(track, split, inv):
    original = inv['manifest']['roles']
    allowed = inv['original'] - inv['all_held']
    if track == 'A':
        return dict(train=original['train'], val=original['val'],
                    cal=[gid for gid in original['val'] if gid in allowed], targets=inv['targets'])
    ordered = sorted(allowed, key=lambda gid: (sha256(f'{ROLE_SALT}/{split}/{gid}'.encode()).digest(), gid))
    ntrain, ntrain_val = 60 * len(ordered) // 100, 75 * len(ordered) // 100
    roles = dict(train=sorted(ordered[:ntrain]), val=sorted(ordered[ntrain:ntrain_val]),
                 cal=sorted(ordered[ntrain_val:]), targets=inv['targets'])
    require(len(set(roles['train']+roles['val']+roles['cal'])) ==
            len(roles['train']) + len(roles['val']) + len(roles['cal']) == len(allowed),
            'Non-disjoint B partition')
    return roles


def _source_labels(split, ids, inv):
    # Keep the H veto at the model-data boundary as well as inside the independent label gateway.
    import access
    require(len(ids) == len(set(ids)) and set(ids) <= inv['original'] - inv['all_held'],
            'Attempt to read a forbidden or duplicate source graph')
    labels = access.read_source(split, ids)
    require(set(labels) == set(ids) and all(v in (0, 1) for v in labels.values()),
            'Source grant returned different graph IDs or class values')
    return {str(i):int(labels[i]) for i in ids}


def _train_wl(task, cfg, path, seed):
    """Call the historical 5-fold/24-candidate worker with isolated, bytecode-disabled Python."""
    require(set(task.graphs) == set(task.labels) == {'train', 'val'}, 'WL fit received an extra role')
    expected = [str(i) for i in task.preprocessing['fit_ids']]
    require(expected == [g.id for g in task.graphs['train']], 'WL uses different fitting IDs')
    with TemporaryDirectory(dir=path.parent, prefix='.s7-wl-') as tmp:
        tmp = Path(tmp)
        roles = {role:dict(graphs=[wl._raw_graph(g, task.preprocessing['edge_values']) for g in graphs],
                           labels=task.labels[role].tolist()) for role, graphs in task.graphs.items()}
        request = tmp / 'request.json'
        request.write_text(json.dumps(dict(config=cfg, seed=seed, preprocessing=task.preprocessing, roles=roles)))
        result = tmp / 'result'
        result.mkdir()
        subprocess.run([wl.WL_PYTHON, '-I', '-B', str(Path(wl.__file__).with_name('wl_worker.py')),
                        str(request), str(result)], check=True)
        result.rename(path)


def train_b(inv, roles, split, seed, out, files):
    home = out / 'B-models'
    home.mkdir(exist_ok=True)
    cfg, hist = inv['cfg'], inv['manifest']
    index_path = (Path(cfg['data']['manifest']).parent / hist['tu_index']).resolve()
    base = {k:hist[k] for k in ('class_values', 'dataset', 'node_type_provenance', 'typed_edges')}
    manifest = dict(base, roles={r:roles[r] for r in ('train', 'val')}, tu_index=str(index_path),
                    source_labels={r:f'{r}-labels.json' for r in ('train', 'val')})
    for r in ('train', 'val'):
        path = home / manifest['source_labels'][r]
        publish(path, _source_labels(split, roles[r], inv))
        files.record(path)
    path = home / 'manifest.json'
    publish(path, manifest)
    manifest_sha = files.record(path)
    data_cfg = dict(cfg['data'], manifest=str(path))
    task = data.load_task(data_cfg, roles=('train','val'))
    require(task.preprocessing['fit_ids'] == roles['train'] and task.preprocessing['class_values'] == [0, 1],
            'B source train preprocessing mismatch')
    opts = pipeline.Settings(**cfg['settings'])
    epochs = cfg['gin_ce_epochs']
    require(epochs == 100 and opts.batch_size == 16 and opts.hidden == 64, 'Unexpected S2 model budget')
    identity = dict(kind='S7-Track-B', setting=inv['setting'], seed=seed,
                    source_manifest_sha256=manifest_sha, fixed_split_salt=ROLE_SALT,
                    source_label_sha256={r:digest(home / f'{r}-labels.json') for r in ('train', 'val')})
    lineage = dict(source_identity=identity, method=METHOD, readout=neural.READOUTS[METHOD],
                   source_manifest_sha256=manifest_sha, source_training_settings=asdict(opts), gin_ce_epochs=epochs)
    ids = [str(i) for role in ('train', 'val') for i in roles[role]]
    if not (home / METHOD / 'source.pt').exists():
        neural._train_gine(home / METHOD, opts, epochs, task, METHOD, lineage)
    cp = neural._verified(home / METHOD, opts, epochs, 'Mutagenicity', ids, lineage, recover=True)
    if not (home / 'wl').exists():
        _train_wl(task, inv['plan']['wl_svm'], home / 'wl', seed)
    for filename in (f'{METHOD}/source.pt', f'{METHOD}/history.json', f'{METHOD}/latest.pt',
                     'wl/wl_model.json', 'wl/wl_audit.json'):
        files.record(home / filename)
    audit = read_json(home / 'wl/wl_audit.json')
    require(audit['checkpoint_sha256'] == digest(home / 'wl/wl_model.json') and audit['seed'] == seed
            and audit['train_ids'] == list(map(str, roles['train']))
            and audit['validation_ids'] == list(map(str, roles['val'])) and len(audit['candidates']) == 24
            and all(set(f['heldout_ids']).isdisjoint(f['train_ids'])
                    and set(f['heldout_ids'] + f['train_ids']) == set(audit['train_ids']) for f in audit['folds']),
            'B WL training provenance mismatch')
    return cp, wl.load_wl(home / 'wl'), dict(wl_selection=audit['selected'], wl_oof_folds=len(audit['folds']),
                                             gine_best_epoch=cp['best_epoch'], gine_epochs=epochs)


def load_a(inv, roles, seed, files):
    home = inv['source_home']
    for filename in (f'{METHOD}/source.pt', 'wl/wl_model.json', 'wl/wl_audit.json'):
        files.record(home / filename, inv['source']['files'][filename])
    cp = torch.load(home / METHOD / 'source.pt', map_location='cpu', weights_only=True)
    audit = read_json(home / 'wl/wl_audit.json')
    reg = inv['registration']
    require(cp['method'] == METHOD and cp['source_identity'] == reg and cp['settings']['seed'] == seed
            and cp['source_ids'] == reg['train_ids'] + reg['val_ids'] and cp['preprocessing']['fit_ids'] == roles['train']
            and audit['seed'] == seed and audit['train_ids'] == reg['train_ids']
            and audit['validation_ids'] == reg['val_ids']
            and audit['checkpoint_sha256'] == inv['source']['files']['wl/wl_model.json'],
            'Incorrect S2 model identity')
    return cp, wl.load_wl(home / 'wl'), dict(wl_selection=audit['selected'], wl_oof_folds=len(audit['folds']),
                                             gine_best_epoch=cp['best_epoch'], gine_epochs=len(cp['validation_ce']))


def source_cal_graphs(inv, ids, pre):
    # Some historical validation IDs belong to the other setting's H. Request exactly
    # the retained graph features, with independent label access through _source_labels.
    manifest = inv['manifest']
    raw = Path(inv['cfg']['data']['raw_dir'])
    dataset = manifest['dataset']
    schema = data._schema(manifest, raw, dataset)
    require(all(pre[k] == v for k,v in schema.items()), 'Calibration graph schema mismatch')
    index = read_json(Path(inv['cfg']['data']['manifest']).parent / manifest['tu_index'])
    records = data._raw_graphs(raw, dataset, schema, ids, index)
    return [data._encode(i, records[i], pre) for i in ids]


def score_rows(cp, svm, split, graphs):
    from ranking import structural_w
    common = {value:j for j,value in enumerate(cp['preprocessing']['common_types'])}
    log_s = neural.predict_gine(cp, graphs).numpy()
    log_t = wl.predict_wl(svm, graphs)
    require(log_s.shape == log_t.shape == (len(graphs), 2) and np.isfinite(log_s).all()
            and np.isfinite(log_t).all(), 'Invalid prediction')
    result = {}
    for graph, s, t in zip(graphs, log_s, log_t, strict=True):
        types = [common.get(node, len(common)) for node in graph.node_type.tolist()]
        result[graph.id] = dict(s=float(s[1]-s[0]), t=float(t[1]-t[0]),
                                w=float(structural_w(types, graph.edges.tolist())),
                                size=len(graph.x) if split == 'node' else len(graph.edges))
    return result


def replay_h(inv, seed, domain, rows, files):
    setting = inv['setting']
    home = units.direction_dir(S2, setting, seed, domain)
    identity = f'{setting}/P1-P{domain}/seed{seed}'
    seal = files.read(home / 'DIRECTION.json', inv['frozen']['directions'][identity])
    blind = files.read(home / 'predictions.json', seal['files']['predictions.json'])
    ids = list(map(str, inv['targets'][f'P{domain}']['H']))
    require(blind['fit_id'] == identity and [r['id'] for r in blind['records']] == ids and
            blind['source_sha256'] == inv['frozen']['sources'][f'{setting}/P1-seed{seed}'],
            'Archived blind H prediction identity mismatch')
    gaps = dict(s=0., t=0.)
    for row in blind['records']:
        require('y' not in row and 'label' not in row, 'Labels outside the blind prediction schema')
        for key, name in (('s',METHOD), ('t','wl_svm')):
            z = row['log_probability'][name]
            canonical = z[1] - z[0]
            value = rows[row['id']][key]
            gaps[key] = max(gaps[key], abs(value - canonical))
            require(np.isfinite(canonical) and abs(value - canonical) < 5e-5
                    and (value > 0) == (canonical > 0), 'Historical prediction replay differs')
            rows[row['id']][key] = canonical
    return gaps


def replay_s3(inv, seed, rows, files):
    entry = inv['s3_frozen']['files'][str(seed)]
    cache = files.read(S3 / 'cache' / f'seed{seed}.json', entry['cache_receipt_sha256'])
    require(cache['source']['gine_meanmax_sha256'] == inv['source']['files'][f'{METHOD}/source.pt'],
            'S3 GINE and S2 model differ')
    delta = {}
    for name, role in (('fit','A'), ('eval','H')):
        ids = inv['targets']['S3'][role]
        path = S3 / 'cache' / f'seed{seed}-{name}.npz'
        files.record(path, cache['roles'][name]['file_sha256'])
        with np.load(path, allow_pickle=False) as archive:
            require(archive['ids'].tolist() == ids, 'Wrong S3 cache ID order')
            z = archive[METHOD]
        require(z.shape == (249,2) and np.isfinite(z).all(), 'Malformed S3 GINE array')
        reference = z[:,1] - z[:,0]
        new = np.asarray([rows[str(i)]['s'] for i in ids])
        delta[name] = float(np.max(np.abs(reference - new)))
        require(delta[name] < 5e-5 and np.array_equal(reference > 0, new > 0), 'S3 GINE replay differs')
        for i, value in zip(ids, reference, strict=True):
            rows[str(i)]['s'] = float(value)
    return delta


def build(split, seed, track, out):
    files = Provenance()
    inv = inventory(split, seed, files)
    roles = roles_for(track, split, inv)
    if track == 'A':
        cp, svm, receipt = load_a(inv, roles, seed, files)
    else:
        cp, svm, receipt = train_b(inv, roles, split, seed, out, files)
    pre = cp['preprocessing']
    require(pre == svm.preprocessing and pre['class_values'] == [0,1], 'Base model inputs or labels differ')
    rows = score_rows(cp, svm, split, source_cal_graphs(inv, roles['cal'], pre))
    cal_labels = _source_labels(split, roles['cal'], inv)
    receipt.update(common_types=pre['common_types'], source_role_salt=ROLE_SALT if track == 'B' else None,
                   source_reference='independent' if track == 'B' else '源选模折非独立参考',
                   excluded_global_heldout_ids=sorted(inv['original'] & inv['all_held']),
                   h_replay_max_abs_log_odds={}, s3_replay_max_abs_log_odds={})
    for key,cfg in inv['configs'].items():
        task = data.load_task(cfg['data'], roles=('A','H'), preprocessing=pre, checkpoint_source_ids=cp['source_ids'])
        require(not task.labels, 'Target feature loader yielded labels')
        for role in ('A','H'):
            graphs = task.graphs[role]
            require([int(g.id) for g in graphs] == roles['targets'][key][role], 'Feature role/order mismatch')
            scores = score_rows(cp, svm, split, graphs)
            require(rows.keys().isdisjoint(scores), 'Source or domain graph ID collision')
            rows.update(scores)
        if track == 'A':
            receipt['h_replay_max_abs_log_odds'][key] = replay_h(inv, seed, int(key[1:]), rows, files)
    if track == 'A' and split == 'node':
        receipt['s3_replay_max_abs_log_odds'] = replay_s3(inv, seed, rows, files)
    files.record(EXPERIMENT / 'scripts/access.py')
    files.record(EXPERIMENT / 'scripts/ranking.py')
    receipt['files_sha256'] = files.paths
    result = dict(track=track, split=split, seed=seed, roles=roles, scores=rows,
                  cal_labels=cal_labels, receipt=receipt)
    publish(out / f'{track}.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', required=True, choices=['node','edge'])
    parser.add_argument('--seed', required=True, type=int, choices=range(3405,3410))
    parser.add_argument('--track', default='both', choices=['A','B','both'])
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out != EXPERIMENT and out.is_relative_to(EXPERIMENT), 'All outputs must live inside S7')
    require(not (EXPERIMENT / 'manifest_frozen.json').exists(), 'S7 predictions have already been sealed')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with unit_lock(out):
        for track in ['A','B'] if args.track == 'both' else [args.track]:
            build(args.split, args.seed, track, out)
            print(f'Prepared {args.split} seed {args.seed} track {track}', flush=True)


if __name__ == '__main__':
    main()
