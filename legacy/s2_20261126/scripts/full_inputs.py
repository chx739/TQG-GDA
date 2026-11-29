"""Authenticate original TU domain partitions and prepare role-scoped full S2 inputs."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import io
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cela.artifacts import digest, read_json, write_json


def _identity(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _scope_key(ids):
    return hashlib.sha256(','.join(map(str, sorted(ids))).encode('ascii')).hexdigest()


def _label_metadata(path, expected, count, scopes):
    """Index opaque line boundaries while authenticating the registered byte stream."""
    offsets, checksum = [], hashlib.sha256()
    # A digest of a single binary label would disclose its class. Authenticate
    # whole registered domain rosters instead, in ascending graph-ID order.
    groups = [set() for _ in range(count)]
    states = {}
    for ids in scopes:
        key = _scope_key(ids)
        states[key] = hashlib.sha256()
        for i in ids:
            groups[i].add(key)
    with path.open('rb') as stream:
        identity = _identity(os.fstat(stream.fileno()))
        start = 0
        for gid, line in enumerate(stream):
            if gid >= count:
                raise PermissionError('TU label graph count differs')
            for key in groups[gid]:
                states[key].update(line)
            offsets.append([start, len(line)])
            checksum.update(line)
            start += len(line)
        if identity != _identity(os.fstat(stream.fileno())) or identity != _identity(path.stat()):
            raise PermissionError('TU label file changed during indexing')
    if checksum.hexdigest() != expected or len(offsets) != count:
        raise PermissionError('TU label checksum or graph count differs')
    return dict(offsets=offsets, sha256=expected, path=str(path), identity=identity,
                scope_sha256={key: state.hexdigest() for key, state in states.items()})


def _read_selected(metadata, label_path, expected, ids, allowed):
    """Use unbuffered reads so no other graph's label enters a role's process."""
    ids = list(ids)
    if (not ids or any(type(i) is not int or i < 0 for i in ids)
            or len(ids) != len(set(ids)) or set(ids) != set(allowed)):
        raise PermissionError('Requested label ID outside the permitted graph role')
    if metadata['path'] != str(label_path) or metadata['sha256'] != expected:
        raise PermissionError('Label metadata differs from the registered raw input')
    payloads = {}
    with label_path.open('rb', buffering=0) as stream:
        # A restored, byte-identical archive may have a new inode or timestamp.
        # Authenticate the actual domain payload below and guard this open read.
        identity = _identity(os.fstat(stream.fileno()))
        for gid in ids:
            offset, size = metadata['offsets'][gid]
            stream.seek(offset)
            buf = stream.read(size)
            if len(buf) != size:
                raise ValueError('Truncated permitted label record')
            payloads[gid] = buf
        if (_identity(os.fstat(stream.fileno())) != identity
                or _identity(label_path.stat()) != identity):
            raise PermissionError('Label file changed during scoped reads')
    checksum = hashlib.sha256()
    for i in sorted(ids):
        checksum.update(payloads[i])
    if checksum.hexdigest() != metadata['scope_sha256'].get(_scope_key(ids)):
        raise PermissionError('Authorized label bytes changed since indexing')
    return {gid: int(payloads[gid]) for gid in ids}


def _raw_path(spec, filename):
    root = Path(spec['raw_dir']).resolve(strict=True)
    path = root / filename
    if Path(filename).name != filename or path.resolve(strict=True).parent != root:
        raise ValueError('Raw file lies outside the registered TU directory')
    return path


def _feature_index(directory, dataset, spec, typed):
    from cela.data import build_tu_index

    raw = Path(spec['raw_dir']).resolve(strict=True)
    required = ['A', 'graph_indicator', 'node_labels', 'graph_labels']
    if typed:
        required.append('edge_labels')
    checksums = spec['raw_sha256']
    if not {f'{dataset}_{field}.txt' for field in required} <= checksums.keys():
        raise ValueError('Missing registered TU fields')
    label = f'{dataset}_graph_labels.txt'
    paths = {f: _raw_path(spec, f) for f in checksums}
    feature_paths = {f: p for f, p in paths.items() if f != label}
    identity = {f: _identity(path.stat()) for f, path in feature_paths.items()}
    for f, path in feature_paths.items():
        if digest(path) != checksums[f]:
            raise PermissionError(f'TU input checksum differs for {f}')
    membership = np.loadtxt(paths[f'{dataset}_graph_indicator.txt'], dtype=np.int64, ndmin=1, converters=int)
    if (membership.ndim != 1 or not len(membership) or membership[0] != 1
            or np.any(np.diff(membership) < 0) or np.any(np.diff(membership) > 1)):
        raise ValueError('TU graph IDs must be contiguous and nondecreasing')
    sizes = np.bincount(membership)[1:]
    edges = np.loadtxt(paths[f'{dataset}_A.txt'], delimiter=',', dtype=np.int64, ndmin=2, converters=int)
    if edges.shape[1] != 2 or (edges < 1).any() or (edges > len(membership)).any():
        raise ValueError('Invalid TU adjacency')
    unique = np.unique(np.sort(edges, axis=1), axis=0)
    edge_sizes = np.bincount(membership[unique[:, 0] - 1], minlength=len(sizes) + 1)[1:]
    schema = dict(dataset=dataset, typed_edges=typed, node_type_provenance=(
        'TU discrete atom type' if typed else 'TU discrete node type'))
    schema_path = directory / dataset / 'graph-schema.json'
    write_json(schema_path, schema | dict(roles={'graphs': list(range(len(sizes)))}))
    index = directory / dataset / 'tu-index.json'
    build_tu_index(dict(dataset=dataset, raw_dir=raw, manifest=schema_path), index)
    if any(_identity(path.stat()) != identity[f] or digest(path) != checksums[f] for f, path in feature_paths.items()):
        raise PermissionError('TU structural inputs changed during index preparation')
    return schema, {'node': sizes, 'idx': edge_sizes}


def _domains(config, plan, dataset, split, sizes):
    base = (Path(config).parent / plan['index_dir']).resolve(strict=True)
    domains = {}
    for domain in plan['domains']:
        name = f'{split}_{dataset}_{domain}.npy'
        path = base / name
        if path.resolve(strict=True).parent != base:
            raise ValueError('Domain index lies outside the registered directory')
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != plan['index_sha256'][name]:
            raise PermissionError(f'Domain index checksum differs for {name}')
        rows = np.load(io.BytesIO(blob), allow_pickle=False)
        if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer) or len(rows) < 3:
            raise ValueError('Each original domain needs a one-dimensional integer ID vector')
        domains[str(domain)] = rows.tolist()
    ids = [gid for domain in plan['domains'] for gid in domains[str(domain)]]
    if sorted(ids) != list(range(len(sizes))):
        raise ValueError('The four original domains must partition the TU graph IDs')
    if np.any(np.diff(sizes[ids]) > 0):
        raise ValueError(f'{split} domains must follow descending graph sizes')
    return domains


def _source_roles(ids, labels, seed):
    """R5 split_source_roles(.4, .4), followed by R4/R5 split_domain."""
    classes = sorted(set(labels.values()))
    if len(classes) != 2:
        raise ValueError('Source role requires exactly two classes')
    rng = np.random.RandomState(seed)
    train, val = [], []
    for value in classes:
        ordered = np.array(sorted(i for i in ids if labels[i] == value))
        n = len(ordered)
        if n < 3:
            raise ValueError('Source class has fewer than three graphs')
        permuted = ordered[rng.permutation(n)]
        n_ref = min(max(2, int(round(.4 * n))), n - 1)
        n_fit = min(max(1, int(round(.4 * n))), n - n_ref)
        if n_ref + n_fit == n:
            raise ValueError('R5 requires both classes in source validation')
        train.extend(permuted[:n_ref + n_fit].tolist())
        val.extend(permuted[n_ref + n_fit:].tolist())
    return {'train': sorted(train), 'val': sorted(val)}, classes


def _folds(plan, dataset, split, target, ids):
    def rank(gid):
        key = f'{plan["fold_salt"]}|{dataset}|{split}|{target}|{gid}'.encode('utf-8')
        return hashlib.sha256(key).digest(), gid

    ordered = sorted(ids, key=rank)
    return [{gid for gid in ordered[f::3]} for f in range(3)]


def _source_manifest(setting, source, seed):
    return Path(setting) / 'source' / f'M{source}' / f'seed{seed}' / 'manifest.json'


def _target_manifest(setting, target, fold):
    return Path(setting) / 'target' / f'M{target}' / f'fold-{fold}.json'


def _graph_manifest(path, schema, directory):
    return schema | dict(tu_index=os.path.relpath(directory / schema['dataset'] / 'tu-index.json', path.parent))


def _make_source(job):
    # Each worker receives the IDs of exactly one source domain, writes all its
    # seed-specific splits, then exits. No decoded labels return to the parent.
    directory, setting, source, ids, spec, schema, meta, seeds = job
    dataset = schema['dataset']
    filename = f'{dataset}_graph_labels.txt'
    labels = _read_selected(meta, _raw_path(spec, filename), spec['raw_sha256'][filename], ids, ids)
    for seed in seeds:
        roles, classes = _source_roles(ids, labels, seed)
        path = directory / _source_manifest(setting, source, seed)
        sidecars = {r: f'{r}-labels.json' for r in roles}
        for role, members in roles.items():
            write_json(path.parent / sidecars[role], {str(i): labels[i] for i in members})
        manifest = _graph_manifest(path, schema, directory)
        write_json(path, manifest | dict(setting=setting, source=source, seed=seed, roles=roles,
                                          class_values=classes, source_labels=sidecars))


def _build(directory, config, plan):
    by_dataset, all_domains, metadata, jobs = {}, {}, {}, []
    for dataset, spec in plan['datasets'].items():
        settings = [s for s in plan['settings'].values() if s['dataset'] == dataset]
        if not settings or any(s['typed'] != settings[0]['typed'] for s in settings):
            raise ValueError('Dataset edge schemas must agree')
        by_dataset[dataset] = _feature_index(directory, dataset, spec, settings[0]['typed'])
    for setting, spec in plan['settings'].items():
        dataset, split = spec['dataset'], spec['split']
        sizes = by_dataset[dataset][1][split]
        all_domains[setting] = _domains(config, plan, dataset, split, sizes)
    for dataset, raw_spec in plan['datasets'].items():
        filename = f'{dataset}_graph_labels.txt'
        scopes = [ids for setting, spec in plan['settings'].items() if spec['dataset'] == dataset
                  for ids in all_domains[setting].values()]
        graph_count = len(by_dataset[dataset][1]['node'])
        metadata[dataset] = _label_metadata(_raw_path(raw_spec, filename), raw_spec['raw_sha256'][filename],
                                            graph_count, scopes)
        write_json(directory / dataset / 'evaluation-offsets.json', metadata[dataset])
    for setting, spec in plan['settings'].items():
        dataset, split = spec['dataset'], spec['split']
        schema = by_dataset[dataset][0]
        domains = all_domains[setting]
        write_json(directory / setting / 'domains.json', domains)
        for domain in plan['domains']:
            ids = domains[str(domain)]
            folds = _folds(plan, dataset, split, domain, ids)
            for fold in [0, 1, 2, 'full']:
                roles = {'A': ids} if fold == 'full' else {
                    'A': [i for i in ids if i not in folds[fold]], 'H': [i for i in ids if i in folds[fold]]}
                path = directory / _target_manifest(setting, domain, fold)
                write_json(path, _graph_manifest(path, schema, directory) |
                           dict(setting=setting, target=domain, fold=fold, roles=roles))
            jobs.append((directory, setting, domain, ids, plan['datasets'][dataset], schema, metadata[dataset], plan['seeds']))
    with multiprocessing.get_context('spawn').Pool(1, maxtasksperchild=1) as pool:
        pool.map(_make_source, jobs, chunksize=1)
    files = {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob('*.json'))}
    write_json(directory / 'inputs.json', dict(version=1, config_sha256=digest(config), files=files))


def prepare(run, config):
    """Atomically publish a complete input bundle, or authenticate it on resume."""
    from . import full_protocol

    run, config = Path(run).resolve(), Path(config).resolve()
    plan = full_protocol.check(run, config)
    with (run / 'inputs.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (run / 'inputs').exists():
            with TemporaryDirectory(dir=run, prefix='.prepare-') as tmp:
                directory = Path(tmp) / 'inputs'
                directory.mkdir()
                _build(directory, config, plan)
                directory.rename(run / 'inputs')
        return verify_inputs(run, config)


def _receipt(run, config):
    inputs = Path(run) / 'inputs'
    receipt = read_json(inputs / 'inputs.json')
    if receipt['version'] != 1 or receipt['config_sha256'] != digest(config):
        raise PermissionError('Prepared inputs differ from the registered configuration')
    return inputs, receipt


def _member(inputs, receipt, path):
    path = (inputs / path).resolve(strict=True)
    relative = str(path.relative_to(inputs.resolve()))
    if digest(path) != receipt['files'].get(relative):
        raise PermissionError(f'Prepared input checksum differs for {relative}')
    return path


def verify_inputs(run, config):
    inputs, receipt = _receipt(run, config)
    expected = set(receipt['files'])
    actual = {str(p.relative_to(inputs)) for p in inputs.rglob('*') if p.is_file()}
    if actual != expected | {'inputs.json'}:
        raise PermissionError('Prepared input files differ from the receipt')
    for path in expected:
        _member(inputs, receipt, path)
    return receipt


def _task_config(run, config, manifest, setting, identity, scope, source_labels):
    inputs, receipt = _receipt(run, config)
    plan = read_json(config)
    spec = plan['settings'][setting]
    path = _member(inputs, receipt, manifest)
    record = read_json(path)
    if (record['setting'] != setting or record['dataset'] != spec['dataset']
            or any(record[k] != v for k, v in identity.items())):
        raise PermissionError('Prepared task identity differs')
    _member(inputs, receipt, path.parent / record['tu_index'])
    if source_labels:
        for sidecar in record['source_labels'].values():
            _member(inputs, receipt, path.parent / sidecar)
    data = dict(dataset=spec['dataset'], raw_dir=plan['datasets'][spec['dataset']]['raw_dir'],
                manifest=str(path), role_scope=scope)
    return dict(data=data, settings=plan['cela'] | ({'seed': identity['seed']} if 'seed' in identity else {}))


def source_config(run, config, setting, source, seed, *, source_labels=True):
    return _task_config(run, config, _source_manifest(setting, source, seed), setting,
                        dict(source=source, seed=seed), 'source', source_labels)


def target_config(run, config, setting, target, fold):
    fold = 'full' if fold is None else fold
    if fold not in (0, 1, 2, 'full'):
        raise ValueError('Unknown target fold')
    return _task_config(run, config, _target_manifest(setting, target, fold), setting,
                        dict(target=target, fold=fold), 'target', False)


def target_ids(run, setting, target):
    inputs = Path(run) / 'inputs'
    receipt = read_json(inputs / 'inputs.json')
    domains = read_json(_member(inputs, receipt, Path(setting) / 'domains.json'))
    return domains[str(target)]


@contextmanager
def evaluation_reader(run, config, freeze_sha):
    """Grant scoped evaluation reads after reconstructing the entire prediction freeze."""
    from . import full_protocol, full_score
    run, config = Path(run).resolve(), Path(config).resolve()
    seal = run / 'FROZEN.json'
    if digest(seal) != freeze_sha:
        raise PermissionError('Evaluation requires the authenticated prediction freeze')
    frozen = read_json(seal)
    plan = full_protocol.check(run, config)
    expected_units = len(plan['settings']) * len(plan['domains']) * (len(plan['domains'])-1) * len(plan['seeds'])
    if frozen.get('kind') != 's2-full-freeze' or frozen.get('units') != expected_units:
        raise PermissionError('Incomplete prediction freeze')
    current, directions, statuses = full_score.collect(run, config, plan)
    if current != frozen or digest(seal) != freeze_sha:
        raise PermissionError('Full matrix does not match the prediction freeze')
    active = True
    def read_labels(setting, target, ids, class_values):
        if not active or digest(seal) != freeze_sha:
            raise PermissionError('Expired or changed evaluation grant')
        return _read_target_labels(run, config, frozen, setting, target, ids, class_values)
    try:
        yield read_labels, directions, statuses
    finally:
        active = False


def _read_target_labels(run, config, frozen, setting, target, ids, class_values):
    """Decode one checked domain under an authenticated whole-matrix grant."""
    inputs, receipt = _receipt(run, config)
    if frozen.get('kind') != 's2-full-freeze' or frozen.get('inputs_sha256') != digest(inputs / 'inputs.json'):
        raise PermissionError('Evaluation inputs differ from prediction freeze')
    plan = read_json(config)
    dataset = plan['settings'][setting]['dataset']
    spec = plan['datasets'][dataset]
    meta = read_json(_member(inputs, receipt, Path(dataset) / 'evaluation-offsets.json'))
    filename = f'{dataset}_graph_labels.txt'
    classes = list(class_values)
    if len(classes) != 2 or classes != sorted(set(classes)) or any(type(v) is not int for v in classes):
        raise ValueError('Expected the two sorted raw source classes')
    ids = list(ids)
    allowed = target_ids(run, setting, target)
    if (ids != allowed or ids != frozen['H'][f'{setting}/t{target}']
            or classes != frozen['class_values'][setting]):
        raise PermissionError('Evaluation roster or class mapping differs from prediction freeze')
    labels = _read_selected(meta, _raw_path(spec, filename), spec['raw_sha256'][filename], ids, allowed)
    return [classes.index(labels[i]) for i in ids]


if __name__ == '__main__':
    from . import full_protocol

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare'], nargs='?', default='prepare')
    parser.add_argument('--config', type=Path, default=full_protocol.DEFAULT_CONFIG)
    parser.add_argument('--run', type=Path, default=full_protocol.FORMAL_RUN)
    args = parser.parse_args()
    full_protocol.register(args.run, args.config)
    receipt = prepare(args.run, args.config)
    print(f'Authenticated {len(receipt["files"])} full S2 input files')
