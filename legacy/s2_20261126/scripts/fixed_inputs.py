"""Prepare CELA's seeded source splits and fixed, label-blind target rosters."""
from contextlib import contextmanager
import fcntl
import hashlib
import io
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cela.artifacts import digest, read_json, write_json
from . import full_inputs

SPLIT_FIELDS = ('source_split', 'source_train_fraction', 'target_split', 'target_holdout_fraction')


def _ranked_prefix(ids, namespace, fraction):
    if not 0 < fraction < 1 or len(ids) < 2:
        raise ValueError('Both sides of the split must contain graphs')
    def rank(gid):
        return hashlib.sha256(f'{namespace}|{gid}'.encode('utf-8')).digest(), gid
    count = max(1, min(len(ids) - 1, round(len(ids) * fraction)))
    return set(sorted(ids, key=rank)[:count])


def _target_roles(domain, setting, target, salt, fraction):
    """Rank only zero-based graph identities, then restore benchmark roster order."""
    if len(domain) != len(set(domain)) or any(type(i) is not int or i < 0 for i in domain):
        raise ValueError('Invalid original domain IDs')
    held = _ranked_prefix(domain, f'{salt}|{setting}|M{target}', fraction)
    return dict(A=[i for i in domain if i not in held], H=[i for i in domain if i in held])


def _stratified_source(ids, labels, setting, source, seed, salt, fraction):
    if set(ids) != set(labels) or len(ids) != len(labels):
        raise ValueError('Source labels must cover exactly one original domain')
    classes = sorted(set(labels.values()))
    if len(classes) != 2:
        raise ValueError('Expected two source classes')
    namespace = f'{salt}|{setting}|M{source}|{seed}'
    train = set()
    for value in classes:
        members = [i for i in ids if labels[i] == value]
        train.update(_ranked_prefix(members, namespace, fraction))
    return dict(train=sorted(train), val=sorted(set(ids) - train)), classes


def _prepare_source(job):
    directory, setting, source, ids, spec, schema, metadata, seeds, salt, fraction = job
    filename = f'{schema["dataset"]}_graph_labels.txt'
    labels = full_inputs._read_selected(metadata, full_inputs._raw_path(spec, filename),
                                        spec['raw_sha256'][filename], ids, ids)
    for seed in seeds:
        roles, classes = _stratified_source(ids, labels, setting, source, seed, salt, fraction)
        path = directory / full_inputs._source_manifest(setting, source, seed)
        sidecars = {}
        for role, members in roles.items():
            sidecars[role] = f'{role}-labels.json'
            write_json(path.parent / sidecars[role], {str(i): labels[i] for i in members})
        manifest = full_inputs._graph_manifest(path, schema, directory)
        write_json(path, manifest | dict(setting=setting, source=source, seed=seed, roles=roles,
                                          class_values=classes, source_labels=sidecars))


def _target_manifest(setting, target):
    return Path(setting) / 'target' / f'M{target}' / 'manifest.json'


def _scoped_metadata(metadata, ids):
    members = set(ids)
    key = full_inputs._scope_key(ids)
    return metadata | dict(offsets=[offset if i in members else None for i, offset in enumerate(metadata['offsets'])],
                           scope_sha256={key: metadata['scope_sha256'][key]})


def _build(directory, config, plan):
    dataset = 'Mutagenicity'
    spec = plan['datasets'][dataset]
    schema, sizes = full_inputs._feature_index(directory, dataset, spec, typed=True)
    source_domains, holdouts = {}, {}
    for setting, setting_spec in plan['settings'].items():
        split = setting_spec['split']
        domains = full_inputs._domains(config, plan, dataset, split, sizes[split])
        write_json(directory / setting / 'domains.json', domains)
        for domain in plan['domains']:
            ids = domains[str(domain)]
            roles = _target_roles(ids, setting, domain, plan['target_split'], plan['target_holdout_fraction'])
            source_domains[setting, domain] = ids
            holdouts[setting, domain] = roles['H']
            path = directory / _target_manifest(setting, domain)
            manifest = full_inputs._graph_manifest(path, schema, directory)
            write_json(path, manifest | dict(setting=setting, target=domain, roles=roles))

    # Authenticate opaque raw records once. A source worker receives the scope
    # of its own domain. Each evaluation table addresses just one target's H.
    filename = f'{dataset}_graph_labels.txt'
    metadata = full_inputs._label_metadata(full_inputs._raw_path(spec, filename), spec['raw_sha256'][filename],
                                           len(sizes['node']), [*source_domains.values(), *holdouts.values()])
    for (setting, domain), ids in holdouts.items():
        path = _target_manifest(setting, domain).with_name('evaluation-offsets.json')
        write_json(directory / path, _scoped_metadata(metadata, ids))
    jobs = []
    for (setting, domain), ids in source_domains.items():
        scoped = _scoped_metadata(metadata, ids)
        jobs.append((directory, setting, domain, ids, spec, schema, scoped, plan['seeds'],
                     plan['source_split'], plan['source_train_fraction']))
    with multiprocessing.get_context('spawn').Pool(1, maxtasksperchild=1) as pool:
        pool.map(_prepare_source, jobs, chunksize=1)
    files = {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob('*.json'))}
    split = {k: plan[k] for k in SPLIT_FIELDS}
    write_json(directory / 'inputs.json', dict(version=1, config_sha256=digest(config), files=files, split=split))


def prepare(run, config):
    from . import fixed_protocol

    run, config = Path(run).resolve(), Path(config).resolve()
    plan = fixed_protocol.check(run, config)
    with (run / 'inputs.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (run / 'inputs').exists():
            with TemporaryDirectory(dir=run, prefix='.prepare-') as tmp:
                directory = Path(tmp) / 'inputs'
                directory.mkdir()
                _build(directory, config, plan)
                directory.rename(run / 'inputs')
        return verify_inputs(run, config)


def _checked_roles(inputs, receipt, setting, target):
    domains = read_json(full_inputs._member(inputs, receipt, Path(setting) / 'domains.json'))
    manifest = read_json(full_inputs._member(inputs, receipt, _target_manifest(setting, target)))
    split = receipt['split']
    ids = domains[str(target)]
    expected = _target_roles(ids, setting, target, split['target_split'], split['target_holdout_fraction'])
    if (manifest['setting'] != setting or manifest['target'] != target or manifest['dataset'] != 'Mutagenicity'
            or 'source_labels' in manifest or manifest['roles'] != expected):
        raise PermissionError('Fixed target roles differ from the CELA partition')
    return manifest['roles'], ids


def _check_split(receipt, plan):
    if receipt['split'] != {k: plan[k] for k in SPLIT_FIELDS}:
        raise PermissionError('Prepared split parameters differ from the registered plan')


def _check_original_domain(config, plan, setting, target, ids):
    spec = plan['settings'][setting]
    filename = f'{spec["split"]}_{spec["dataset"]}_{target}.npy'
    blob = (Path(config).parent / plan['index_dir'] / filename).read_bytes()
    if (hashlib.sha256(blob).hexdigest() != plan['index_sha256'][filename]
            or np.load(io.BytesIO(blob), allow_pickle=False).tolist() != ids):
        raise PermissionError('Fixed target domain differs from the registered original index')


def verify_inputs(run, config):
    receipt = full_inputs.verify_inputs(run, config)
    inputs, plan = Path(run) / 'inputs', read_json(config)
    _check_split(receipt, plan)
    for setting in plan['settings']:
        for target in plan['domains']:
            roles, ids = _checked_roles(inputs, receipt, setting, target)
            _check_original_domain(config, plan, setting, target, ids)
            path = _target_manifest(setting, target).with_name('evaluation-offsets.json')
            meta = read_json(full_inputs._member(inputs, receipt, path))
            if (set(meta['scope_sha256']) != {full_inputs._scope_key(roles['H'])}
                    or {i for i, offset in enumerate(meta['offsets']) if offset is not None} != set(roles['H'])):
                raise PermissionError('Evaluation offsets and byte checksums must be scoped to H')
    return receipt


def target_config(run, config, setting, target):
    inputs, receipt = full_inputs._receipt(run, config)
    plan = read_json(config)
    _check_split(receipt, plan)
    _, ids = _checked_roles(inputs, receipt, setting, target)
    _check_original_domain(config, plan, setting, target, ids)
    return full_inputs._task_config(run, config, _target_manifest(setting, target), setting,
                                    dict(target=target), 'target', False)


def source_config(run, config, setting, source, seed, *, source_labels=True):
    cfg = full_inputs._task_config(run, config, full_inputs._source_manifest(setting, source, seed), setting,
                                   dict(source=source, seed=seed), 'source', False)
    inputs, receipt = full_inputs._receipt(run, config)
    plan = read_json(config)
    _check_split(receipt, plan)
    path = Path(cfg['data']['manifest'])
    record = read_json(path)
    roles = record['roles']
    domains = read_json(full_inputs._member(inputs, receipt, Path(setting) / 'domains.json'))
    ids = domains[str(source)]
    _check_original_domain(config, plan, setting, source, ids)
    sidecars = dict(train='train-labels.json', val='val-labels.json')
    if (set(roles) != set(sidecars) or record['source_labels'] != sidecars
            or sorted(roles['train'] + roles['val']) != sorted(ids)):
        raise PermissionError('Source roles must partition the registered source domain')
    if source_labels:
        labels = {}
        for role, filename in sidecars.items():
            sidecar = path.parent / filename
            if sidecar.resolve(strict=True) != sidecar:
                raise PermissionError('Source labels must reside inside their registered role')
            rows = read_json(full_inputs._member(inputs, receipt, sidecar))
            if set(rows) != set(map(str, roles[role])) or any(type(y) is not int for y in rows.values()):
                raise PermissionError('Source label records differ from the selected role')
            labels.update({int(i): y for i, y in rows.items()})
        expected, classes = _stratified_source(ids, labels, setting, source, seed,
                                               plan['source_split'], plan['source_train_fraction'])
        if roles != expected or record['class_values'] != classes:
            raise PermissionError('Source roles differ from the seeded CELA split')
    return cfg


def target_ids(run, setting, target):
    """Return the only target IDs that may be scored, in registered H order."""
    inputs = Path(run) / 'inputs'
    roles, _ = _checked_roles(inputs, read_json(inputs / 'inputs.json'), setting, target)
    return roles['H']


@contextmanager
def evaluation_reader(run, config, freeze_sha):
    from . import fixed_protocol, fixed_score

    run, config = Path(run).resolve(), Path(config).resolve()
    seal = run / 'FROZEN.json'
    if digest(seal) != freeze_sha:
        raise PermissionError('Evaluation requires the authenticated prediction freeze')
    frozen = read_json(seal)
    plan = fixed_protocol.check(run, config)
    units = len(plan['settings']) * len(plan['domains']) * (len(plan['domains']) - 1) * len(plan['seeds'])
    if frozen.get('kind') != 's2-fixed-freeze' or frozen.get('units') != units:
        raise PermissionError('Incomplete fixed A/H prediction freeze')
    current, directions, statuses = fixed_score.collect(run, config, plan)
    if current != frozen or digest(seal) != freeze_sha:
        raise PermissionError('Fixed A/H matrix does not match the prediction freeze')

    active = True
    def read_labels(setting, target, ids, class_values):
        if not active or digest(seal) != freeze_sha:
            raise PermissionError('Expired or changed evaluation grant')
        inputs, receipt = full_inputs._receipt(run, config)
        if frozen['inputs_sha256'] != digest(inputs / 'inputs.json'):
            raise PermissionError('Evaluation inputs differ from the fixed A/H freeze')
        roles, domain = _checked_roles(inputs, receipt, setting, target)
        _check_original_domain(config, plan, setting, target, domain)
        key = f'{setting}/t{target}'
        ids, classes = list(ids), list(class_values)
        if (ids != roles['H'] or ids != frozen['H'][key] or roles['A'] != frozen['A'][key]
                or classes != frozen['class_values'][setting] or len(classes) != 2
                or classes != sorted(set(classes)) or any(type(c) is not int for c in classes)):
            raise PermissionError('Evaluation roster or source class mapping differs from freeze')
        dataset = plan['settings'][setting]['dataset']
        spec = plan['datasets'][dataset]
        filename = f'{dataset}_graph_labels.txt'
        path = _target_manifest(setting, target).with_name('evaluation-offsets.json')
        meta = read_json(full_inputs._member(inputs, receipt, path))
        labels = full_inputs._read_selected(meta, full_inputs._raw_path(spec, filename), spec['raw_sha256'][filename],
                                            ids, roles['H'])
        return [classes.index(labels[i]) for i in ids]
    try:
        yield read_labels, directions, statuses
    finally:
        active = False
