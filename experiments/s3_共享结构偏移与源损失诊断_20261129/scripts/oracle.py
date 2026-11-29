"""S3 development-only shared-offset oracle, in separate prepare/cache/fit/freeze/score processes.

The P1-001 global freeze authenticates role IDs, each selected checkpoint, and
the pre-H structural fit. No H feature, label, prediction or scoring table is
needed. Only fit and score have entry points to the raw class-label reader.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path

if __name__ == '__main__':
    for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[_var] = '1'

import numpy as np
import torch
from cela import pipeline
from cela.artifacts import digest, output_file, read_json, write_json
from experiments.s2_Mutagenicity单源P1与强基线_20261128.diagnostics import replay_h_gradients as replay
from experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts import inputs, neural, protocol, units
from legacy.s2_20261126.scripts import fixed_inputs, fixed_run, full_inputs, full_workers

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'configs/plan.json'
OUT = ROOT / 'results/dev-001/oracle'
RUN = protocol.FORMAL
SETTING = 'mutagenicity_node'
SEEDS = [3405, 3406, 3407, 3408, 3409]
SALT = 'cela-s3-oracle-node-P1-P0-v1'
LABEL_FILE = 'Mutagenicity_graph_labels.txt'
METHODS = ('zero', 'hat', 'sphere', 'free', 'gine_meanmax')
ATOL = 1e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def publish(path, obj):
    if not path.exists():
        try:
            write_json(path, obj)
        except FileExistsError:
            pass
    require(read_json(path) == obj, f'Immutable S3 record differs at {path}')


def select_roles(a, heldout, sources, *, size=249, salt=SALT):
    """Label-blind assignment. TU IDs are zero-based integers, including the tie breaker."""
    for group in (a, *heldout, *sources):
        require(all(type(i) is int and i >= 0 for i in group) and len(set(group)) == len(group),
                'Invalid or duplicated TU role ID')
    h = set().union(*heldout)
    s = set().union(*sources)
    eligible = set(a) - h - s
    require(len(eligible) == 2 * size, 'Unexpected number of eligible development IDs')
    ranked = sorted(eligible, key=lambda i: (sha256(f'{salt}|{i}'.encode('ascii')).digest(), i))
    return dict(fit=ranked[:size], eval=ranked[size:]), dict(
        original_A=len(a), any_H=len(h), any_P1=len(s), A_in_any_H=len(set(a) & h),
        A_in_any_P1=len(set(a) & s), A_in_both=len(set(a) & h & s), eligible=len(ranked))


def _registration():
    # Check the formal run code/config/input receipt against its fixed public
    # seal. Do not open FINAL, evaluation tables, or the predictions they score.
    plan = protocol.registration(RUN, create=False)
    require(digest(RUN / 'FROZEN.json') == replay.FREEZE_SHA, 'Unexpected formal P1-001 freeze')
    frozen = read_json(RUN / 'FROZEN.json')
    require(frozen['kind'] == 'p1-global-freeze' and frozen['units'] == 30
            and frozen['config_sha256'] == digest(RUN / 'config.json')
            and frozen['protocol_sha256'] == digest(RUN / 'protocol.json')
            and frozen['inputs_sha256'] == digest(RUN / 'inputs/inputs.json')
            and frozen['class_values'][SETTING] == [0, 1], 'Invalid P1-001 input lineage')
    cfg = read_json(PLAN)['oracle']
    registered = dict(setting=SETTING, source=1, target=0, seeds=SEEDS, rank_salt=SALT,
                      fit_size=249, eval_size=249, max_iter=250)
    require(all(cfg[k] == v for k, v in registered.items()), 'Unexpected S3 Oracle registration')
    return plan, frozen


def _inputs(create=False):
    plan, frozen = _registration()
    directory, receipt = full_inputs._receipt(RUN, RUN / 'config.json')
    role_keys = {f'{setting}/t{d}' for setting in plan['settings'] for d in plan['targets']}
    require(set(frozen['H']) == set(frozen['A']) == role_keys and len(role_keys) == 6,
            'Incomplete formal role roster')
    sources = []
    for setting in sorted(plan['settings']):
        domains = read_json(full_inputs._member(directory, receipt, Path(setting) / 'domains.json'))
        full_roster = sum((domains[str(d)] for d in plan['domains']), [])
        require(sorted(full_roster) == list(range(4337)), 'Unexpected TU domain coverage')
        fixed_inputs._check_original_domain(RUN/'config.json', plan, setting, 1, domains['1'])
        sources.append(domains['1'])
    target_cfg = inputs.target(RUN, plan, SETTING, 0)
    target_path = Path(target_cfg['data']['manifest'])
    target = read_json(target_path)
    a = frozen['A'][f'{SETTING}/t0']
    require(a == target['roles']['A'] and len(a) == 759, 'Original A differs from P1-001')
    roles, coverage = select_roles(a, list(frozen['H'].values()), sources)
    # Only the path, archive identity and fixed-width address metadata from S2
    # are evidence here. The S2 H grant is neither used nor expanded.
    offset_path = target_path.with_name('evaluation-offsets.json')
    offsets = read_json(full_inputs._member(directory, receipt, offset_path))
    spec = plan['datasets']['Mutagenicity']
    label_path = full_inputs._raw_path(spec, LABEL_FILE)
    identity = offsets['identity']
    require(offsets['sha256'] == spec['raw_sha256'][LABEL_FILE] and offsets['path'] == str(label_path)
            and full_inputs._identity(label_path.stat()) == identity and identity[2] == 2 * 4337
            and len(offsets['offsets']) == 4337
            and {i for i, v in enumerate(offsets['offsets']) if v is not None} == set(target['roles']['H'])
            and all(v == [2*i, 2] for i, v in enumerate(offsets['offsets']) if v is not None),
            'Registered TU binary-label archive identity or two-byte addressing differs')
    grant = dict(path=str(label_path), identity=identity, registered_sha256=offsets['sha256'],
                 identity_evidence_sha256=digest(offset_path), record_bytes=2, graph_count=4337)
    # Derive a feature-only manifest so the loader requests just the 498 IDs.
    index = full_inputs._member(directory, receipt, target_path.parent / target['tu_index'])
    manifest = dict(target, roles={'A': roles['fit'] + roles['eval']}, tu_index=str(index))
    path = OUT / 'manifest.json'
    scripts = [Path(__file__), ROOT/'scripts/oracle_math.py', ROOT/'scripts/oracle_metrics.py',
               Path(replay.__file__)]
    roster = dict(schema_version=1, experiment='s3-development-oracle-node-P1-P0',
                  formal_freeze_sha256=replay.FREEZE_SHA, plan_sha256=digest(PLAN),
                  code_sha256={p.name:digest(p) for p in scripts}, rank_salt=SALT,
                  feature_index_sha256=digest(index), target_manifest_sha256=digest(target_path),
                  seed_roster=SEEDS, roles=roles, coverage=coverage, raw_label_archive=grant)
    if create:
        publish(path, manifest)
        publish(OUT/'roster.json', roster)
    require(read_json(path) == manifest and read_json(OUT/'roster.json') == roster,
            'S3 role grant differs from registered formal IDs')
    return plan, frozen, roster, dict(data=dict(target_cfg['data'], manifest=str(path)))


def _role_labels(roster, role, requested):
    """A role receives exactly its registered ordered IDs and no adjacent bytes.

    S2 previously authenticated the full raw SHA. Matching device/inode/size/
    mtime_ns/ctime_ns binds that attestation to this open descriptor. Mutagenicity
    has 4337 binary LF-terminated records in exactly 8674 bytes, so each record
    has its minimum possible width, two. No scan, buffered read, or H grant.
    """
    if role not in ('fit', 'eval') or set(roster['roles']['fit']).intersection(roster['roles']['eval']):
        raise PermissionError('Unregistered or overlapping S3 label roles')
    registered = roster['roles'][role]
    archive = roster['raw_label_archive']
    if (not registered or list(requested) != list(registered) or len(set(registered)) != len(registered)
            or any(type(i) is not int or not 0 <= i < archive['graph_count'] for i in registered)
            or archive['record_bytes'] != 2 or archive['identity'][2] != 2*archive['graph_count']):
        raise PermissionError('Requested class-label scope differs from its S3 role')
    path = Path(archive['path'])
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        def check_archive():
            if (full_inputs._identity(os.fstat(fd)) != archive['identity']
                    or full_inputs._identity(path.stat()) != archive['identity']):
                raise PermissionError('Raw class-label identity changed after the registered full-file hash')
        check_archive()
        labels = []
        for i in registered:
            record = os.pread(fd, 2, 2*i)
            if record not in (b'0\n', b'1\n'):
                raise PermissionError(f'Invalid TU binary class record at authorized ID {i}')
            labels.append(record[0] - ord('0'))
        check_archive()
        return np.asarray(labels, dtype=np.int64)
    finally:
        os.close(fd)


def _source(plan, frozen, seed):
    opts, identity, root, cp_sha, cp, model = replay.load_source(plan, frozen, SETTING, seed)
    gm_path = root/'gine_meanmax/source.pt'
    gm_sha = read_json(root/'SOURCE.json')['files']['gine_meanmax/source.pt']
    require(digest(gm_path) == gm_sha, 'Frozen GINE-meanmax checksum differs')
    gm = torch.load(gm_path, map_location='cpu', weights_only=True)
    require(gm['method'] == 'gine_meanmax' and gm['source_identity'] == identity
            and gm['preprocessing'] == cp['preprocessing'] and gm['source_ids'] == cp['source_ids']
            and gm['settings'] == cp['settings'], 'Frozen GINE/CELA source lineage differs')
    _, target = units.deployment_identity(RUN, plan, SETTING, seed, 0, identity, root)
    require(list(map(int,target['ids'])) == frozen['A'][f'{SETTING}/t0'], 'Formal adaptation A differs')
    direction = units.direction_dir(RUN, SETTING, seed, 0)
    direction_sha = frozen['directions'][target['fit_id']]
    require(digest(direction/'DIRECTION.json') == direction_sha, 'Direction seal differs')
    ds = read_json(direction/'DIRECTION.json')
    require(ds['identity'] == target, 'Direction identity differs')
    for file in ('adaptation.json', 'adaptation-freeze.json'):
        require(digest(direction/file) == ds['files'][file], f'Frozen {file} differs')
    fit = read_json(direction/'adaptation.json')
    require(all(fit.get(k) == v for k,v in target.items()) and fit['kind'] == 's2-fixed-adaptation'
            and read_json(direction/'adaptation-freeze.json') == dict(kind='s2-fixed-fit-freeze',version=1,
                fit_id=target['fit_id'], role_sha256=target['role_sha256'], adaptation_sha256=ds['files']['adaptation.json']),
            'Unsupervised adaptation lineage differs')
    hat = fit['modes']['structural_only']
    require(fit['mode_status']['structural_only'] == 'fitted' and hat['nu'] == [0., 0.]
            and hat['components'] == [0]*10 and len(hat['eta']) == 10
            and np.isfinite(hat['eta']).all(), 'Expected one connected ten-token structural fit and frozen prior')
    provenance = dict(seed=seed, sources_sha256=target['source_sha256'], cela_sha256=cp_sha,
                      gine_meanmax_sha256=gm_sha, direction_sha256=direction_sha,
                      adaptation_sha256=ds['files']['adaptation.json'], hat_eta=hat['eta'])
    return opts, cp, model, gm, provenance


@torch.no_grad()
def _trace_graph(gid):
    from .oracle_math import freeze_order
    model, opts, graphs, hat = full_workers._state
    graph = graphs[str(gid)]
    orders = list(pipeline.orders(graph, opts.seed, 'predict', 8))
    order_sha = sha256(torch.stack(orders).numpy().astype('<i8', copy=False).tobytes()).hexdigest()
    traces = [model.trace(graph, order) for order in orders]
    native = [pipeline.ensemble(traces, None, None, 0.)[0].numpy(),
              pipeline.ensemble(traces, hat, [0]*10, 0.)[0].numpy()]
    sufficient = [freeze_order(trace) for trace in traces]
    return (gid, np.array([b for b,_ in sufficient]), np.concatenate([r for _,r in sufficient]),
            [len(r) for _,r in sufficient], order_sha, native)


def _cache_paths(seed):
    base = OUT/'cache'
    return {role: base/f'seed{seed}-{role}.npz' for role in ('fit','eval')}


def _save_npz(path, payload):
    if not path.exists():
        with output_file(path) as temp:
            with temp.open('wb') as stream:
                np.savez_compressed(stream, **payload)
    with np.load(path, allow_pickle=False) as stored:
        require(set(stored) == set(payload) and all(np.array_equal(stored[k], a) for k,a in payload.items()),
                f'Immutable cache contents differ at {path}')


def _packed(arrays):
    from .oracle_math import PackedOrders
    return PackedOrders(zero_log_odds=arrays['zero_log_odds'], log_rho=arrays['log_rho'], lengths=arrays['lengths'])


def cache_seed(plan, frozen, roster, cfg, seed, workers):
    opts, cp, model, gm, source = _source(plan, frozen, seed)
    paths = _cache_paths(seed)
    meta_path = OUT/'cache'/f'seed{seed}.json'
    identity = dict(roster_sha256=digest(OUT/'roster.json'), source=source, orders=8, phase='predict')
    if meta_path.exists():
        meta = _check_cache(seed, roster)
        require(all(meta[k] == v for k,v in identity.items()), 'Existing cache has different source provenance')
        return
    ids = roster['roles']['fit'] + roster['roles']['eval']
    graphs = fixed_run._load_role(cfg, 'A', cp, list(map(str, ids)))
    state = (model, opts, graphs, source['hat_eta'])
    audit = {}
    for role, path in paths.items():
        members = roster['roles'][role]
        print(f'seed {seed} {role} tracing {len(members)} graphs', flush=True)
        rows = list(full_workers.graph_work(_trace_graph, state, members, workers))
        require([row[0] for row in rows] == members, 'Incomplete or reordered trace results')
        arrays = dict(ids=np.array(members), zero_log_odds=np.stack([r[1] for r in rows]),
                      log_rho=np.concatenate([r[2] for r in rows]), lengths=np.array([r[3] for r in rows]),
                      order_hashes=np.array([r[4] for r in rows]),
                      gine_meanmax=neural.predict_gine(gm, [graphs[str(i)] for i in members]).numpy())
        packed = _packed(arrays)
        errors = {}
        for j,(name,eta) in enumerate([('zero', np.zeros(10)), ('hat',source['hat_eta'])]):
            native = np.stack([r[5][j] for r in rows])
            error = float(np.max(np.abs(packed.log_probs(np.asarray(eta)) - native)))
            require(error <= ATOL, f'{name} cache replay differs from production ensemble by {error} on {role}')
            errors[name] = error
        _save_npz(path, arrays)
        audit[role] = dict(graphs=len(members), orders=8*len(members), steps=int(arrays['lengths'].sum()),
                           max_abs_logp_native=errors, file_sha256=digest(path))
    publish(meta_path, dict(identity, roles=audit))
    _check_cache(seed, roster)


def _check_cache(seed, roster):
    meta = read_json(OUT/'cache'/f'seed{seed}.json')
    require(meta['source']['seed'] == seed and meta['orders'] == 8 and meta['phase'] == 'predict'
            and meta['roster_sha256'] == digest(OUT/'roster.json'), 'Wrong cache registration')
    for role,path in _cache_paths(seed).items():
        entry = meta['roles'][role]
        n = len(roster['roles'][role])
        require(entry['graphs'] == n and entry['orders'] == 8*n and entry['file_sha256'] == digest(path)
                and set(entry['max_abs_logp_native']) == {'zero','hat'}
                and all(0 <= v <= ATOL for v in entry['max_abs_logp_native'].values()), 'Invalid trace cache receipt')
    return meta


def _role_arrays(seed, role, roster):
    with np.load(_cache_paths(seed)[role], allow_pickle=False) as archive:
        arrays = {key:archive[key] for key in archive.files}
    n = len(roster['roles'][role])
    require(arrays['ids'].tolist() == roster['roles'][role] and arrays['zero_log_odds'].shape == (n,8)
            and arrays['lengths'].shape == (n,8) and arrays['order_hashes'].shape == (n,)
            and all(len(h) == 64 for h in arrays['order_hashes']), 'Cached graph IDs or orders differ')
    return _packed(arrays), arrays['gine_meanmax']


def _fit_path(seed):
    return OUT/'fit'/f'seed{seed}.json'


def _fit_id(seed):
    return dict(seed=seed, roster_sha256=digest(OUT/'roster.json'),
                cache_receipt_sha256=digest(OUT/'cache'/f'seed{seed}.json'))


def _verify_fit(seed):
    fit = read_json(_fit_path(seed))
    require(all(fit[k] == v for k,v in _fit_id(seed).items()), 'Unregistered fit or cache')
    hat = np.asarray(fit['hat_eta'])
    require(hat.shape == (10,) and np.isfinite(hat).all() and set(fit['fits']) == {'sphere','unrestricted'},
            'Invalid oracle fit roster')
    for key in ('sphere','unrestricted'):
        detail = fit['fits'][key]
        eta = np.asarray(detail['eta'], dtype=float)
        require(eta.shape == (10,) and np.isfinite(eta).all() and abs(eta.mean()) < 1e-8
                and np.isfinite(detail['fit_nll']), 'Invalid oracle solution')
        if key == 'sphere':
            require(abs(np.linalg.norm(eta) - np.linalg.norm(hat-hat.mean())) < 1e-8, 'Wrong oracle radius')
    return fit


def fit_seed(seed, roster):
    from .oracle_math import fit_oracles
    meta = _check_cache(seed, roster)
    if _fit_path(seed).exists():
        _verify_fit(seed)
        return
    packed, _ = _role_arrays(seed, 'fit', roster)
    fit_ids = roster['roles']['fit']
    y = _role_labels(roster, 'fit', fit_ids)
    hat = np.asarray(meta['source']['hat_eta'])
    fitted = fit_oracles(packed, y, hat, seed=seed, max_iter=250)
    controls = {name: packed.log_probs(eta) for name, eta in [('zero', np.zeros(10)), ('hat',hat)]}
    native_nll = {name: float(-z[np.arange(len(y)), y].mean()) for name, z in controls.items()}
    native_accuracy = {name: float((z.argmax(1) == y).mean()) for name, z in controls.items()}
    for item in fitted.values():
        exact = -packed.log_probs(np.asarray(item['eta']))[np.arange(len(y)),y].mean()
        require(abs(float(exact) - item['fit_nll']) < 1e-8, 'Fitted training objective differs from reconstruction')
    publish(_fit_path(seed), dict(_fit_id(seed), fit_count=len(y), hat_eta=hat.tolist(),
                                  control_fit_nll=native_nll, control_fit_accuracy=native_accuracy, fits=fitted))
    _verify_fit(seed)


def _prediction(seed, roster):
    cache = _check_cache(seed, roster)
    fit = _verify_fit(seed)
    require(fit['hat_eta'] == cache['source']['hat_eta'], 'Fit linked to a different structural adaptation')
    packed, gine = _role_arrays(seed, 'eval', roster)
    offsets = dict(zero=np.zeros(10), hat=fit['hat_eta'], sphere=fit['fits']['sphere']['eta'],
                   free=fit['fits']['unrestricted']['eta'])
    logs = {key: packed.log_probs(np.asarray(eta)) for key,eta in offsets.items()}
    logs['gine_meanmax'] = gine
    n = len(roster['roles']['eval'])
    for key,z in logs.items():
        require(z.shape == (n,2) and np.isfinite(z).all() and np.max(np.abs(np.logaddexp.reduce(z,axis=1))) < 1e-8,
                f'Invalid frozen posterior for {key}')
    return dict(_fit_id(seed), fit_sha256=digest(_fit_path(seed)), ids=roster['roles']['eval'],
                log_probability={k:v.tolist() for k,v in logs.items()})


def prediction_freeze(roster, create):
    """All five fits must exist before any eval predictions are published.

    Scoring reconstructs each sealed eval posterior before releasing its labels.
    """
    seal = OUT/'FROZEN.json'
    if not create and not seal.is_file():
        raise PermissionError('Scoring needs the complete, preexisting S3 five-seed prediction freeze')
    for seed in SEEDS:
        _verify_fit(seed)
    files, arrays = {}, {}
    for seed in SEEDS:
        obj = _prediction(seed, roster)
        path = OUT/'predictions'/f'seed{seed}.json'
        if create:
            publish(path, obj)
        require(read_json(path) == obj, 'Frozen evaluation predictions differ from fit/cache reconstruction')
        files[str(seed)] = dict(predictions_sha256=digest(path), fit_sha256=obj['fit_sha256'],
                                cache_receipt_sha256=obj['cache_receipt_sha256'])
        arrays[seed] = {k:np.asarray(z) for k,z in obj['log_probability'].items()}
    frozen = dict(kind='s3-development-oracle-predictions', schema_version=1,
                  plan_sha256=roster['plan_sha256'], roster_sha256=digest(OUT/'roster.json'),
                  eval_ids=roster['roles']['eval'], methods=list(METHODS), seeds=SEEDS, files=files)
    if create:
        publish(seal, frozen)
    if read_json(seal) != frozen:
        raise PermissionError('Five-seed evaluation seal differs from reconstructed predictions')
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','cache','fit','freeze','score'])
    parser.add_argument('--workers', default=16, type=int)
    parser.add_argument('--seed', choices=SEEDS, type=int, help='single seed for cache or fit')
    args = parser.parse_args()
    if args.workers < 1 or (args.seed is not None and args.stage not in ('cache','fit')):
        parser.error('positive worker count required; --seed applies only to cache and fit')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, frozen, roster, cfg = _inputs(create=args.stage == 'prepare')
    if args.stage in ('cache','fit'):
        for seed in ([args.seed] if args.seed is not None else SEEDS):
            with protocol.lock(OUT/'locks'/f'{args.stage}-{seed}.lock'):
                if args.stage == 'cache':
                    cache_seed(plan, frozen, roster, cfg, seed, args.workers)
                else:
                    fit_seed(seed, roster)
                print(f'{args.stage} seed {seed} verified', flush=True)
    elif args.stage in ('freeze','score'):
        with protocol.lock(OUT/'locks'/f'{args.stage}.lock'):
            logs = prediction_freeze(roster, create=args.stage == 'freeze')
            if args.stage == 'score':
                from .oracle_metrics import score
                ids = roster['roles']['eval']
                y = _role_labels(roster, 'eval', ids)
                publish(OUT/'scores.json', dict(freeze_sha256=digest(OUT/'FROZEN.json'),
                                                **score(ids, y, logs)))
    print(f'{args.stage} complete: {OUT}', flush=True)


if __name__ == '__main__':
    main()
