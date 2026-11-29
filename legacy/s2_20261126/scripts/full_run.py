"""Train a shared strict source pair and deploy four independent fits per full S2 direction."""
from dataclasses import asdict, replace
import fcntl
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cela import adaptation, pipeline, warmup
from cela.artifacts import digest, read_json, write_json
from cela.data import load_task
from cela.model import shifted_prior_logits
from . import full_inputs, full_protocol, full_workers, native_diagnostics, source as trainer, warm_run


def source_dir(run, setting, source, seed):
    return Path(run) / 'sources' / setting / f's{source}' / f'seed-{seed}'


def direction_dir(run, setting, source, target, seed):
    return Path(run) / 'directions' / setting / f's{source}-t{target}' / f'seed-{seed}'


def _registered(run, config, setting, source, seed):
    plan = full_protocol.check(run, config)
    if setting not in plan['settings'] or source not in plan['domains'] or seed not in plan['seeds']:
        raise ValueError('unregistered source setting, domain or seed')
    return plan


def _source_inputs(run, config, plan, setting, source, seed, *, training):
    cfg = full_inputs.source_config(run, config, setting, source, seed, source_labels=training)
    cfg = dict(cfg, gin_ce_epochs=plan['gin_ce_epochs'])
    roles = read_json(cfg['data']['manifest'])['roles']
    identity = dict(setting=setting, source=source, seed=seed, dataset=cfg['data']['dataset'],
                    protocol_sha256=digest(run/'protocol.json'), config_sha256=digest(config),
                    inputs_sha256=digest(run/'inputs/inputs.json'),
                    source_manifest_sha256=digest(cfg['data']['manifest']),
                    train_ids=list(map(str, roles['train'])), val_ids=list(map(str, roles['val'])))
    # dataset is already part of both native checkpoint formats.
    del identity['dataset']
    return cfg, identity


def _joint_evidence(base, identity, cfg, baseline, *, recover=False):
    opts = pipeline.Settings(**cfg['settings'])
    joint = base/'cela'
    cp = torch.load(joint/'source.pt', map_location='cpu', weights_only=True)
    latest = torch.load(joint/'latest.pt', map_location='cpu', weights_only=True)
    warm_run.check_fields(latest, dict(epoch=opts.epochs, identity=identity), 'joint optimizer checkpoint')
    records = latest['history']
    losses = [row['ce'] for row in records]
    if ([row['epoch'] for row in records] != list(range(1, opts.epochs+1))
            or not all(map(math.isfinite, losses)) or latest['best_epoch'] != 1 + losses.index(min(losses))):
        raise ValueError('invalid joint validation history or selected epoch')
    warm_run.check_fields(cp, dict(identity, kind='cela-source', version=1, dataset=cfg['data']['dataset'],
                          settings=asdict(opts), source_ids=baseline['source_ids'],
                          preprocessing=baseline['preprocessing'], best_epoch=latest['best_epoch'],
                          validation_ce=losses), 'joint checkpoint')
    if ('warmup_sha256' in cp or cp['model'].keys() != latest['best'].keys()
            or any(not torch.equal(t, latest['best'][k]) for k,t in cp['model'].items())):
        raise ValueError('joint weights differ from the independently trained validation selection')
    sha = digest(joint/'source.pt')
    history = dict(identity, source_sha256=sha, history=records, best_epoch=cp['best_epoch'])
    path = joint/'history.json'
    if recover and not path.exists():
        write_json(path, history)
    if read_json(path) != history:
        raise ValueError('joint history or checkpoint checksum differs')
    return cp, sha


def _source_models(run, config, plan, setting, source, seed, *, recover=False):
    cfg, identity = _source_inputs(run, config, plan, setting, source, seed, training=False)
    base = source_dir(run, setting, source, seed)
    gin, gin_sha = warm_run.load_warm(base/'gin_ce', identity, cfg)
    opts = pipeline.Settings(**cfg['settings'])
    lineage = warm_run.joint_lineage(identity, opts, gin, gin_sha)
    cp, cela_sha = _joint_evidence(base, lineage, cfg, gin, recover=recover)
    evidence = dict(identity, class_values=cp['preprocessing']['class_values'],
                    sources=dict(cela=cela_sha, gin_ce=gin_sha),
                    history_sha256={m:digest(base/m/'history.json') for m in ('cela', 'gin_ce')})
    return evidence, opts, cp, gin


def verify_source(run, config_path, setting, source, seed):
    """Authenticate both selected checkpoints without opening any source-label capability."""
    run = Path(run)
    plan = _registered(run, config_path, setting, source, seed)
    evidence, _, _, _ = _source_models(run, config_path, plan, setting, source, seed)
    return evidence


def _enable_run(run, workers):
    if (run/'FROZEN.json').exists():
        raise ValueError('full S2 run is frozen')
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def train_source(run, config_path, setting, source, seed, workers):
    run = Path(run)
    plan = _registered(run, config_path, setting, source, seed)
    _enable_run(run, workers)
    base = source_dir(run, setting, source, seed)
    base.mkdir(parents=True, exist_ok=True)
    with (base/'train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cfg, identity = _source_inputs(run, config_path, plan, setting, source, seed, training=True)
        opts = pipeline.Settings(**cfg['settings'])
        if (opts.warmup_epochs or opts.backbone != 'pyg_gin' or opts.epochs != cfg['gin_ce_epochs']
                or not opts.calibrate_prior or opts.bootstrap_samples < 1):
            raise ValueError('full S2 requires budget-matched independent strict CELA and GIN-CE')
        home, joint = base/'gin_ce', base/'cela'
        if not home.exists():
            task = load_task(cfg['data'], roles=('train', 'val'))
            baseline = warmup.train_warmup(task, replace(opts, warmup_epochs=cfg['gin_ce_epochs']))
            baseline.update(identity, dataset=cfg['data']['dataset'])
            with TemporaryDirectory(dir=base, prefix='.gin-') as tmp:
                staged = Path(tmp)/'gin_ce'
                staged.mkdir()
                trainer.save(staged/'source.pt', baseline)
                write_json(staged/'history.json', warm_run.warm_history(baseline, staged/'source.pt', identity))
                staged.rename(home)
        baseline, gin_sha = warm_run.load_warm(home, identity, cfg)
        lineage = warm_run.joint_lineage(identity, opts, baseline, gin_sha)
        if not (joint/'source.pt').exists():
            if (joint/'history.json').exists():
                raise ValueError('joint history exists without selected weights')
            try:
                trainer.train(cfg, joint, 'cela', None, workers, lineage)
            finally:
                trainer._worker_state = None
        evidence, _, _, _ = _source_models(run, config_path, plan, setting, source, seed, recover=True)
        return evidence


def _cohorts(run, config, setting, target, source_ids):
    original = [str(i) for i in full_inputs.target_ids(run, setting, target)]
    target_set = set(original)
    if len(original) != len(target_set) or target_set.intersection(source_ids):
        raise ValueError('target identities overlap the source or repeat')
    cohorts, assignment = {}, {}
    for fold in (0, 1, 2, 'full'):
        tag = 'full' if fold == 'full' else f'fold-{fold}'
        cfg = full_inputs.target_config(run, config, setting, target, fold)
        manifest = cfg['data']['manifest']
        roles = read_json(manifest)['roles']
        adapt_ids = list(map(str, roles['A']))
        full = fold == 'full'
        predict_ids = original if full else list(map(str, roles['H']))
        if (len(set(adapt_ids)) != len(adapt_ids) or not adapt_ids or not predict_ids
                or len(set(predict_ids)) != len(predict_ids)):
            raise ValueError('empty or repeated graph IDs in a target fold')
        if full:
            if set(roles) != {'A'} or set(adapt_ids) != target_set:
                raise ValueError('full fit must use all unlabeled target graphs')
        else:
            if (set(roles) != {'A','H'} or set(adapt_ids) != target_set - set(predict_ids)
                    or not set(predict_ids) <= target_set or set(predict_ids).intersection(assignment)):
                raise ValueError('cross-fit adaptation and prediction must be complementary target folds')
            assignment.update(dict.fromkeys(predict_ids, fold))
        cohorts[tag] = dict(protocol='transductive' if full else 'crossfit', fold=None if full else fold,
                            role_sha256=digest(manifest), ids=adapt_ids, prediction_ids=predict_ids)
    if set(assignment) != target_set:
        raise ValueError('cross-fit predictions must cover the target exactly once')
    return original, cohorts, assignment, cfg


def _fit_parameters(replay, opts, classes):
    args = dict(ridge=opts.ridge, max_iter=opts.max_iter, tol=opts.tolerance)
    boot = dict(bootstrap_samples=opts.bootstrap_samples, seed=opts.seed)
    try:
        return adaptation.fit_modes(replay, **args, **boot)
    except RuntimeError as exc:
        if not str(exc).startswith('Cannot construct structure predictions: fit status '):
            raise
    # Preserve original graph-bootstrap outcomes and allow the independent
    # zero-tilt prior fit to proceed when the structural optimizer stopped.
    eta, components, structural = adaptation.fit_structure(replay(), **args, **boot)
    if structural['converged']:
        raise RuntimeError('structural failure was not reproducible')
    zero = torch.zeros_like(eta)
    prior, diagnostics = adaptation.fit_prior(replay(), zero, components, **args)
    available = diagnostics['converged'] or diagnostics['status'] == 'no_calibration_information'
    modes = dict(zero=(zero, components, torch.zeros(classes, dtype=torch.float64)))
    status = dict.fromkeys(native_diagnostics.MODES, 'fit_failed')
    status['zero'] = 'fitted'
    if available:
        modes['prior_only'] = zero, components, prior
        status['prior_only'] = 'fitted' if diagnostics['converged'] else diagnostics['status']
    return modes, dict(structure=structural, mode_status=status, prior_only=dict(diagnostics, available=available),
                       prior_calibrated=dict(status='structure_fit_failed', available=False, converged=False),
                       prediction_response={})


def _finite_vector(row, key, width, mode):
    values = row.get(key)
    if (not isinstance(values, list) or len(values) != width or
            any(type(v) not in (int, float) or abs(v) > np.finfo(float).max for v in values)):
        raise ValueError(f'invalid {key} for {mode}')
    vector = np.asarray(values, dtype=np.float64)
    if not np.isfinite(vector).all():
        raise ValueError(f'nonfinite {key} for {mode}')
    return vector


def _centered(vector):
    scale = np.max(np.abs(vector))
    # Divide before summation so even the largest finite, cancelling prior shifts
    # can be checked without overflow or an absolute tolerance on tiny offsets.
    return scale == 0 or abs(math.fsum(vector / scale)) <= 16 * len(vector) * np.finfo(float).eps


def _validate_parameters(fit):
    structure = fit['diagnostics']['structure']
    support = np.asarray(structure['pair_graph_support'])
    width = adaptation.N_TOKENS
    if (support.shape != (width, width) or support.dtype.kind not in 'iu'
            or (support < 0).any() or (support > len(fit['ids'])).any()
            or np.any(support.diagonal()) or not np.array_equal(support, support.T)):
        raise ValueError('invalid empirical token comparison support')
    components, groups, _ = adaptation._components(support)
    if groups != structure['components']:
        raise ValueError('reported components differ from empirical support')
    modes = fit['modes']
    classes = len(fit['class_values'])
    for name, row in modes.items():
        eta = _finite_vector(row, 'eta', width, name)
        nu = _finite_vector(row, 'nu', classes, name)
        prior = _finite_vector(row, 'class_prior', classes, name)
        if (prior < 0).any() or (prior > 1).any() or abs(math.fsum(prior) - 1) > 1e-12:
            raise ValueError(f'invalid class_prior for {name}')
        expected = np.zeros_like(components) if name == 'v2_global' else components
        ids = row.get('components')
        if (not isinstance(ids, list) or any(type(i) is not int for i in ids)
                or not np.array_equal(ids, expected)):
            raise ValueError(f'incorrect component IDs for {name}')
        if name in ('zero', 'prior_only'):
            if eta.any():
                raise ValueError(f'nonzero eta for {name}')
        elif (eta.tolist() != modes['structural_only']['eta'] or
              not all(_centered(eta[group]) for group in groups)):
            raise ValueError(f'unshared or uncentered structural eta for {name}')
        uses_prior = name in native_diagnostics.PRIOR_MODES and fit['mode_status'][name] == 'fitted'
        if (not uses_prior and nu.any()) or not _centered(nu):
            raise ValueError(f'invalid class bias nu for {name}')


def available_modes(fit, opts):
    diag = fit['diagnostics']
    if fit['mode_status'] != diag['mode_status']:
        raise ValueError('inconsistent fit and diagnostic mode status')
    if diag['structure']['converged']:
        modes = native_diagnostics.available_modes(fit, opts)
        _validate_parameters(fit)
        return modes
    if diag['structure']['status'] not in {'solver_stopped', 'no_finite_unregularized_optimum'}:
        raise ValueError('unexpected failed structural fit')
    prior = diag['prior_only']
    solved = prior['status'] in native_diagnostics.PRIOR_SUCCESS
    fallback = prior['status'] == 'no_calibration_information'
    if prior['converged'] != solved or prior['available'] != (solved or fallback):
        raise ValueError('inconsistent standalone prior status')
    status = dict.fromkeys(native_diagnostics.MODES, 'fit_failed')
    status.update(zero='fitted', prior_only='fitted' if solved else
                  'no_calibration_information' if fallback else 'fit_failed')
    modes = tuple(k for k,v in status.items() if v != 'fit_failed')
    if (diag['mode_status'] != status or set(fit['modes']) != set(modes)
            or diag['prior_calibrated'] != dict(status='structure_fit_failed', available=False, converged=False)):
        raise ValueError('invalid failed-structure mode roster')
    # The bootstrap uses the original comparison components even when eta is
    # unavailable. The shared validator checks all sample-level arrays below.
    native_diagnostics.validate_structure_bootstrap(diag['structure'], fit['modes']['zero'], len(fit['ids']), opts)
    _validate_parameters(fit)
    return modes


def _fit_file(path, expected, opts, model, graphs, cache):
    if not path.is_file():
        ids = expected['ids']
        def replay():
            return full_workers.replay(cache, ids, opts)

        modes, diagnostics = _fit_parameters(replay, opts, len(expected['class_values']))
        priors = torch.stack([model.prior_logits(graphs[gid]).double() for gid in ids])
        estimates = {name:dict(eta=eta.tolist(), components=group.tolist(), nu=nu.tolist(),
                              class_prior=shifted_prior_logits(priors, nu).softmax(1).mean(0).tolist())
                     for name,(eta, group, nu) in modes.items()}
        fitted = dict(expected, kind='s2-full-adaptation', modes=estimates, diagnostics=diagnostics,
                      mode_status=diagnostics['mode_status'])
        available_modes(fitted, opts)
        write_json(path, fitted)
    fitted = read_json(path)
    warm_run.check_fields(fitted, dict(expected, kind='s2-full-adaptation'), path)
    available_modes(fitted, opts)
    return fitted


def _direction_manifest(out, common, target_ids, expectations):
    fits = {tag:dict(fit_id=identity['fit_id'],
                     adaptation_sha256=digest(out/tag/'adaptation.json'),
                     predictions_sha256=digest(out/tag/'predictions.json'))
            for tag, identity in expectations.items()}
    return dict(common, version=1, kind='s2-full-direction', target_ids=target_ids, fits=fits)


@torch.no_grad()
def run_direction(run, config_path, setting, source, target, seed, workers):
    run = Path(run)
    plan = _registered(run, config_path, setting, source, seed)
    _enable_run(run, workers)
    if target == source or target not in plan['domains']:
        raise ValueError('expected a distinct registered target domain')
    evidence, opts, cp, gin = _source_models(run, config_path, plan, setting, source, seed)
    ids, cohorts, assignment, full_cfg = _cohorts(run, config_path, setting, target, cp['source_ids'])
    common = dict(evidence, target=target, version=1, adapt_orders=opts.adapt_orders,
                  inference_orders=opts.inference_orders, graph_bootstrap_samples=opts.bootstrap_samples,
                  dataset=cp['dataset'], split=plan['settings'][setting]['split'])
    out = direction_dir(run, setting, source, target, seed)
    out.mkdir(parents=True, exist_ok=True)
    expectations = {tag:dict(common, **cohort, fit_id=f'{setting}/s{source}-t{target}/seed-{seed}/{tag}')
                    for tag,cohort in cohorts.items()}
    with (out/'direction.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        final = out/'direction.json'
        if final.is_file():
            manifest = _direction_manifest(out, common, ids, expectations)
            if read_json(final) != manifest:
                raise ValueError('completed direction differs from the registered artifacts')
            for name in ('.adapt', '.predict'):
                warm_run.discard_parts(out/name)
            return manifest

        full_task = load_task(full_cfg['data'], roles=('A',), preprocessing=cp['preprocessing'],
                              checkpoint_source_ids=cp['source_ids'])
        graphs = {g.id:g for g in full_task.graphs['A']}
        if full_task.labels or set(graphs) != set(ids):
            raise ValueError('full target loader returned labels or a different target population')
        model = pipeline.make_model(cp['preprocessing'], opts)
        model.load_state_dict(cp['model'], strict=True)
        model.eval().requires_grad_(False)
        cache_key = dict(common, target_ids=ids, roles={tag:r['role_sha256'] for tag,r in cohorts.items()})
        trace_cache = out/'.adapt'
        incomplete = [tag for tag in cohorts if not (out/tag/'adaptation.json').exists()]
        if incomplete:
            warm_run.work_dir(trace_cache, dict(cache_key, phase='adapt'))
            needed = set().union(*(set(cohorts[tag]['ids']) for tag in incomplete))
            required = [gid for gid in ids if gid in needed]
            traced = full_workers.graph_work(full_workers.cache_graph, (model,opts,graphs,trace_cache), required, workers)
            if list(traced) != required:
                raise ValueError('adaptation trace cache missed a graph')

        fits, fit_sha = {}, {}
        for tag,identity in expectations.items():
            path = out/tag/'adaptation.json'
            fitted = _fit_file(path, identity, opts, model, graphs, trace_cache)
            fits[tag] = fitted
            fit_sha[tag] = digest(path)
        warm_run.discard_parts(trace_cache)

        parts = warm_run.work_dir(out/'.predict', dict(cache_key, phase='predict', adaptations=fit_sha))
        baseline = warmup.warmup_predict(gin, [graphs[gid] for gid in ids]).tolist()
        baseline = dict(zip(ids, baseline, strict=True))
        params = {tag:(fit['fit_id'], fit['fold'], full_workers.parameters(fit)) for tag,fit in fits.items()}
        state = model, opts, graphs, assignment, params, baseline, parts
        rows = {tag:{} for tag in fits}
        for gid, piece in zip(ids, full_workers.graph_work(full_workers.predict_graph, state, ids, workers), strict=True):
            if piece['id'] != gid or set(piece['records']) != {'full', f'fold-{assignment[gid]}'}:
                raise ValueError('prediction cache does not belong to this graph/fold')
            for tag, row in piece['records'].items():
                if row['fit_id'] != expectations[tag]['fit_id'] or row['id'] != gid:
                    raise ValueError('prediction uses another adaptation fit')
                rows[tag][gid] = row
        for tag,fit in fits.items():
            records = [rows[tag][gid] for gid in fit['prediction_ids']]
            if len(records) != len(rows[tag]):
                raise ValueError('prediction fold differs from the registered manifest')
            pred = dict(expectations[tag], kind='s2-full-predictions', mode_status=fit['mode_status'],
                        adaptation_sha256=fit_sha[tag], records=records, native_zero_checked=len(records),
                        native_zero_max_abs_logp_difference=max(r['native_zero_max_abs_logp_difference'] for r in records))
            warm_run.publish(out/tag/'predictions.json', pred)
        manifest = _direction_manifest(out, common, ids, expectations)
        write_json(final, manifest)
        warm_run.discard_parts(parts)
        return manifest
