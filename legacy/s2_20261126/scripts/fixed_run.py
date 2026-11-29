"""Train independent source models in this run, fit on fixed A, then predict fixed H."""
from dataclasses import replace
import fcntl
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from cela import pipeline, warmup
from cela.artifacts import digest, read_json, write_json
from cela.data import load_task
from cela.model import shifted_prior_logits
from . import fixed_inputs, fixed_protocol, full_run, full_workers
from . import native_diagnostics, source as trainer, warm_run, warm_score
from .full_run import available_modes, direction_dir, source_dir


SOURCE_FILES = ('gin_ce/source.pt', 'gin_ce/history.json', 'cela/latest.pt', 'cela/source.pt', 'cela/history.json')


def _registered(run, config, setting, source, seed):
    plan = fixed_protocol.check(run, config)
    if setting not in plan['settings'] or source not in plan['domains'] or seed not in plan['seeds']:
        raise ValueError('unregistered fixed source setting, domain or seed')
    return plan


def _source_inputs(run, config, plan, setting, source, seed, *, labels):
    cfg = fixed_inputs.source_config(run, config, setting, source, seed, source_labels=labels)
    cfg = dict(cfg, gin_ce_epochs=plan['gin_ce_epochs'])
    opts = pipeline.Settings(**cfg['settings'])
    if (opts.warmup_epochs or opts.backbone != 'pyg_gin' or opts.epochs != cfg['gin_ce_epochs']
            or not opts.calibrate_prior or opts.bootstrap_samples < 1):
        raise ValueError('fixed S2 requires budget-matched independent strict CELA and GIN-CE')
    manifest = Path(cfg['data']['manifest'])
    roles = read_json(manifest)['roles']
    train, val = (list(map(str, roles[r])) for r in ('train', 'val'))
    if set(roles) != {'train', 'val'} or not train or not val or len(train+val) != len(set(train+val)):
        raise ValueError('invalid fixed source roles')
    identity = dict(setting=setting, source=source, seed=seed, protocol_sha256=digest(run/'protocol.json'),
                    config_sha256=digest(config), inputs_sha256=digest(run/'inputs/inputs.json'),
                    source_manifest_sha256=digest(manifest), train_ids=train, val_ids=val)
    return cfg, identity


def _pair(base, cfg, identity, *, recover=False):
    gin, gin_sha = warm_run.load_warm(base/'gin_ce', identity, cfg)
    opts = pipeline.Settings(**cfg['settings'])
    joint_id = warm_run.joint_lineage(identity, opts, gin, gin_sha)
    cp, cela_sha = full_run._joint_evidence(base, joint_id, cfg, gin, recover=recover)
    manifest = read_json(cfg['data']['manifest'])
    pre = cp['preprocessing']
    if pre['fit_ids'] != manifest['roles']['train'] or pre['class_values'] != manifest['class_values']:
        raise ValueError('checkpoint preprocessing differs from the registered source')
    files = {'gin_ce/source.pt': gin_sha, 'cela/source.pt': cela_sha}
    files.update({name: digest(base/name) for name in SOURCE_FILES if name not in files})
    return files, opts, cp, gin


def _lineage(identity, files):
    return dict(version=1, kind='s2-fixed-source-lineage', origin='trained', identity=identity, files=files)


def _source_models(base, cfg, identity):
    files, opts, cp, gin = _pair(base, cfg, identity)
    if read_json(base/'lineage.json') != _lineage(identity, files):
        raise ValueError('source lineage differs from checkpoint files or registered inputs')
    evidence = dict(identity, class_values=cp['preprocessing']['class_values'],
                    sources={m: files[f'{m}/source.pt'] for m in ('gin_ce', 'cela')},
                    history_sha256={m: files[f'{m}/history.json'] for m in ('gin_ce', 'cela')},
                    lineage_sha256=digest(base/'lineage.json'))
    return evidence, opts, cp, gin


def verify_source(run, config, setting, source, seed):
    """Verify both selected models and their local training histories without reading labels."""
    run = Path(run)
    plan = _registered(run, config, setting, source, seed)
    cfg, identity = _source_inputs(run, config, plan, setting, source, seed, labels=False)
    return _source_models(source_dir(run, setting, source, seed), cfg, identity)[0]


def _train_pair(base, cfg, identity, workers):
    # Keep epoch checkpoints across interruption; publish only the verified pair.
    stage = base.with_name(f'.{base.name}.training')
    stage.mkdir(exist_ok=True)
    opts = pipeline.Settings(**cfg['settings'])
    home = stage/'gin_ce'
    if not home.exists():
        task = load_task(cfg['data'], roles=('train', 'val'))
        baseline = warmup.train_warmup(task, replace(opts, warmup_epochs=cfg['gin_ce_epochs']))
        baseline.update(identity, dataset=cfg['data']['dataset'])
        with TemporaryDirectory(dir=stage, prefix='.gin-') as tmp:
            staged = Path(tmp)/'gin_ce'
            staged.mkdir()
            trainer.save(staged/'source.pt', baseline)
            write_json(staged/'history.json', warm_run.warm_history(baseline, staged/'source.pt', identity))
            staged.rename(home)
    baseline, gin_sha = warm_run.load_warm(home, identity, cfg)
    joint_id = warm_run.joint_lineage(identity, opts, baseline, gin_sha)
    joint = stage/'cela'
    if not (joint/'source.pt').exists():
        if (joint/'history.json').exists():
            raise ValueError('joint history exists without selected weights')
        try:
            trainer.train(cfg, joint, 'cela', None, workers, joint_id)
        finally:
            trainer._worker_state = None
    files, _, _, _ = _pair(stage, cfg, identity, recover=True)
    warm_run.publish(stage/'lineage.json', _lineage(identity, files))
    _source_models(stage, cfg, identity)
    stage.rename(base)


def train_source(run, config, setting, source, seed, workers):
    run = Path(run)
    plan = _registered(run, config, setting, source, seed)
    full_run._enable_run(run, workers)
    base = source_dir(run, setting, source, seed)
    base.parent.mkdir(exist_ok=True, parents=True)
    with base.with_name(f'.{base.name}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cfg, identity = _source_inputs(run, config, plan, setting, source, seed, labels=not base.exists())
        if not base.exists():
            _train_pair(base, cfg, identity, workers)
        return _source_models(base, cfg, identity)[0]


def _load_role(cfg, role, cp, ids):
    task = load_task(cfg['data'], roles=(role,), preprocessing=cp['preprocessing'],
                     checkpoint_source_ids=cp['source_ids'])
    if task.labels or set(task.graphs) != {role} or [g.id for g in task.graphs[role]] != ids:
        raise ValueError(f'target loader returned labels or unexpected {role} inputs')
    return {g.id: g for g in task.graphs[role]}


def _adapt(out, identity, target_cfg, cp, model, opts, workers):
    path = out/'adaptation.json'
    scratch = out/'.adapt'
    expected = dict(identity, kind='s2-fixed-adaptation')
    if not path.exists():
        if (out/'adaptation-freeze.json').exists():
            raise ValueError('frozen adaptation is missing')
        ids = identity['ids']
        graphs = _load_role(target_cfg, 'A', cp, ids)
        cache = warm_run.work_dir(scratch, expected)
        traced = full_workers.graph_work(full_workers.cache_graph, (model, opts, graphs, cache), ids, workers)
        if list(traced) != ids:
            raise ValueError('incomplete A trace cache')
        classes = len(identity['class_values'])
        modes, diag = full_run._fit_parameters(lambda: full_workers.replay(cache, ids, opts), opts, classes)
        priors = torch.stack([model.prior_logits(graphs[gid]).double() for gid in ids])
        estimates = {name: dict(eta=eta.tolist(), components=group.tolist(), nu=nu.tolist(),
                                class_prior=shifted_prior_logits(priors, nu).softmax(1).mean(0).tolist())
                     for name, (eta, group, nu) in modes.items()}
        fit = dict(expected, diagnostics=diag, modes=estimates, mode_status=diag['mode_status'])
        available_modes(fit, opts)
        write_json(path, fit)
    fit = read_json(path)
    warm_run.check_fields(fit, expected, path)
    available_modes(fit, opts)
    fit_sha = digest(path)
    seal = dict(kind='s2-fixed-fit-freeze', version=1, fit_id=identity['fit_id'],
                role_sha256=identity['role_sha256'], adaptation_sha256=fit_sha)
    warm_run.publish(out/'adaptation-freeze.json', seal)
    warm_run.discard_parts(scratch)
    return fit, fit_sha


@torch.no_grad()
def _predict_graph(gid):
    model, opts, graphs, fit_id, params, gin, cache = full_workers._state
    path = cache/f'{gid}.json'
    if path.exists():
        return read_json(path)
    g = graphs[gid]
    orders = list(pipeline.orders(g, opts.seed, 'predict', opts.inference_orders))
    orders_sha = sha256(torch.stack(orders).numpy().astype('<i8', copy=False).tobytes()).hexdigest()
    traces = [model.trace(g, order) for order in orders]
    direct = pipeline.ensemble(traces, None, None, 0.)[0]
    logp = {'gin_ce': gin[gid]}
    sensitivity = {key: {} for key in native_diagnostics.SENSITIVITIES}
    for name, args in params.items():
        uniform, weighted, sd = pipeline.ensemble(traces, *args)
        logp[name] = uniform.tolist()
        for key, value in zip(sensitivity, (sd, weighted, weighted.exp()), strict=True):
            sensitivity[key][name] = value.tolist()
    delta = float((direct - torch.tensor(logp['zero'], dtype=torch.float64)).abs().max())
    decisions = {k: int(torch.tensor(row, dtype=torch.float64).argmax()) for k, row in logp.items()}
    row = dict(id=gid, fit_id=fit_id, order_sha256=orders_sha, decisions=decisions, log_probability=logp,
               native_zero_max_abs_logp_difference=delta, **sensitivity)
    write_json(path, row)
    return row


@torch.no_grad()
def run_direction(run, config, setting, source, target, seed, workers):
    run = Path(run)
    plan = _registered(run, config, setting, source, seed)
    full_run._enable_run(run, workers)
    if target == source or target not in plan['domains']:
        raise ValueError('expected a distinct registered target')
    cfg, source_id = _source_inputs(run, config, plan, setting, source, seed, labels=False)
    evidence, opts, cp, gin = _source_models(source_dir(run, setting, source, seed), cfg, source_id)
    target_cfg = fixed_inputs.target_config(run, config, setting, target)
    path = Path(target_cfg['data']['manifest'])
    roles = read_json(path)['roles']
    adapt, held = (list(map(str, roles[r])) for r in ('A', 'H'))
    if (set(roles) != {'A', 'H'} or not adapt or not held or len(set(adapt + held)) != len(adapt + held)
            or set(cp['source_ids']).intersection(adapt + held)):
        raise ValueError('empty, overlapping or repeated source, A or H IDs')
    identity = dict(evidence, target=target, version=1, dataset=cp['dataset'], split=plan['settings'][setting]['split'],
                    adapt_orders=opts.adapt_orders, inference_orders=opts.inference_orders,
                    graph_bootstrap_samples=opts.bootstrap_samples, protocol='fixed_heldout', role_sha256=digest(path),
                    fit_id=f'{setting}/s{source}-t{target}/seed-{seed}/fixed', ids=adapt, prediction_ids=held)
    out = direction_dir(run, setting, source, target, seed)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'direction.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        final = out/'direction.json'
        if any((out/name).exists() for name in ('.predict', 'predictions.json', 'direction.json')):
            if not (out/'adaptation.json').exists() or not (out/'adaptation-freeze.json').exists():
                raise ValueError('H stage requires the original frozen A fit')
        model = pipeline.make_model(cp['preprocessing'], opts)
        model.load_state_dict(cp['model'], strict=True)
        model.eval().requires_grad_(False)
        fit, fit_sha = _adapt(out, identity, target_cfg, cp, model, opts, workers)
        pred_path = out/'predictions.json'
        if not final.exists():
            graphs = _load_role(target_cfg, 'H', cp, held)
            expected = dict(identity, kind='s2-fixed-predictions', mode_status=fit['mode_status'],
                            adaptation_sha256=fit_sha)
            parts = warm_run.work_dir(out/'.predict', expected)
            baseline = warmup.warmup_predict(gin, list(graphs.values()))
            params = full_workers.parameters(fit)
            state = model, opts, graphs, fit['fit_id'], params, dict(zip(held, baseline.tolist(), strict=True)), parts
            rows = list(full_workers.graph_work(_predict_graph, state, held, workers))
            errors = []
            for gid, row in zip(held, rows, strict=True):
                warm_run.check_fields(row, dict(id=gid, fit_id=fit['fit_id']), 'H record')
                delta = row['native_zero_max_abs_logp_difference']
                if not 0 <= delta <= 1e-10:
                    raise ValueError('direct and zero-tilt posteriors differ')
                errors.append(delta)
                native_diagnostics.validate_sensitivity(row, params, len(cp['preprocessing']['class_values']))
            pred = dict(expected, records=rows, native_zero_checked=len(rows),
                        native_zero_max_abs_logp_difference=max(errors))
            warm_score.predictions(pred, held, tuple(params))
            warm_run.publish(pred_path, pred)
        receipt = dict(identity, kind='s2-fixed-direction', adaptation_sha256=fit_sha,
                       predictions_sha256=digest(pred_path))
        warm_run.publish(final, receipt)
        warm_run.discard_parts(out/'.predict')
        return receipt
