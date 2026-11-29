"""Train one source GIN and joint CELA per dataset, then deploy on each unlabeled target."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import fcntl
from functools import partial
import math
import multiprocessing
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from cela import pipeline, warmup
from cela.artifacts import digest, read_json, write_json
from cela.data import load_task
from . import deploy, native_diagnostics, source, warm_protocol


NATIVE_MODES = native_diagnostics.MODES


def baseline_stage(opts, cfg):
    if opts.warmup_epochs:
        return 'warmup', opts
    return 'gin_ce', replace(opts, warmup_epochs=cfg['gin_ce_epochs'])


def joint_lineage(identity, opts, baseline, baseline_sha):
    if opts.warmup_epochs:
        return identity | dict(warmup_sha256=baseline_sha, initial_encoder_sha256=baseline['encoder_sha256'])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(opts.seed)
        model = pipeline.make_model(baseline['preprocessing'], opts)
    return identity | dict(initialization='random', initial_encoder_sha256=warmup.encoder_digest(model.encoder.state_dict()))


def check_fields(record, expected, name):
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(f'{name} differs from its registered inputs')


def publish(path, record):
    if path.exists():
        if read_json(path) != record:
            raise ValueError(f'existing {path} differs from the replay')
    else:
        write_json(path, record)


def source_identity(run, setting, roles):
    return dict(setting=setting, protocol_sha256=digest(run / 'protocol.json'),
                train_ids=list(map(str, roles['train'])), val_ids=list(map(str, roles['val'])))


def warm_history(ck, path, identity):
    return dict(**identity, source_sha256=digest(path), encoder_sha256=warmup.encoder_digest(ck['encoder']),
                best_epoch=ck['best_epoch'], epoch_count=len(ck['validation_ce']), validation_ce=ck['validation_ce'])


def load_warm(home, identity, cfg):
    path = home / 'source.pt'
    ck = torch.load(path, map_location='cpu', weights_only=True)
    _, baseline_opts = baseline_stage(pipeline.Settings(**cfg['settings']), cfg)
    settings = asdict(baseline_opts)
    expected = dict(**identity, version=1, kind='cela-source-warmup', dataset=cfg['data']['dataset'],
                    settings=settings, source_ids=identity['train_ids'] + identity['val_ids'])
    check_fields(ck, expected, path)
    history = warm_history(ck, path, identity)
    check_fields(history, dict(encoder_sha256=ck['encoder_sha256'], epoch_count=settings['warmup_epochs']), path)
    losses = ck['validation_ce']
    if not losses or not all(map(math.isfinite, losses)) or ck['best_epoch'] != 1 + losses.index(min(losses)):
        raise ValueError('warmup checkpoint did not select the best source validation epoch')
    if read_json(home / 'history.json') != history:
        raise ValueError('warmup checksum or history differs')
    return ck, history['source_sha256']


def train_sources(run, setting, cfg, workers):
    base = run / setting
    base.mkdir(parents=True, exist_ok=True)
    roles = read_json(cfg['data']['manifest'])['roles']
    identity = source_identity(run, setting, roles)
    opts = pipeline.Settings(**cfg['settings'])
    stage_name, baseline_opts = baseline_stage(opts, cfg)
    home, joint = base / stage_name, base / 'cela'
    with (base / 'train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        task = load_task(cfg['data'], roles=('train', 'val'))
        if not home.exists():
            print(f'{stage_name.upper()} {setting} epochs={baseline_opts.warmup_epochs}', flush=True)
            ck = warmup.train_warmup(task, baseline_opts)
            ck.update(identity, dataset=cfg['data']['dataset'])
            with TemporaryDirectory(dir=base, prefix='.warmup-') as tmp:
                stage = Path(tmp) / 'warmup'
                stage.mkdir()
                path = stage / 'source.pt'
                source.save(path, ck)
                write_json(stage / 'history.json', warm_history(ck, path, identity))
                stage.rename(home)
        warm, warm_sha = load_warm(home, identity, cfg)
        if warm['preprocessing'] != task.preprocessing:
            raise ValueError('warmup and current source preprocessing differ')
        identity = joint_lineage(identity, opts, warm, warm_sha)
        weights, history = joint / 'source.pt', joint / 'history.json'
        if not weights.exists():
            if history.exists():
                raise ValueError('CELA history exists without its source checkpoint')
            source.train(cfg, joint, 'cela', None, workers, identity,
                         warmup_checkpoint=warm if opts.warmup_epochs else None)
        # A crash can leave the final selected weights published just before history.json.
        ck = torch.load(weights, map_location='cpu', weights_only=True)
        latest = torch.load(joint / 'latest.pt', map_location='cpu', weights_only=True)
        check_fields(latest, dict(epoch=opts.epochs, identity=identity), 'joint optimizer checkpoint')
        records = latest['history']
        losses = [r['ce'] for r in records]
        if ([r['epoch'] for r in records] != list(range(1, opts.epochs + 1)) or not all(map(math.isfinite, losses))
                or latest['best_epoch'] != 1 + losses.index(min(losses))):
            raise ValueError('incomplete joint validation history')
        check_fields(ck, dict(**identity, kind='cela-source', version=1, dataset=cfg['data']['dataset'],
                     settings=asdict(opts), source_ids=warm['source_ids'], preprocessing=warm['preprocessing'],
                     best_epoch=latest['best_epoch'], validation_ce=losses), 'joint source')
        if (set(ck['model']) != set(latest['best'])
                or any(not torch.equal(v, latest['best'][k]) for k, v in ck['model'].items())):
            raise ValueError('joint source weights differ from the selected validation epoch')
        publish(history, dict(**identity, source_sha256=digest(weights), history=records, best_epoch=ck['best_epoch']))


def work_dir(path, identity):
    # Completed graph parts are atomic. Bind the directory before writing the first part.
    path.mkdir(exist_ok=True)
    marker = path / 'identity.json'
    if not marker.exists() and any(p for p in path.iterdir() if not p.name.startswith('.cela-')):
        raise ValueError(f'unregistered partial work at {path}')
    publish(marker, identity)
    return path


def discard_parts(path):
    # Retire the complete cache atomically so an interruption while unlinking
    # thousands of A traces cannot leave a live cache without its identity.
    retired = path.with_name(path.name + '-done')
    if retired.exists():
        shutil.rmtree(retired)
    if path.exists():
        path.rename(retired)
        shutil.rmtree(retired)


def adaptation(out, cfg, weights, expected, workers):
    path, scratch = out / 'adaptation.json', out / '.fit'
    if not path.exists():
        work_dir(scratch, expected)
        staged = scratch / 'adaptation.json'
        try:
            fit = read_json(staged) if staged.exists() else deploy.adapt(cfg, weights, scratch, workers)
        finally:
            deploy._state = None
        check_fields(fit, dict(kind='cela-adaptation', version=1, source_sha256=expected['source_sha256'],
                               ids=expected['ids']), staged)
        if expected['version'] == 2:
            native_diagnostics.available_modes(fit, pipeline.Settings(**cfg['settings']))
        write_json(path, dict(fit, **expected))
    fitted = read_json(path)
    check_fields(fitted, expected, path)
    if expected['version'] == 2:
        native_diagnostics.available_modes(fitted, pipeline.Settings(**cfg['settings']))
    elif set(fitted['modes']) != set(NATIVE_MODES):
        raise ValueError('incomplete native adaptation modes')
    if scratch.exists():
        work_dir(scratch, expected)
    discard_parts(scratch)
    return fitted


@torch.no_grad()
def predict(run, setting, target, cfg, workers):
    base = run / setting
    out = base / f'M{target}'
    out.mkdir(parents=True, exist_ok=True)
    roles = read_json(cfg['data']['manifest'])['roles']
    identity = source_identity(run, setting, roles)
    weights = base / 'cela' / 'source.pt'
    cp, model, opts = pipeline.source_model(weights, cfg)
    strict = opts.warmup_epochs == 0
    stage_name, _ = baseline_stage(opts, cfg)
    warm, warm_sha = load_warm(base / stage_name, identity, cfg)
    sources = dict(gin_ce=warm_sha, cela=digest(weights))
    lineage = joint_lineage(identity, opts, warm, warm_sha)
    check_fields(cp, dict(**lineage, source_ids=warm['source_ids'], preprocessing=warm['preprocessing']), weights)
    check_fields(read_json(base / 'cela/history.json'), dict(**lineage, source_sha256=sources['cela']),
                 'joint source history')
    common = dict(setting=setting, target=target, role_sha256=digest(cfg['data']['manifest']),
                  protocol_sha256=identity['protocol_sha256'])
    with (out / 'deploy.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        expected = dict(**common, kind='cela-adaptation', version=2 if strict else 1,
                        source_sha256=sources['cela'], ids=list(map(str, roles['A'])))
        if strict:
            expected['graph_bootstrap_samples'] = opts.bootstrap_samples
        fitted = adaptation(out, cfg, weights, expected, workers)
        graphs = load_task(cfg['data'], roles=('H',), preprocessing=cp['preprocessing']).graphs['H']
        ids = [g.id for g in graphs]
        if ids != list(map(str, roles['H'])) or set(ids).intersection(fitted['ids'] + cp['source_ids']):
            raise ValueError('incompatible held-out graph roles')
        header = dict(**common, kind='warm-gin-cela-predictions', version=1, sources=sources,
                      adaptation_sha256=digest(out / 'adaptation.json'), class_values=cp['preprocessing']['class_values'])
        if strict:
            header.update(kind='strict-gin-cela-predictions', version=2, inference_orders=opts.inference_orders,
                          mode_status=fitted['diagnostics']['mode_status'])
        path = out / 'predictions.json'
        if path.exists():
            check_fields(read_json(path), header, path)
        cache = work_dir(out / '.predict', dict(**header, ids=ids))
        parameters = {
            name: (torch.tensor(m['eta'], dtype=torch.float64), torch.tensor(m['components'], dtype=torch.long),
                   torch.tensor(m['nu'], dtype=torch.float64)) for name, m in fitted['modes'].items()
        }
        # Evaluate the direct posterior on exactly the same H permutations, bypassing all fitted A parameters.
        parameters['native_direct'] = (None, None, 0.)
        baseline = warmup.warmup_predict(warm, graphs)
        records = []
        max_difference = 0.
        deploy._state = model, opts, parameters, graphs, cache
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
                worker = partial(deploy.graph_predict, sensitivity=strict)
                for gid, (actual, values), gin in zip(ids, pool.map(worker, range(len(ids))),
                                                      baseline, strict=True):
                    if actual != gid or values.keys() != parameters.keys():
                        raise ValueError('incomplete or reordered H graph predictions')
                    sensitivity = {}
                    if strict:
                        sensitivity = {key: {name: values[name][key] for name in fitted['modes']}
                                       for key in native_diagnostics.SENSITIVITIES}
                        native_diagnostics.validate_sensitivity(sensitivity, fitted['modes'], len(header['class_values']))
                        values = {name: result['log_probability'] for name, result in values.items()}
                    direct = torch.tensor(values.pop('native_direct'), dtype=torch.float64)
                    zero = torch.tensor(values['zero'], dtype=torch.float64)
                    if not torch.allclose(direct, zero, rtol=0, atol=1e-10):
                        raise ArithmeticError(f'native zero differs from the direct source posterior for {gid}')
                    max_difference = max(max_difference, float((direct - zero).abs().max()))
                    logp = dict(gin_ce=gin.tolist(), **values)
                    rows = torch.tensor(list(logp.values()), dtype=torch.float64)
                    if (rows.shape != (1 + len(fitted['modes']), len(header['class_values']))
                            or not rows.isfinite().all() or rows.logsumexp(1).abs().max() > 1e-8):
                        raise ArithmeticError(f'invalid H log probabilities for {gid}')
                    decisions = dict(zip(logp, rows.argmax(1).tolist(), strict=True))
                    records.append(dict(id=gid, log_probability=logp, decisions=decisions, **sensitivity))
        finally:
            deploy._state = None
        publish(path, dict(**header, records=records, native_zero_checked=len(ids),
                           native_zero_max_abs_logp_difference=max_difference))
        discard_parts(cache)
        print(f'PREDICT {setting} M{target} H={len(records)} native_zero_max_diff={max_difference}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('train', 'deploy'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--setting', required=True)
    parser.add_argument('--target', type=int)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run = args.run.resolve()
    plan = warm_protocol.current(run, args.config.resolve())
    if (run / 'FROZEN.json').exists():
        raise ValueError('run is frozen')
    training = args.phase == 'train'
    target = plan['targets'][0] if training and args.target is None else args.target
    if args.setting not in plan['datasets'] or target not in plan['targets'] or args.workers < 1:
        parser.error('expected registered setting, target and positive workers')
    cfg = warm_protocol.task_config(run, plan, args.setting, target, source_labels=training)
    if training:
        train_sources(run, args.setting, cfg, args.workers)
    else:
        predict(run, args.setting, target, cfg, args.workers)


if __name__ == '__main__':
    main()
