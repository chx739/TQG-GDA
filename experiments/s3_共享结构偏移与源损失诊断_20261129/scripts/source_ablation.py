"""Replay the registered P1 source experiment with the generative loss weight set to zero."""
import argparse
from hashlib import sha256
from itertools import combinations
import math
import os
from pathlib import Path

if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[variable] = '1'

import numpy as np
import torch

from cela import pipeline
from cela.artifacts import digest, read_json
from cela.data import load_task
from cela.metrics import metrics
from cela.warmup import encoder_digest
from experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts import inputs, neural, protocol, units
from legacy.s2_20261126.scripts import source as trainer
from legacy.s2_20261126.scripts.warm_run import publish


EXPERIMENT = Path(__file__).resolve().parents[1]
PLAN = EXPERIMENT / 'configs/plan.json'
OUTPUT = EXPERIMENT / 'results/dev-001/source'
SEED = 3405
# These two entries of P1-001's global freeze authenticate just the source units.
# No target rosters, evaluation sidecars, predictions, or score files are inputs.
SOURCE_SHA256 = {
    'mutagenicity_node': '95b19bb044e2b584def9325cce5b7e3509b57b0c6c7d5cc4f7a2f3b4721830b9',
    'mutagenicity_edge': '23a73622c99a032f41e8930129dba0a60cc060d5eb6f5c8b376dc01096a5baac',
}


def _paired(candidate, reference, labels, ids):
    left = candidate.argmax(1) == labels
    right = reference.argmax(1) == labels
    corrected = [ids[i] for i in np.flatnonzero(left & ~right)]
    harmed = [ids[i] for i in np.flatnonzero(right & ~left)]
    return dict(corrected=len(corrected), harmed=len(harmed), net=len(corrected) - len(harmed),
                corrected_ids=corrected, harmed_ids=harmed)


def _measure(logp, labels):
    z = logp.numpy()
    return metrics(np.exp(z), labels, log_probabilities=z)


def _check_archived_validation(scores, archived, cp):
    for key in ('accuracy', 'balanced_accuracy', 'auroc', 'nll'):
        if not math.isclose(scores[key], archived[key], rel_tol=0, abs_tol=1e-10):
            raise ValueError(f'P1 validation replay differs from the frozen {key}')
    if not math.isclose(scores['nll'], min(cp['validation_ce']), rel_tol=0, abs_tol=1e-10):
        raise ValueError('Replay NLL differs from selected checkpoint validation CE')


def _initial_model_sha(pre, opts):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(opts.seed)
        return encoder_digest(pipeline.make_model(pre, opts).state_dict())


def _run_unit(s2_run, s2_plan, out, setting, workers, *, source_sha, s3_plan_sha):
    """Run one source unit. The public CLI fixes the run, arm, seed and output."""
    if setting not in SOURCE_SHA256 or type(workers) is not int or workers < 1:
        raise ValueError('Expected a registered P1 setting and positive worker count')
    if out.resolve().is_relative_to(s2_run.resolve()):
        raise ValueError('A source ablation output cannot reside in the S2 run')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frozen = units.source_dir(s2_run, setting, SEED)
    if digest(frozen / 'SOURCE.json') != source_sha:
        raise ValueError('Frozen source unit checksum differs')
    # verified_source authenticates config, protocol, input receipt, manifest and all
    # selected source models before the source-specific label capability is used.
    _, identity, _ = units.verified_source(s2_run, s2_plan, setting, SEED)
    cfg = inputs.source(s2_run, s2_plan, setting, SEED, labels=True)
    original, frozen_model, _, meanmax = neural.load_neural(cfg, frozen, identity)
    original_opts = pipeline.Settings(**cfg['settings'])
    if (original_opts.joint_weight, original_opts.source_orders, original_opts.inference_orders,
            original_opts.seed) != (1., 1, 8, SEED):
        raise ValueError('Expected registered joint loss and P1 train/validation orders')
    ablated_cfg = dict(cfg, settings=dict(cfg['settings'], joint_weight=0.))
    opts, common, ids = neural._source_config(ablated_cfg, identity)
    pre = original['preprocessing']
    initial_model_sha = _initial_model_sha(pre, opts)
    lineage = dict(neural._cela_lineage(common, pre, opts), s2_source_sha256=source_sha,
                   initial_model_sha256=initial_model_sha, s3_plan_sha256=s3_plan_sha,
                   s3_runner_sha256=digest(Path(__file__)))
    if (lineage['initial_encoder_sha256'] != original['initial_encoder_sha256']
            or initial_model_sha != _initial_model_sha(pre, original_opts)):
        raise ValueError('Registered random initialization differs across source arms')
    manifest = Path(cfg['data']['manifest'])
    archived = read_json(frozen / 'validation.json')
    task = load_task(cfg['data'], roles=('val',), preprocessing=pre)
    graphs, labels = task.graphs['val'], task.labels['val'].numpy()
    val_ids = [graph.id for graph in graphs]
    if val_ids != archived['ids'] or val_ids != identity['val_ids']:
        raise ValueError('Source validation IDs differ from the frozen roster')

    with protocol.lock(out / 'train.lock'):
        run_identity = dict(setting=setting, seed=SEED, source=1, s2_source_sha256=source_sha,
                            s3_plan_sha256=s3_plan_sha, s3_runner_sha256=lineage['s3_runner_sha256'],
                            initialization_sha256=initial_model_sha, initial_encoder_sha256=lineage['initial_encoder_sha256'],
                            source_manifest_sha256=digest(manifest), source_identity=identity,
                            settings=cfg['settings'], ablated_settings=ablated_cfg['settings'])
        publish(out / 'identity.json', run_identity)
        # Recompute both controls in validation order and check against the S2
        # source results before starting the long source-only optimization.
        scores = {'cela_lambda1': neural.predict_cela_validation(frozen_model, graphs, original_opts, workers),
                  'gine_meanmax': neural.predict_gine(meanmax, graphs)}
        methods = {key: _measure(z, labels) for key, z in scores.items()}
        _check_archived_validation(methods['cela_lambda1'], archived['methods']['zero']['overall'], original)
        _check_archived_validation(methods['gine_meanmax'], archived['methods']['gine_meanmax']['overall'], meanmax)

        home = out / 'cela'
        if not (home / 'source.pt').exists():
            try:
                trainer.train(ablated_cfg, home, 'cela', None, workers, lineage)
            finally:
                trainer._worker_state = None
        cp = neural._verified(home, opts, opts.epochs, cfg['data']['dataset'], ids, lineage, recover=True)
        if cp['preprocessing'] != pre:
            raise ValueError('Ablated preprocessing differs from frozen source')
        ref_shuffle = torch.load(frozen / 'cela/latest.pt', map_location='cpu', weights_only=True)['shuffle']
        new_shuffle = torch.load(home / 'latest.pt', map_location='cpu', weights_only=True)['shuffle']
        if not torch.equal(new_shuffle, ref_shuffle):
            raise ValueError('Source graph shuffle stream differs from frozen source')
        model = pipeline.make_model(pre, opts)
        model.load_state_dict(cp['model'], strict=True)
        scores['cela_lambda0'] = neural.predict_cela_validation(model.eval().requires_grad_(False), graphs, opts, workers)
        methods['cela_lambda0'] = _measure(scores['cela_lambda0'], labels)
        if not math.isclose(methods['cela_lambda0']['nll'], min(cp['validation_ce']), rel_tol=0, abs_tol=1e-10):
            raise ValueError('Ablated validation NLL differs from selected checkpoint CE')

        sources = {'cela_lambda0': (home, cp), 'cela_lambda1': (frozen / 'cela', original),
                   'gine_meanmax': (frozen / 'gine_meanmax', meanmax)}
        paired = []
        for left, right in combinations(sources, 2):
            paired.append(dict(candidate=left, reference=right,
                               **_paired(scores[left].numpy(), scores[right].numpy(), labels, val_ids)))
        receipt = dict(
            kind='s3-p1-source-validation', setting=setting, seed=SEED, role='source_validation',
            class_values=pre['class_values'], ids=val_ids, training_ids=identity['train_ids'],
            identity_sha256=digest(out / 'identity.json'), source_sha256=source_sha,
            epoch_shuffle_sha256=sha256(new_shuffle.numpy().tobytes()).hexdigest(),
            train_orders=dict(phase='train/{zero_based_epoch}', count=opts.source_orders),
            validation_orders=dict(phase='validation', count=opts.inference_orders),
            order_sha256=[sha256(torch.stack(list(pipeline.orders(g, SEED, 'validation', opts.inference_orders)))
                                 .numpy().astype('<i8', copy=False).tobytes()).hexdigest() for g in graphs],
            checkpoints={key: dict(sha256=digest(path / 'source.pt'), best_epoch=selected['best_epoch'],
                                   validation_ce=min(selected['validation_ce'])) for key, (path, selected) in sources.items()},
            methods=methods, paired=paired, log_probability={key: z.tolist() for key, z in scores.items()})
        publish(out / 'validation.json', receipt)
        return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setting', choices=tuple(SOURCE_SHA256), required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args(argv)
    plan = read_json(PLAN)['source_ablation']
    if (plan['seed'] != SEED or plan['joint_weight'] != 0. or set(plan['settings']) != set(SOURCE_SHA256)):
        raise ValueError('S3 plan differs from the registered seed, settings or loss weight')
    s2_plan = protocol.registration(protocol.FORMAL, create=False)
    out = OUTPUT / args.setting
    _run_unit(protocol.FORMAL, s2_plan, out, args.setting, args.workers,
              source_sha=SOURCE_SHA256[args.setting], s3_plan_sha=digest(PLAN))
    print(out / 'validation.json', flush=True)


if __name__ == '__main__':
    main()
