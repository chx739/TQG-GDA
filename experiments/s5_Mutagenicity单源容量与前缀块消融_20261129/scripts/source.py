"""Train and evaluate one S5 model on the fixed node-partition P1 source split."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
from statistics import median

import numpy as np
import torch

from cela import pipeline
from cela.artifacts import digest, read_json
from cela.data import load_task
from cela.metrics import metrics
from cela.warmup import SourceClassifier, encoder_digest
from experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts import inputs, neural, protocol as s2, units
from experiments.s3_共享结构偏移与源损失诊断_20261129.scripts.source_ablation import SOURCE_SHA256, _initial_model_sha
from experiments.s4a_Mutagenicity单源P1损失权重五种子复验_20261129.scripts import source as s4a
from legacy.s2_20261126.scripts import full_workers, source as trainer
from legacy.s2_20261126.scripts.warm_run import publish


SETTING = 'mutagenicity_node'
SEED = 3405
EXPERIMENT = Path(__file__).resolve().parents[1]
WEIGHTS = {'01': 0.1, '03': 0.3, '05': 0.5, '1': 1.0}
CELA_MODELS = {f'h128_b{b}_l{code}': (b, weight)
               for b in (2, 4) for code, weight in WEIGHTS.items()}
MODELS = ('gine128', *CELA_MODELS)


def _reference():
    """Authenticate the S2 source before requesting its train/val label capability."""
    frozen = units.source_dir(s2.FORMAL, SETTING, SEED)
    source_sha = SOURCE_SHA256[SETTING]
    if digest(frozen / 'SOURCE.json') != source_sha:
        raise ValueError('S2 P1 source seal differs')
    plan = read_json(s2.FORMAL / 'config.json')
    _, identity, _ = units.verified_source(s2.FORMAL, plan, SETTING, SEED)
    train_ids, val_ids = identity['train_ids'], identity['val_ids']
    if (identity['class_values'] != [0, 1] or (len(train_ids), len(val_ids)) != (867, 217)
            or len(set(train_ids + val_ids)) != 1084):
        raise ValueError('Expected the authenticated 867/217 P1 roster and raw classes [0, 1]')
    cfg = inputs.source(s2.FORMAL, plan, SETTING, SEED, labels=True)
    return cfg, identity, frozen, source_sha


def _load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def _train(out, key, cfg, identity, frozen, source_sha, registration_sha, workers):
    method = 'gine_meanmax' if key == 'gine128' else 'cela'
    home = out / method
    original = _load(frozen / method / 'source.pt')
    s2_opts = pipeline.Settings(**cfg['settings'])
    if (original['source_identity'] != identity or original['settings'] != vars(s2_opts)
            or (s2_opts.seed, s2_opts.hidden, s2_opts.blocks, s2_opts.joint_weight) != (SEED, 64, 4, 1.)):
        raise ValueError('Unexpected S2 source checkpoint or settings')
    # S5 deploys only the structural fit and does not bootstrap A. These flags
    # are saved with the model and play no part in either source optimizer.
    changed = {'hidden': 128, 'calibrate_prior': False, 'bootstrap_samples': 0}
    if key in CELA_MODELS:
        changed['blocks'], changed['joint_weight'] = CELA_MODELS[key]
    cfg = dict(cfg, settings=dict(cfg['settings'], **changed))
    opts, common, ids = neural._source_config(cfg, identity)
    pre = original['preprocessing']
    if (list(map(str, pre['fit_ids'])) != identity['train_ids'] or not pre['typed_edges']
            or pre['class_values'] != identity['class_values']
            or ids != identity['train_ids'] + identity['val_ids']):
        raise ValueError('Unexpected S2 preprocessing or training/validation ID sequence')
    common.update(s2_source_sha256=source_sha, s5_registration_sha256=registration_sha, s5_model=key,
                  training_workers=workers if method == 'cela' else 1)
    if method == 'cela':
        epochs = opts.epochs
        lineage = dict(neural._cela_lineage(common, pre, opts), initial_model_sha256=_initial_model_sha(pre, opts))
        if not (home / 'source.pt').exists():
            try:
                trainer.train(cfg, home, method, None, workers, lineage)
            finally:
                trainer._worker_state = None
    else:
        epochs = cfg['gin_ce_epochs']
        readout = neural.READOUTS[method]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(opts.seed)
            initial = SourceClassifier(pre, opts.hidden, opts.backbone, readout)
            lineage = dict(common, method=method, readout=readout, initialization='random',
                           initial_model_sha256=encoder_digest(initial.state_dict()),
                           initial_encoder_sha256=encoder_digest(initial.encoder.state_dict()))
        if not (home / 'source.pt').exists():
            train = load_task(cfg['data'], roles=('train', 'val'))
            if train.preprocessing != pre:
                raise ValueError('GINE preprocessing differs from S2')
            neural._train_gine(home, opts, epochs, train, method, lineage)
    cp = neural._verified(home, opts, epochs, cfg['data']['dataset'], ids, lineage, recover=True)
    if cp['preprocessing'] != pre or not torch.equal(_load(home / 'latest.pt')['shuffle'],
                                                      _load(frozen / method / 'latest.pt')['shuffle']):
        raise ValueError('Preprocessing or final training shuffle state differs from S2')
    return home, cp, opts


@torch.no_grad()
def _validation_graph(index):
    model, opts, graphs, labels = full_workers._state
    graph = graphs[index]
    orders = list(pipeline.orders(graph, opts.seed, 'validation', opts.inference_orders))
    traces = [model.trace(graph, order) for order in orders]
    logp = pipeline.ensemble(traces, None, None, 0.)[0]
    edge_sums, token_sums, multi_steps = [], [], []
    for trace in traces:
        edge, token = s4a.step_losses(trace, int(labels[index]))
        selected_groups = trace.log_w[torch.arange(len(trace.true_k)), trace.true_k]
        multi_steps.append(int((selected_groups.isfinite().sum(1) >= 2).sum()))
        edge_sums.append(float(edge.sum()))
        token_sums.append(float(token.sum()))
    return dict(id=graph.id, edges=len(graph.edges), log_probability=logp.tolist(),
                edge_nll=math.fsum(edge_sums) / len(orders), token_nll=math.fsum(token_sums) / len(orders),
                multi_token_steps=sum(multi_steps) / len(orders),
                order_sha256=sha256(torch.stack(orders).numpy().astype('<i8', copy=False).tobytes()).hexdigest())


def _validate(cp, opts, cfg, identity, workers):
    pre = cp['preprocessing']
    task = load_task(cfg['data'], roles=('val',), preprocessing=pre)
    graphs, labels = task.graphs['val'], task.labels['val']
    if [g.id for g in graphs] != identity['val_ids']:
        raise ValueError('S5 validation roster differs from S2')
    structure = None
    validation_orders = None
    if cp['kind'] == 'cela-source':
        model = pipeline.make_model(pre, opts)
        model.load_state_dict(cp['model'], strict=True)
        state = (model.eval().requires_grad_(False), opts, graphs, labels)
        rows = list(full_workers.graph_work(_validation_graph, state, range(len(graphs)), workers))
        logp = np.array([row['log_probability'] for row in rows])
        structure = s4a.summarize_structure(rows)
        multi = math.fsum(r['multi_token_steps'] for r in rows)
        structure.update(multi_token_steps_per_graph=multi / len(rows),
                         multi_token_step_fraction=multi / structure['edge_count'] if structure['edge_count'] else None)
        validation_orders = dict(phase='validation', count=opts.inference_orders)
    else:
        logp = neural.predict_gine(cp, graphs).numpy()
        rows = [dict(id=g.id, log_probability=z.tolist()) for g, z in zip(graphs, logp, strict=True)]
    scores = metrics(np.exp(logp), labels, log_probabilities=logp)
    classification = s4a._classification(scores, identity['class_values'])
    if not math.isclose(classification['classification_nll'], min(cp['validation_ce']), rel_tol=0., abs_tol=1e-10):
        raise ValueError('Selected checkpoint replay differs from the minimum source validation CE')
    return dict(classification=classification, structure=structure, validation_orders=validation_orders, graphs=rows)


def run_source(run, model, workers):
    run = Path(run).resolve()
    if model not in MODELS or type(workers) is not int or workers < 1:
        raise ValueError('Invalid S5 source model or worker count')
    if run.is_relative_to(EXPERIMENT.parent) and not run.is_relative_to(EXPERIMENT):
        raise ValueError('S5 source outputs cannot be written into another experiment')
    registration_sha = digest(run / 'registration.json')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg, identity, frozen, source_sha = _reference()
    out = run / 'sources' / model
    with s2.lock(out / 'train.lock'):
        home, cp, opts = _train(out, model, cfg, identity, frozen, source_sha, registration_sha, workers)
        measure = _validate(cp, opts, cfg, identity, workers)
        history_path = home / 'history.json'
        history = read_json(history_path)['history']
        times = [r['seconds'] for r in history]
        path = home / 'source.pt'
        result = dict(kind='s5-p1-source-validation', role='source_validation', setting=SETTING, seed=SEED,
                      source=1, model=model, hidden=opts.hidden, blocks=opts.blocks if model in CELA_MODELS else None,
                      joint_weight=opts.joint_weight if model in CELA_MODELS else None, source_identity=identity,
                      s2_source_sha256=source_sha, registration_sha256=registration_sha, selected_epoch=cp['best_epoch'],
                      initial_model_sha256=cp['initial_model_sha256'], initial_encoder_sha256=cp['initial_encoder_sha256'],
                      checkpoint=str(path.resolve()), checkpoint_sha256=digest(path),
                      history_sha256=digest(history_path), history=history, workers=cp['training_workers'],
                      epoch_seconds_scope='training_and_epoch_validation_excluding_checkpoint_io',
                      epoch_seconds_mean=math.fsum(times) / len(times), epoch_seconds_median=median(times), **measure)
        publish(out / 'receipt.json', result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--workers', required=True, type=int)
    args = parser.parse_args(argv)
    run_source(args.run, args.model, args.workers)
    print(args.run / 'sources' / args.model / 'receipt.json', flush=True)


if __name__ == '__main__':
    main()
