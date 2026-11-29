"""Run one registered P1 source arm and publish its selected-checkpoint validation."""
from hashlib import sha256
import math

import numpy as np
import torch

from cela import pipeline
from cela.artifacts import digest, read_json
from cela.data import load_task
from cela.metrics import metrics
from cela.model import edge_log_probs
from experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts import inputs, neural, units
from experiments.s3_共享结构偏移与源损失诊断_20261129.scripts.source_ablation import _initial_model_sha
from legacy.s2_20261126.scripts import full_workers, source as trainer
from legacy.s2_20261126.scripts.warm_run import publish

from . import protocol


def step_losses(trace, label):
    """Return individual edge and observed-group token losses at every step."""
    edge_loss = -edge_log_probs(trace)[:, label]
    steps = torch.arange(len(edge_loss), device=trace.log_w.device)
    group = trace.log_w[steps, trace.true_k].double()
    token_loss = torch.logsumexp(group, dim=1) - group[steps, trace.true_j]
    if (not edge_loss.isfinite().all() or not token_loss.isfinite().all()
            or (token_loss < -1e-10).any() or (edge_loss < token_loss - 1e-10).any()):
        raise ArithmeticError('Invalid source edge or observed-group token probability')
    return edge_loss, token_loss


@torch.no_grad()
def _validation_graph(index):
    model, opts, graphs, labels = full_workers._state
    graph = graphs[index]
    orders = list(pipeline.orders(graph, opts.seed, 'validation', opts.inference_orders))
    traces = [model.trace(graph, order) for order in orders]
    logp = pipeline.ensemble(traces, None, None, 0.)[0]
    edge_totals, token_totals = [], []
    for trace in traces:
        edge, token = step_losses(trace, int(labels[index]))
        edge_totals.append(float(edge.sum()))
        token_totals.append(float(token.sum()))
    return dict(id=graph.id, edges=len(graph.edges), log_probability=logp.tolist(),
                edge_nll=math.fsum(edge_totals) / len(orders), token_nll=math.fsum(token_totals) / len(orders),
                order_sha256=sha256(torch.stack(orders).numpy().astype('<i8', copy=False).tobytes()).hexdigest())


def summarize_structure(rows):
    count = len(rows)
    edge_count = sum(row['edges'] for row in rows)
    edge_nll = math.fsum(row['edge_nll'] for row in rows)
    token_nll = math.fsum(row['token_nll'] for row in rows)
    return dict(graph_count=count, edge_count=edge_count, edge_nll_per_graph=edge_nll / count,
                token_nll_per_graph=token_nll / count, edge_nll_per_step=edge_nll / edge_count if edge_count else None,
                token_nll_per_step=token_nll / edge_count if edge_count else None)


def _classification(scores, classes):
    # The archive also stores macro OvR AUROC. Use the registered raw positive class.
    return dict(accuracy=scores['accuracy'], balanced_accuracy=scores['balanced_accuracy'],
                auroc=scores['per_class_auroc'][classes.index(1)], classification_nll=scores['nll'])


def _load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def _check_checkpoint(cp, opts, identity, pre):
    if (cp['kind'] != 'cela-source' or cp['source_identity'] != identity
            or cp['source_ids'] != identity['train_ids'] + identity['val_ids']
            or cp['settings'] != vars(opts) or cp['preprocessing'] != pre
            or len(cp['validation_ce']) != opts.epochs
            or cp['best_epoch'] != 1 + cp['validation_ce'].index(min(cp['validation_ce']))):
        raise ValueError('Selected CELA checkpoint differs from the registered source experiment')


def _new_model(home, cfg, opts, common, ids, original, frozen, source_sha, registry_sha, workers):
    pre = original['preprocessing']
    lineage = neural._cela_lineage(common, pre, opts)
    init_sha = _initial_model_sha(pre, opts)
    if (init_sha != _initial_model_sha(pre, pipeline.Settings(**original['settings']))
            or lineage['initial_encoder_sha256'] != original['initial_encoder_sha256']):
        raise ValueError('Source initialization differs across the paired arms')
    lineage.update(initial_model_sha256=init_sha, s2_source_sha256=source_sha, s4a_registration_sha256=registry_sha)
    if not (home / 'source.pt').exists():
        try:
            trainer.train(cfg, home, 'cela', None, workers, lineage)
        finally:
            trainer._worker_state = None
    cp = neural._verified(home, opts, opts.epochs, cfg['data']['dataset'], ids, lineage, recover=True)
    if not torch.equal(_load(home / 'latest.pt')['shuffle'], _load(frozen / 'cela/latest.pt')['shuffle']):
        raise ValueError('Final shuffle generator state differs from the paired S2 run')
    return cp


def run_source(run, setting, seed, arm, workers):
    """Produce the requested source receipt; the runner owns the job lock."""
    design = protocol.plan()
    arms = {item['id']: item for item in design['arms']}
    if (setting not in design['design']['settings'] or seed not in design['design']['seeds']
            or arm not in arms or type(workers) is not int or workers < 1):
        raise ValueError('Unknown S4a source unit or invalid worker count')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = protocol.source_dir(run, setting, seed, arm)
    registry_sha = digest(run / 'registration.json')
    s2plan, freeze = protocol.references()
    frozen = units.source_dir(protocol.S2, setting, seed)
    source_sha = freeze['sources'][f'{setting}/P1-seed{seed}']
    if digest(frozen / 'SOURCE.json') != source_sha:
        raise ValueError('Selected S2 source seal differs from the registered freeze')
    cfg, identity, _ = units.verified_source(protocol.S2, s2plan, setting, seed)
    classes = identity['class_values']
    if len(classes) != 2 or classes[1] != 1:
        raise ValueError('Expected binary source classes with TU raw class 1 in the positive column')
    validation_path = frozen / 'validation.json'
    s2val = read_json(validation_path)
    if s2val['ids'] != identity['val_ids']:
        raise ValueError('S2 source validation order differs from the authenticated roster')
    result = dict(setting=setting, source=1, seed=seed, arm=arm, registration_sha256=registry_sha,
                  s2_source_sha256=source_sha, source_identity=identity, validation_orders=None,
                  role='source_validation', structure=None, selected_epoch=None)
    weight = arms[arm].get('joint_weight')
    result['joint_weight'] = weight
    if weight is None:
        checkpoint = frozen / {'gine_meanmax': 'gine_meanmax/source.pt', 'wl_svm': 'wl/wl_model.json'}[arm]
        if arm == 'gine_meanmax':
            result['selected_epoch'] = _load(checkpoint)['best_epoch']
        scores = s2val['methods'][arm]['overall']
        result.update(origin='s2', classification=_classification(scores, classes))
    else:
        original = _load(frozen / 'cela/source.pt')
        pre = original['preprocessing']
        original_opts = pipeline.Settings(**cfg['settings'])
        _check_checkpoint(original, original_opts, identity, pre)
        if (pre['class_values'] != classes or list(map(str, pre['fit_ids'])) != identity['train_ids']
                or not pre['typed_edges'] or (original_opts.seed, original_opts.joint_weight,
                    original_opts.source_orders, original_opts.inference_orders) != (seed, 1., 1, 8)):
            raise ValueError('Source preprocessing, initial weight or number of orders differs from S2')
        cfg = inputs.source(protocol.S2, s2plan, setting, seed, labels=True)
        cfg = dict(cfg, settings=dict(cfg['settings'], joint_weight=weight))
        opts, common, ids = neural._source_config(cfg, identity)
        expected = None
        s3val = None
        if seed in arms[arm]['new_seeds']:
            home = out / 'cela'
            cp = _new_model(home, cfg, opts, common, ids, original, frozen, source_sha, registry_sha, workers)
            checkpoint = home / 'source.pt'
            result['origin'] = 'new'
        elif arm == 'cela_lambda0':
            base = protocol.S3_SOURCE / setting
            checkpoint, validation_path = base / 'cela/source.pt', base / 'validation.json'
            hashes = design['reference']['s3_seed3405_lambda0'][setting]
            if digest(checkpoint) != hashes['checkpoint_sha256'] or digest(validation_path) != hashes['validation_sha256']:
                raise ValueError('S3 selected checkpoint or validation checksum differs')
            cp, s3val = _load(checkpoint), read_json(validation_path)
            if (s3val['source_sha256'] != source_sha or s3val['ids'] != identity['val_ids']
                    or s3val['training_ids'] != identity['train_ids'] or s3val['seed'] != seed
                    or s3val['setting'] != setting or s3val['checkpoints'][arm]['sha256'] != hashes['checkpoint_sha256']):
                raise ValueError('S3 source classification identity differs')
            expected = s3val['methods'][arm]
            result['origin'] = 's3'
        else:
            if arm != 'cela_lambda1':
                raise ValueError('Unexpected source checkpoint reuse')
            checkpoint, cp = frozen / 'cela/source.pt', original
            expected = s2val['methods']['zero']['overall']
            result['origin'] = 's2'
        _check_checkpoint(cp, opts, identity, pre)
        model = pipeline.make_model(pre, opts)
        model.load_state_dict(cp['model'], strict=True)
        task = load_task(cfg['data'], roles=('val',), preprocessing=pre)
        graphs, labels = task.graphs['val'], task.labels['val']
        if [g.id for g in graphs] != identity['val_ids']:
            raise ValueError('Source validation graph order differs')
        state = (model.eval().requires_grad_(False), opts, graphs, labels)
        rows = list(full_workers.graph_work(_validation_graph, state, range(len(graphs)), workers))
        logp = np.array([row['log_probability'] for row in rows])
        scores = metrics(np.exp(logp), labels, log_probabilities=logp)
        measured = _classification(scores, classes)
        if not math.isclose(measured['classification_nll'], min(cp['validation_ce']), rel_tol=0, abs_tol=1e-10):
            raise ValueError('Replayed validation CE differs from the earliest minimum checkpoint')
        if expected is not None:
            archived = _classification(expected, classes)
            if any(not math.isclose(measured[key], archived[key], rel_tol=0, abs_tol=1e-10) for key in archived):
                raise ValueError('Source classification replay differs from the frozen validation metrics')
            measured = archived
        if s3val is not None and (not np.allclose(logp, s3val['log_probability'][arm], rtol=0, atol=1e-10)
                or [r['order_sha256'] for r in rows] != s3val['order_sha256']):
            raise ValueError('Per-graph classification or order replay differs from the S3 source receipt')
        result.update(classification=measured, structure=summarize_structure(rows), selected_epoch=cp['best_epoch'],
                      validation_orders=dict(phase='validation', count=opts.inference_orders), graphs=rows)
    result.update(checkpoint=str(checkpoint.resolve()), checkpoint_sha256=digest(checkpoint),
                  archived_validation_sha256=None if result['origin'] == 'new' else digest(validation_path))
    publish(out / 'receipt.json', result)
    return result
