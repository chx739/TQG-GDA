"""Structural-only estimation and binary posterior derivatives on the sealed A roster."""
from hashlib import sha256
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from cela import adaptation, pipeline
from cela.artifacts import digest, read_json, write_json
from cela.data import load_task
from experiments.s2_Mutagenicity单源P1与强基线_20261128.diagnostics.response_gradient import analyze_traces
from experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts.protocol import lock
from legacy.s2_20261126.scripts import full_workers
from legacy.s2_20261126.scripts.warm_run import publish
from . import protocol


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


@torch.no_grad()
def _adapt_graph(index):
    model, graphs, opts = full_workers._state
    graph = graphs[index]
    observed = []
    for order in pipeline.orders(graph, opts.seed, 'adapt', opts.adapt_orders):
        trace = model.trace(graph, order)
        steps = torch.arange(len(trace.true_j))
        # Only send the conditional token masses for the observed group to the solver process.
        observed.append((trace.log_w[steps, trace.true_k].numpy(), trace.true_j.numpy()))
    return observed


def _adapt_pool(model, graphs, opts, workers):
    state = (model, graphs, opts)
    for orders in full_workers.graph_work(_adapt_graph, state, range(len(graphs)), workers):
        yield [SimpleNamespace(log_w=torch.from_numpy(mass[:, None, :]),
                               true_k=torch.zeros(len(chosen), dtype=torch.long),
                               true_j=torch.from_numpy(chosen)) for mass, chosen in orders]


def _component_ids(groups):
    tokens = adaptation.N_TOKENS
    _require(all(group and all(type(j) is int for j in group) for group in groups)
             and sorted(j for group in groups for j in group) == list(range(tokens)),
             'Structural components must partition all registered tokens')
    ids = np.empty(tokens, dtype=int)
    for index, group in enumerate(groups):
        ids[group] = index
    return ids


def _fit_record(eta, ids, diag, seed, n_graphs, fit_orders, replicates):
    groups = diag['components']
    expected = _component_ids(groups)
    _require(np.array_equal(ids, expected) and diag['effective_dimension'] == len(ids) - len(groups)
             and diag['graphs'] == n_graphs and diag['orders'] == fit_orders * n_graphs,
             'Structural dimension, A graphs or fit orders differ')
    boot = diag['graph_bootstrap']
    _require((boot['seed'], boot['samples']) == (seed, replicates)
             and all(len(boot[k]) == replicates for k in ('eta', 'component_ids', 'solver_status'))
             and boot['valid_samples'] == sum(draw is not None for draw in boot['eta'])
             and boot['failed_samples'] == replicates - boot['valid_samples'],
             'Incomplete graph bootstrap evidence')
    nll_zero = diag['conditional_nll_zero']
    _require(math.isfinite(nll_zero), 'Nonfinite source conditional NLL')
    fitted = norm = reduction = None
    if diag['converged']:
        offsets = np.asarray(eta, dtype=float)
        _require(offsets.shape == ids.shape and np.all(np.isfinite(offsets)), 'Invalid fitted offsets')
        centered = offsets.copy()
        for group in groups:
            centered[group] -= offsets[group].mean()
        _require(np.allclose(centered, offsets, rtol=1e-12, atol=1e-12), 'Structural fit violates its gauge')
        norm = math.hypot(*centered)
        fitted = diag['conditional_nll_fitted']
        _require(math.isfinite(fitted), 'Nonfinite fitted conditional NLL')
        reduction = nll_zero - fitted
    metrics = dict(L=len(groups), effective_dimension=len(ids)-len(groups), eta_l2=norm,
                   conditional_nll_zero=nll_zero, conditional_nll_fitted=fitted,
                   nll_reduction_nat_per_graph=reduction, valid_bootstraps=boot['valid_samples'])
    return dict(eta=list(eta) if diag['converged'] else None, components=ids.tolist(), nu=[0., 0.],
                success=diag['converged'], fit_status=diag['status'], metrics=metrics, diagnostics=diag)


def _new_fit(model, graphs, opts, workers):
    eta, ids, diag = adaptation.fit_structure(
        _adapt_pool(model, graphs, opts, workers), opts.ridge, opts.max_iter, opts.tolerance,
        bootstrap_samples=opts.bootstrap_samples, seed=opts.seed)
    return _fit_record(eta.tolist(), ids.numpy(), diag, opts.seed, len(graphs),
                       opts.adapt_orders, opts.bootstrap_samples)


def _authenticated(path, expected):
    _require(digest(path) == expected, f'Seal digest mismatch: {path}')
    return read_json(path)


def _historical_fit(s2, frozen, setting, seed, target, a_ids, checkpoint_sha, opts):
    """Read only the archived metadata and two members of the pre-H adaptation chain."""
    source_key = f'{setting}/P1-seed{seed}'
    fit_id = f'{setting}/P1-P{target}/seed{seed}'
    source_sha = frozen['sources'][source_key]
    source = _authenticated(s2 / 'sources' / source_key / 'SOURCE.json', source_sha)
    _require(source['files']['cela/source.pt'] == checkpoint_sha, 'Historical fit checkpoint differs')
    members = _authenticated(s2 / 'inputs/inputs.json', frozen['inputs_sha256'])['files']
    role_sha = members[f'{setting}/target/M{target}/manifest.json']
    base = s2 / 'directions' / fit_id
    direction_sha = frozen['directions'][fit_id]
    direction = _authenticated(base / 'DIRECTION.json', direction_sha)
    expected = dict(source['identity'], dataset='Mutagenicity', target=target, role_sha256=role_sha,
                    source_sha256=source_sha, fit_id=fit_id, protocol=frozen['protocol'], ids=a_ids,
                    adapt_orders=opts.adapt_orders, inference_orders=opts.inference_orders,
                    graph_bootstrap_samples=opts.bootstrap_samples)
    identity = direction['identity']
    _require(identity['setting'] == setting and identity['seed'] == seed and identity['source'] == 1
             and all(identity[k] == v for k, v in expected.items()), 'Historical direction identity differs')
    fit_sha = direction['files']['adaptation.json']
    seal_sha = direction['files']['adaptation-freeze.json']
    seal = _authenticated(base / 'adaptation-freeze.json', seal_sha)
    _require(seal == dict(kind='s2-fixed-fit-freeze', version=1, fit_id=fit_id,
                          role_sha256=role_sha, adaptation_sha256=fit_sha), 'Incorrect pre-H fit seal')
    fit = _authenticated(base / 'adaptation.json', fit_sha)
    _require(fit['kind'] == 's2-fixed-adaptation' and all(fit[k] == v for k, v in expected.items()),
             'Sealed fit and registered direction differ')
    diag = fit['diagnostics']['structure']
    mode = fit['modes'].get('structural_only')
    status = fit['mode_status']['structural_only']
    if diag['converged']:
        _require(mode is not None and mode['nu'] == [0., 0.] and status in ('fitted', 'no_comparisons'),
                 'Sealed structural-only parameters are unavailable')
        eta, ids = mode['eta'], np.asarray(mode['components'])
    else:
        _require(mode is None and status == 'fit_failed', 'Unexpected parameters for failed fit')
        eta, ids = None, _component_ids(diag['components'])
    record = _fit_record(eta, ids, diag, seed, len(a_ids), opts.adapt_orders, opts.bootstrap_samples)
    return dict(record, historical=dict(direction_sha256=direction_sha, adaptation_sha256=fit_sha,
                                       adaptation_freeze_sha256=seal_sha, source_sha256=source_sha,
                                       role_sha256=role_sha, fit_id=fit_id))


@torch.no_grad()
def _gradient_graph(index):
    model, graphs, opts, ids, direction = full_workers._state
    graph = graphs[index]
    orders = list(pipeline.orders(graph, opts.seed, 'predict', opts.inference_orders))
    order_sha = sha256(torch.stack(orders).numpy().astype('<i8', copy=False).tobytes()).hexdigest()
    # The derivative is evaluated at zero even when no fitted direction is available.
    traces = [model.trace(graph, order) for order in orders]
    row, _ = analyze_traces(traces, np.zeros(len(ids)), ids)
    norm = row['b_norm']
    _require(math.isfinite(norm), 'Nonfinite graph response norm')
    cosine = None
    if norm and direction is not None:
        cosine = float(np.clip(abs((np.asarray(row['b']) / norm) @ direction), 0., 1.))
        _require(math.isfinite(cosine), 'Nonfinite graph response cosine')
    return dict(graph_id=graph.id, order_digest=order_sha, b_l2=norm, abs_cos_b_eta=cosine)


def _gradients(model, graphs, opts, fit, workers):
    ids = np.asarray(fit['components'])
    direction = None
    if fit['metrics']['eta_l2']:
        eta = np.asarray(fit['eta'], dtype=float).copy()
        for group in fit['diagnostics']['components']:
            eta[group] -= eta[group].mean()
        direction = eta / fit['metrics']['eta_l2']
    state = (model, graphs, opts, ids, direction)
    rows = list(full_workers.graph_work(_gradient_graph, state, range(len(graphs)), workers))
    _require([r['graph_id'] for r in rows] == [g.id for g in graphs], 'A gradient roster differs')
    summary = {}
    for metric in ('b_l2', 'abs_cos_b_eta'):
        values = [r[metric] for r in rows if r[metric] is not None]
        summary[metric] = dict(mean=float(np.mean(values)) if values else None,
                               median=float(np.median(values)) if values else None,
                               valid_count=len(values), total_count=len(rows))
    return rows, summary


def _commit_fit(out, identity, fit):
    # Install the payload and its separate digest together. Only the cheap final
    # rename to fit.json can remain pending after this directory becomes visible.
    with TemporaryDirectory(dir=out, prefix='.fit-') as tmp:
        stage = Path(tmp) / 'fit-checkpoint'
        payload = stage / 'pending.json'
        write_json(payload, dict(identity, **fit))
        write_json(stage / 'seal.json', dict(identity=identity, fit_sha256=digest(payload)))
        stage.rename(out / 'fit-checkpoint')


def _restore_fit(out, identity, historical):
    commit = out / 'fit-checkpoint'
    published = out / 'fit.json'
    if not commit.exists():
        _require(not any(p.exists() for p in (published, out / 'graphs.json', out / 'receipt.json')),
                 'A artifacts exist without an authenticated fit checkpoint')
        return None
    staged = commit / 'pending.json'
    _require(staged.exists() != published.exists(), 'Fit checkpoint has missing or ambiguous payload')
    path = published if published.exists() else staged
    seal = read_json(commit / 'seal.json')
    _require(seal == dict(identity=identity, fit_sha256=digest(path)),
             'Fit checkpoint identity or payload differs from its seal')
    record = read_json(path)
    _require(all(record[k] == v for k, v in identity.items()), 'Fit payload belongs to another A unit')
    if historical is not None:
        _require(record == dict(identity, **historical), 'Cached fit differs from authenticated historical fit')
    if path == staged:
        staged.rename(published)
    return record


def run_target(run, setting, seed, arm, target, workers):
    run = Path(run)
    config = protocol.plan()
    design = config['design']
    weights = {a['id']: a['joint_weight'] for a in config['arms'] if 'joint_weight' in a}
    _require(type(workers) is int and workers > 0 and arm in weights and setting in design['settings']
             and seed in design['seeds'] and target in design['target_domains'], 'Unknown S4a target unit')
    seal = protocol.check_source_seal(run, setting, seed, arm)
    data, a_ids = protocol.a_inputs(run, setting, target)
    src = protocol.source_dir(run, setting, seed, arm) / 'receipt.json'
    source = read_json(src)
    checkpoint = Path(source['checkpoint'])
    cp_sha = digest(checkpoint)
    _require(source['checkpoint_sha256'] == cp_sha and (setting, seed, arm) ==
             (source['setting'], source['seed'], source['arm']), 'Sealed source unit differs')
    manifest = read_json(data['manifest'])
    _require(manifest['roles'] == {'A': list(map(int, a_ids))} and 'source_labels' not in manifest
             and len(set(a_ids)) == len(a_ids) == design['A_graphs_per_setting_target'][str(target)],
             'Expected complete label-free A-only scope')
    cp = torch.load(checkpoint, map_location='cpu', weights_only=True)
    opts = pipeline.Settings(**cp['settings'])
    structure, response = config['A_structure'], config['A_classification_gradient']
    _require((cp['kind'], cp['dataset'], opts.seed, opts.joint_weight) ==
             ('cela-source', config['dataset'], seed, weights[arm])
             and len(cp['preprocessing']['class_values']) == 2 and cp['preprocessing']['class_values'][1] == 1
             and (opts.adapt_orders, opts.inference_orders, opts.ridge, opts.tolerance, opts.max_iter,
                  opts.bootstrap_samples) == (structure['orders'], response['orders'], structure['ridge'],
                                              structure['ftol'], structure['max_iter'],
                                              structure['graph_bootstrap_replicates_per_fit'])
             and structure['ftol'] == structure['gtol'], 'Checkpoint and registered A settings differ')
    origin = 's2' if arm == 'cela_lambda1' else 'new'
    identity = dict(setting=setting, seed=seed, target=target, arm=arm, fit_origin=origin,
                    source_decision_sha256=seal, source_receipt_sha256=digest(src), checkpoint_sha256=cp_sha,
                    a_manifest_sha256=digest(data['manifest']), fit_orders=opts.adapt_orders,
                    gradient_orders=opts.inference_orders, bootstrap_replicates=opts.bootstrap_samples)
    out = protocol.target_dir(run, setting, seed, arm, target)
    with lock(out / 'cell.lock'):
        historical = None
        if origin == 's2':
            _, frozen = protocol.references()
            historical = _historical_fit(protocol.S2, frozen, setting, seed, target, a_ids, cp_sha, opts)
        fit = _restore_fit(out, identity, historical)
        receipt_path = out / 'receipt.json'
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            _require(all(receipt[k] == v for k, v in identity.items())
                     and receipt['fit_checkpoint_sha256'] == digest(out / 'fit-checkpoint/seal.json')
                     and receipt['fit_sha256'] == digest(out / 'fit.json')
                     and receipt['graphs_sha256'] == digest(out / 'graphs.json'),
                     'Completed A unit differs from its seal')
            return receipt
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        task = load_task(data, roles=('A',), preprocessing=cp['preprocessing'], checkpoint_source_ids=cp['source_ids'])
        _require(not task.labels and set(task.graphs) == {'A'} and [g.id for g in task.graphs['A']] == a_ids,
                 'Loader returned unexpected A inputs')
        graphs = task.graphs['A']
        model = pipeline.make_model(cp['preprocessing'], opts)
        model.load_state_dict(cp['model'], strict=True)
        model.eval().requires_grad_(False)
        if fit is None:
            fit = historical if historical is not None else _new_fit(model, graphs, opts, workers)
            _commit_fit(out, identity, fit)
            fit = _restore_fit(out, identity, historical)
        rows, gradients = _gradients(model, graphs, opts, fit, workers)
        publish(out / 'graphs.json', rows)
        receipt = dict(identity, success=fit['success'], fit_status=fit['fit_status'], metrics=fit['metrics'],
                       gradients=gradients, fit_checkpoint_sha256=digest(out / 'fit-checkpoint/seal.json'),
                       fit_sha256=digest(out / 'fit.json'), graphs_sha256=digest(out / 'graphs.json'))
        publish(receipt_path, receipt)
        return receipt
