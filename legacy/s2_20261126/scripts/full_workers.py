"""Graph-local adaptation-trace cache and paired prediction workers for full S2."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import multiprocessing

import torch

from cela import pipeline
from cela.artifacts import read_json, write_json
from cela.model import Trace
from . import native_diagnostics, source


_state = None


def graph_work(worker, state, ids, workers):
    """Fork read-only model/graphs once and retain graph order for publishing."""
    global _state
    _state = state
    try:
        if workers == 1:
            yield from map(worker, ids)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
                yield from pool.map(worker, ids)
    finally:
        _state = None


@torch.no_grad()
def cache_graph(gid):
    model, opts, graphs, cache = _state
    path = cache/f'{gid}.pt'
    if not path.exists():
        g = graphs[gid]
        traces = [vars(model.trace(g, order)) for order in pipeline.orders(g, opts.seed, 'adapt', opts.adapt_orders)]
        source.save(path, dict(id=gid, orders=traces))
    return gid


def replay(cache, ids, opts):
    for gid in ids:
        obj = torch.load(cache/f'{gid}.pt', map_location='cpu', weights_only=True, mmap=True)
        if obj['id'] != gid or len(obj['orders']) != opts.adapt_orders:
            raise ValueError('adaptation trace graph or permutation count differs')
        yield [Trace(**entry) for entry in obj['orders']]


def parameters(fit):
    return {name: (torch.tensor(m['eta'], dtype=torch.float64), torch.tensor(m['components'], dtype=torch.long),
                   torch.tensor(m['nu'], dtype=torch.float64)) for name,m in fit['modes'].items()}


@torch.no_grad()
def predict_graph(gid):
    model, opts, graphs, assignment, fits, gin, cache = _state
    path = cache/f'{gid}.json'
    if path.exists():
        cached = read_json(path)
        if cached['id'] != gid:
            raise ValueError('prediction cache has wrong graph ID')
        return cached
    g = graphs[gid]
    orders = list(pipeline.orders(g, opts.seed, 'predict', opts.inference_orders))
    order_sha = sha256(torch.stack(orders).numpy().astype('<i8', copy=False).tobytes()).hexdigest()
    traces = [model.trace(g, order) for order in orders]
    direct = pipeline.ensemble(traces, None, None, 0.)[0]
    result = {}
    for tag in (f'fold-{assignment[gid]}', 'full'):
        fit_id, fold, params = fits[tag]
        logp = {'gin_ce': gin[gid]}
        sensitivity = {key:{} for key in native_diagnostics.SENSITIVITIES}
        for name, args in params.items():
            uniform, weighted, sd = pipeline.ensemble(traces, *args)
            logp[name] = uniform.tolist()
            for key, val in zip(native_diagnostics.SENSITIVITIES, (sd, weighted, weighted.exp()), strict=True):
                sensitivity[key][name] = val.tolist()
        native_diagnostics.validate_sensitivity(sensitivity, params, len(direct))
        rows = torch.tensor(list(logp.values()), dtype=torch.float64)
        delta = float((direct - torch.tensor(logp['zero'], dtype=torch.float64)).abs().max())
        if (not rows.isfinite().all() or rows.logsumexp(1).abs().max() > 1e-8 or delta > 1e-10):
            raise ArithmeticError(f'invalid prediction or direct source posterior mismatch on graph {gid}')
        result[tag] = dict(id=gid, fit_id=fit_id, fold=fold, heldout_fold=assignment[gid], order_sha256=order_sha,
                           log_probability=logp, decisions=dict(zip(logp, rows.argmax(1).tolist(), strict=True)),
                           native_zero_max_abs_logp_difference=delta, **sensitivity)
    a, b = [row['log_probability'] for row in result.values()]
    if a['zero'] != b['zero'] or a['gin_ce'] != b['gin_ce']:
        raise ArithmeticError(f'source-only controls changed across protocols for graph {gid}')
    cached = dict(id=gid, records=result)
    write_json(path, cached)
    return cached
