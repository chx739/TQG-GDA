"""One local source trajectory per recipe. No target access in fit()."""
from types import MappingProxyType
import csv
import itertools
import json
import time

import v221_cost as cost
from v221_approval import need, put, read, sha

AXES = ('learning_rate', 'weight_decay', 'batch_size', 'source_loss')


def recipes(plan):
    defaults = {k: plan['defaults'][k] for k in AXES}
    yield defaults
    for vals in itertools.product(*(plan['grid'][k] for k in AXES)):
        cfg = dict(zip(AXES, vals))
        if cfg != defaults:
            yield cfg


def _selected(plan, recipe_indices):
    configs = list(recipes(plan))
    indices = list(range(len(configs)) if recipe_indices is None else recipe_indices)
    need(indices and all(type(i) is int and 0 <= i < len(configs) for i in indices)
         and len(set(indices)) == len(indices), 'invalid recipe indices')
    return [(i, configs[i]) for i in indices]


def fit(plan, dataset, graphs, y, seed, device, folder, *, recipe_indices=None, attempt=None):
    import torch
    import v221_source as src
    records = []
    cv = None
    start = time.monotonic()
    if attempt is not None:
        need(attempt['dataset'] == dataset and attempt['seed'] == seed
             and attempt.get('target') is None, 'fit ledger identity')
    for i, cfg in _selected(plan, recipe_indices):
        identity = dict(recipe_index=i, recipe=cfg)
        epochs = set(plan['grid']['epoch'])
        selected = None
        if i == 0:
            choice, cv = src.source_cv(graphs, y, seed, cfg, device, attempt=attempt)
            put(folder / 'cv.json', cv)
            need(choice in plan['epoch_diagnostic']['epochs'], 'incomplete source CV')
            if dataset in plan['epoch_diagnostic']['units']:
                selected = choice
                epochs.update(plan['epoch_diagnostic']['epochs'])
        before = time.monotonic()
        with cost.stage(attempt, 'fit', device, **identity) as counts:
            checkpoints, diag = src.fit_source(graphs, y, seed, cfg, epochs, device, counts=counts)
            need(set(checkpoints) == epochs, 'checkpoint coverage')
        weights = {}
        for epoch in sorted(epochs):
            path = folder / f'{i}-{epoch}.pt'
            with cost.stage(attempt, 'checkpoint', epoch=epoch, **identity) as counts:
                with path.open('xb') as f:
                    torch.save(checkpoints[epoch], f)
                weights[str(epoch)] = sha(path)
                counts['checkpoint_bytes'] = path.stat().st_size
        record = dict(recipe=cfg, selected=selected, weights=weights, diagnostics=diag,
                      seconds=time.monotonic() - before)
        if i == 0:
            from v221_adapt import fit_source_control
            e = plan['defaults']['epoch']
            pin = weights[str(e)]
            with cost.stage(attempt, 'H', device, epoch=e, checkpoint=pin, **identity) as counts:
                engine = src.Inference(checkpoints[e], device)
                try:
                    cache, h_cost = fit_source_control(engine, graphs, y, seed, plan, pin)
                    counts.update(h_cost)
                finally:
                    # Replace reported batches with observed totals, even on error
                    for key, value in engine.forward_counts.items():
                        counts[key] = value
                    del engine
                put(folder / 'h.json', cache)
                record['h'] = dict(checkpoint=pin, sha256=sha(folder / 'h.json'), cost=h_cost)
        put(folder / f'fit-{i}.json', record)
        records.append(record)
    return dict(fits=records, cv=cv, seconds=time.monotonic() - start)


def control(folder, receipt, pin):
    path = folder / 'h.json'
    need(receipt['checkpoint'] == pin and sha(path) == receipt['sha256'], 'wrong H binding')
    cache = read(path)
    need(len(cache) == 1, 'H fit count')
    # A cache miss must fail closed, never refit in a target process.
    return MappingProxyType(cache)


def predictions(plan, graphs, y, target, seed, device, folder, fits, *,
                recipe_indices=None, attempt=None):
    import torch
    import v221_adapt as adapt
    import v221_evidence as ev
    from v221_source import Inference
    selected = _selected(plan, recipe_indices)
    if attempt is not None:
        need(attempt['seed'] == seed and attempt.get('target') is not None
             and attempt['target'] != attempt['source'], 'direction ledger identity')
    need(len(selected) == len(fits), 'recipe count')
    for (i, cfg), fit_record in zip(selected, fits, strict=True):
        need(cfg == fit_record['recipe'], 'wrong recipe')
        for epoch_name, pin in fit_record['weights'].items():
            epoch = int(epoch_name)
            flags = dict(core=i == 0 and epoch == plan['defaults']['epoch'],
                         grid=epoch in plan['grid']['epoch'],
                         cv=i == 0 and epoch == fit_record['selected'])
            if not any(flags.values()):
                continue
            # One family shares all solves and forwards for a checkpoint. Buffer
            # only this family so downstream serialization time stays separate.
            rows = []
            reuse_h = fit_record['h']['sha256'] if flags['core'] else None
            with cost.stage(attempt, 'family', device, recipe_index=i, recipe=cfg,
                            epoch=epoch, checkpoint=pin, h_sha256=reuse_h, **flags) as counts:
                path = folder / f'{i}-{epoch}.pt'
                need(sha(path) == pin, 'wrong checkpoint')
                engine = Inference(torch.load(path, map_location='cpu', weights_only=True), device)
                if flags['core']:
                    flags.update(h_cache=control(folder, fit_record['h'], pin), checkpoint_id=pin)
                prefix = dict(cfg, epoch=epoch)
                try:
                    for name, z, diag in adapt.evaluate_checkpoint(
                            engine, graphs, y, target, seed, plan, **flags):
                        counts.update(diag['incremental_cost'])
                        counts.update(diag.get('incremental_reuse', {}))
                        counts['logical_rows'] += 1
                        if name == 'source':
                            name = ev.key(prefix)
                        elif name.startswith('{'):
                            name = ev.key({**prefix, **json.loads(name)})
                        if name == 'H':
                            diag = dict(diag, source_control_sha256=reuse_h)
                        rows.append((name, z, diag))
                finally:
                    for key, value in engine.forward_counts.items():
                        counts[key] = value
                    del engine
            yield from rows


def curves(path, dataset, jobs):
    rows = []
    for s, seed, job in jobs:
        cv = job['cv']
        for row in cv['curves']:
            rows.append(dict(dataset=dataset, source=s, seed=seed, fit='cv',
                             min_val_cls=cv['min_val_cls'], n_total=cv['n_total'],
                             pos_rate=cv['pos_rate'], **row))
        for i, fit_record in enumerate(job['fits']):
            diag = fit_record['diagnostics']
            for row in diag['curves']:
                rows.append(dict(dataset=dataset, source=s, seed=seed, fit=i,
                                 n_total=diag['n_total'], pos_rate=diag['pos_rate'], **row))
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
