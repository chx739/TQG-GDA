"""Fit the structural token tilt on one original, unlabelled S4a A roster."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from cela import adaptation, pipeline
from cela.artifacts import digest, read_json, write_json
from cela.data import load_task
from experiments.s4a_Mutagenicity单源P1损失权重五种子复验_20261129.scripts import protocol as s4a
from experiments.s4a_Mutagenicity单源P1损失权重五种子复验_20261129.scripts.target import _adapt_pool, _component_ids
from .source import CELA_MODELS, EXPERIMENT, SEED, SETTING


# Ordered A-only manifests and A-only byte-range indexes from the completed S4a run.
A_HASHES = {
    0: ('23d08957282a3d4fe5911583b9601d9575e75cfb4dc3e9ce6992d72233307fc1',
        'd336bc6a894f4d25a8484a3068fe04b48f095240107f3781b1a420ccf825cc6f'),
    2: ('e10f22997afacad45edb9946e88f215c83dd3feb3ff0be14b969d374921b99b0',
        '581ca7b59538614a0959d11bee1fc7555504695503c10171c5ce03189161d091'),
    3: ('6dcb38f5f8093969c6048d0cbda7bec96c36a569fc6f6b362591c087e2ff1a2e',
        'b596b7d8cbbce2147ad8884488dbe4a82c705c93d7bd4c2ceba276ba6356e97c'),
}


def a_inputs(target):
    base = s4a.FORMAL / 'inputs' / SETTING / f'P{target}'
    path = base / 'manifest.json'
    index = base / 'tu-index.json'
    if (digest(path), digest(index)) != A_HASHES[target]:
        raise ValueError('S4a A manifest or graph-local byte ranges changed')
    manifest = read_json(path)
    if (manifest['setting'] != SETTING or manifest['target'] != target
            or manifest['dataset'] != 'Mutagenicity' or set(manifest['roles']) != {'A'}
            or 'source_labels' in manifest or manifest['tu_index'] != index.name):
        raise ValueError('Expected the S4a node-partition A-only input')
    ids = list(map(str, manifest['roles']['A']))
    if len(ids) != len(set(ids)) or len(ids) != 759 or set(read_json(index)) != set(ids):
        raise ValueError('Incomplete or repeated A graph IDs')
    spec = read_json(s4a.original.DATA)['datasets']['Mutagenicity']
    return dict(dataset='Mutagenicity', raw_dir=spec['raw_dir'], manifest=str(path), role_scope='target'), ids


def fit(model, graphs, opts, workers):
    comparison_steps = 0

    def observations():
        nonlocal comparison_steps
        # S4a transmits only the log masses inside the observed group and the chosen token.
        for orders in _adapt_pool(model, graphs, opts, workers):
            for order in orders:
                comparison_steps += int((order.log_w[:, 0, :].isfinite().sum(1) >= 2).sum())
            yield orders

    eta, ids, diag = adaptation.fit_structure(observations(), opts.ridge, opts.max_iter, opts.tolerance,
                                               bootstrap_samples=0, seed=opts.seed)
    groups = diag['components']
    if (diag['graphs'] != len(graphs) or diag['orders'] != len(graphs) * opts.adapt_orders
            or diag['steps'] != sum(len(g.edges) for g in graphs) * opts.adapt_orders
            or not 0 <= comparison_steps <= diag['steps']
            or not np.array_equal(ids.numpy(), _component_ids(groups))
            or diag['effective_dimension'] != adaptation.N_TOKENS - len(groups)):
        raise ValueError('Inconsistent graph, order, token or step counts')
    before = diag['conditional_nll_zero']
    if not math.isfinite(before):
        raise ArithmeticError('Nonfinite unadjusted conditional token NLL')
    after = norm = offsets = None
    if diag['converged']:
        values = eta.numpy()
        centered = values.copy()
        for group in groups:
            centered[group] -= values[group].mean()
        after = diag['conditional_nll_fitted']
        if (not np.isfinite(values).all() or not np.allclose(values, centered, atol=1e-12, rtol=1e-12)
                or not math.isfinite(after)):
            raise ArithmeticError('Invalid component-centered structural fit')
        norm = math.hypot(*centered)
        offsets = eta.tolist()
    metrics = dict(L=len(groups), effective_dimension=diag['effective_dimension'], eta_l2=norm,
                   conditional_nll_zero=before, conditional_nll_fitted=after,
                   nll_reduction_nat_per_graph=before - after if after is not None else None,
                   comparison_steps_per_graph=comparison_steps / diag['orders'])
    return dict(success=diag['converged'], fit_status=diag['status'], eta=offsets, components=ids.tolist(),
                metrics=metrics, comparison_steps=comparison_steps, steps=diag['steps'], orders=diag['orders'])


def run_target(run, key, target, workers):
    if key not in CELA_MODELS or target not in A_HASHES or type(workers) is not int or workers < 1:
        raise ValueError('Unknown source model, target or invalid worker count')
    blocks, weight = CELA_MODELS[key]
    hidden = 128
    root = Path(run).resolve()
    if root.is_relative_to(EXPERIMENT.parent) and not root.is_relative_to(EXPERIMENT):
        raise ValueError('S5 target outputs cannot be written into another experiment')
    home = root / 'sources' / key
    receipt_path = home / 'receipt.json'
    receipt = read_json(receipt_path)
    receipt_sha = digest(receipt_path)
    selection_path = root / 'selection.json'
    selection = read_json(selection_path)
    candidates = {r['model']: r['receipt_sha256'] for r in selection['candidates']}
    if ((blocks == 4 and candidates.get(key) != receipt_sha)
            or (blocks == 2 and key != selection['simplified_model'])):
        raise ValueError('Requested checkpoint is outside the source-only decision')
    checkpoint = home / 'cela/source.pt'
    checkpoint_sha = digest(checkpoint)
    identity = dict(model=key, setting=SETTING, source=1, seed=SEED,
                    hidden=hidden, blocks=blocks, joint_weight=weight)
    if (any(receipt.get(k) != v for k, v in identity.items())
            or receipt['registration_sha256'] != digest(root / 'registration.json')
            or Path(receipt['checkpoint']).resolve() != checkpoint or receipt['checkpoint_sha256'] != checkpoint_sha):
        raise ValueError('Source receipt and selected checkpoint disagree')
    cp = torch.load(checkpoint, map_location='cpu', weights_only=True)
    opts = pipeline.Settings(**cp['settings'])
    source = receipt['source_identity']
    if (cp['kind'] != 'cela-source' or cp['dataset'] != 'Mutagenicity' or cp['source_identity'] != source
            or cp['source_ids'] != source['train_ids'] + source['val_ids']
            or (opts.hidden, opts.blocks, opts.joint_weight, opts.seed) != (hidden, blocks, weight, SEED)
            or (opts.adapt_orders, opts.ridge, opts.max_iter, opts.tolerance,
                opts.calibrate_prior, opts.bootstrap_samples) != (4, .01, 100, 1e-6, False, 0)):
        raise ValueError('Frozen model or structural solver settings differ from the registered unit')
    data, a_ids = a_inputs(target)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    task = load_task(data, roles=('A',), preprocessing=cp['preprocessing'], checkpoint_source_ids=cp['source_ids'])
    if task.labels or set(task.graphs) != {'A'} or [g.id for g in task.graphs['A']] != a_ids:
        raise ValueError('Loaded graph IDs or roles differ from S4a')
    model = pipeline.make_model(cp['preprocessing'], opts)
    model.load_state_dict(cp['model'], strict=True)
    model.eval().requires_grad_(False)
    result = dict(identity, target=target, graphs=len(a_ids), fit_orders=opts.adapt_orders,
                  a_manifest_sha256=A_HASHES[target][0], a_index_sha256=A_HASHES[target][1],
                  checkpoint_sha256=checkpoint_sha, source_receipt_sha256=receipt_sha,
                  selection_sha256=digest(selection_path),
                  **fit(model, task.graphs['A'], opts, workers))
    path = root / 'targets' / key / f'P{target}.json'
    try:
        write_json(path, result)
    except FileExistsError:
        if read_json(path) != result:
            raise ValueError(f'A result differs on replay: {path}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--target', type=int, choices=sorted(A_HASHES), required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    result = run_target(args.run, args.model, args.target, args.workers)
    print(f"{args.model} P{args.target} {result['fit_status']} {result['metrics']}", flush=True)


if __name__ == '__main__':
    main()
