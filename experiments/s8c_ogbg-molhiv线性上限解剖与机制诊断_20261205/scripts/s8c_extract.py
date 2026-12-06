"""Replay both frozen GINE backbones via their native forwards on CPU."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from s8c_assets import Assets
from s8c_io import EXP, ROLES, load, max_error, save, save_npz


def node_pools(nodes):
    u = np.asarray(nodes, dtype=np.float64)
    return dict(mean=u.mean(0), max=u.max(0), sum=u.sum(0), logsumexp=logsumexp(u, axis=0),
                q90=np.quantile(u, .90, axis=0), std=u.std(0, ddof=0))


def pool_view(arrays, name):
    if name == 'mean_max':
        return np.column_stack((arrays['mean'], arrays['max']))
    if name in ('mean_q90', 'mean_std'):
        return np.column_stack((arrays['mean'], arrays[name.split('_')[1]]))
    return arrays[name]


def blocks(full, w, bias):
    terms = (full.astype(np.float64).reshape(-1, 4, 128) * w.reshape(4, 128)).sum(axis=2)
    return terms, bias + terms.sum(axis=1)


def extract_role(model, graphs, ids, batch_size):
    import torch

    captured = {}
    def capture_full(module, args):
        captured['full'] = args[0]

    def capture_nodes(module, args, output):
        captured['nodes'] = output.relu()

    handles = [model.head.register_forward_pre_hook(capture_full),
               model.norms[-1].register_forward_hook(capture_nodes)]
    pools = []
    full, scores = [], []
    node_sum = np.zeros(128, dtype=np.float64)
    node_ss = 0.
    n = 0
    try:
        with torch.inference_mode():
            for start in range(0, len(ids), batch_size):
                batch = graphs.batch(ids[start:start + batch_size])
                logits = model(*batch).double()
                h = captured['nodes'].double().numpy()
                full.append(captured['full'].numpy())
                scores.append((logits[:, 1] - logits[:, 0]).numpy())
                node_sum += h.sum(axis=0)
                node_ss += float(np.einsum('ij,ij->', h, h))
                n += len(h)
                bounds = np.r_[0, np.cumsum(batch[-1].numpy())]
                pools.extend(node_pools(h[a:b]) for a, b in zip(bounds[:-1], bounds[1:], strict=True))
    finally:
        for handle in handles:
            handle.remove()
    mean = node_sum / n
    trace = (node_ss - n * (mean @ mean)) / max(1, n - 1)
    return (dict(full=np.concatenate(full), score=np.concatenate(scores),
                 **{key: np.stack([row[key] for row in pools]) for key in pools[0]}),
            dict(n=n, node_mean=mean, covariance_trace=float(max(trace, 0.))))


def extract(assets, model_name, folder, plan, *, smoke=False):
    import torch
    import neural
    from b_gine import GINE, ProjectedGraphs

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if model_name == 'full_gine':
        model = neural.Classifier('gine')
        graph = neural.GraphStore(assets.graph_path, True, 'cpu')
    else:
        model = GINE()
        graph = ProjectedGraphs(assets.graph_path, 'cpu')
    cp = torch.load(assets.checkpoints[model_name], map_location='cpu', weights_only=True)
    if cp['identity']['seed'] != plan['seed'] or cp['identity']['batch_size'] != neural.BATCH:
        raise ValueError('S6 checkpoint batch identity differs')
    model.load_state_dict(cp['model'], strict=True)
    model.eval().requires_grad_(False)
    w = np.diff(model.head.weight.detach().double().numpy(), axis=0)[0]
    bias = float(np.diff(model.head.bias.detach().double().numpy())[0])
    frozen = assets.predictions[model_name]['scores']
    diagnostics = {}
    for role in ROLES:
        ids = np.asarray(assets.roles[role], dtype=np.int64)
        row, stats = extract_role(model, graph, ids, neural.BATCH)
        terms, reconstructed = blocks(row['full'], w, bias)
        tolerance = plan['tolerances']
        errors = dict(head=max_error(f'{model_name}/{role} head', reconstructed, row['score'], tolerance['head']),
                      mean_max=max_error(f'{model_name}/{role} mean_max',
                                         np.column_stack((row['mean'], row['max'])), row['full'][:, -256:],
                                         tolerance['mean_max']))
        native_score = row['score']
        if role in frozen:
            errors['replay'] = max_error(f'{model_name}/{role} replay', row['score'], frozen[role]['score'],
                                         tolerance['gine'])
            row['score'] = np.asarray(frozen[role]['score'], dtype=np.float64)
        if not smoke:
            save_npz(feature_path(folder, model_name, role),
                     dict(ids=ids, **row, native_score=native_score, terms=terms, w=w, bias=np.asarray(bias)))
        diagnostics[role] = dict(errors=errors, **stats)
    receipt = dict(model=model_name, roles=diagnostics)
    save(feature_path(folder, model_name), receipt)
    print(model_name, {r: out['errors'] for r, out in diagnostics.items()}, flush=True)


def feature_path(folder, model, role=None):
    name = f'{role}.npz' if role else 'receipt.json'
    return folder / 'results/features' / model / name


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--model', choices=('full_gine', 'strict_gine'), required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    plan = load(EXP/'configs/plan.json')
    extract(Assets.open(plan), args.model, args.output, plan, smoke=args.smoke)


if __name__ == '__main__':
    main()
