"""S6 WL-SVM replay with source-projected and full-support WL statistics."""
from argparse import ArgumentParser
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from s8c_assets import Assets
from s8c_io import EXP, ROLES, load, max_error, save, save_npz
from wl import Graphs, collect, matrix


def ood(collected, n_nodes):
    blocks, full_norm = collected
    result = {}
    for level, block in enumerate(blocks):
        seen_n = np.asarray(block.sum(axis=1)).ravel()
        seen_energy = np.asarray(block.multiply(block).sum(axis=1)).ravel()
        norm = full_norm[:, level]
        unseen_energy = np.clip(1. - seen_energy / norm, 0., 1.)
        # The exact all-color unique count is recovered from per-role counters separately.
        result[str(level)] = dict(unnormalized_unseen_tokens=float((n_nodes - seen_n).sum()),
                                  unseen_token_fraction=float((n_nodes - seen_n).sum() / n_nodes.sum()),
                                  unseen_l2_energy_fraction_mean=float(unseen_energy.mean()),
                                  unseen_l2_energy_fraction_median=float(np.median(unseen_energy)),
                                  seen_unique_colors_per_graph=float(np.diff(block.indptr).mean()))
    return result


def unseen_colors(graphs, ids, tables):
    from wl import assign_colors, refine

    counts = np.zeros(len(tables), dtype=np.int64)
    for gid in ids:
        atoms, neighbors = graphs.read(gid)
        colors = atoms
        for level, table in enumerate(tables):
            colors = assign_colors(atoms if level == 0 else refine(colors, neighbors), table, False)
            counts[level] += len({color for color in colors if color < 0})
    return counts / len(ids)


def replay(assets, folder, plan, *, smoke=False):
    with np.load(assets.graph_path, allow_pickle=False) as archive:
        graphs = Graphs(archive)
        sizes = np.column_stack((np.diff(graphs.node_ptr), np.diff(graphs.edge_ptr)))
    if len(sizes) != assets.graph_count or np.any(sizes[:, 0] <= 0) or np.any(sizes[:, 1] % 2):
        raise ValueError('Unexpected S6 geometry roster or edge counts')
    sizes[:, 1] //= 2
    cfg = plan['wl']
    height, norm = cfg['height'], cfg['normalization']
    tables = [{} for _ in range(height + 1)]
    train = collect(graphs, assets.roles['train'], tables, learn=True)
    svm = LinearSVC(C=cfg['C'], penalty='l2', loss='squared_hinge', dual=False,
                    class_weight=None, tol=1e-4, max_iter=10000, random_state=plan['seed'])
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        svm.fit(matrix(train, height, norm), assets.source['train'])
    errors, support, outputs = {}, {}, {}
    frozen = assets.predictions['wl']['scores']
    for role in ROLES:
        ids = assets.roles[role]
        collected = train if role == 'train' else collect(graphs, ids, tables, learn=False)
        margins = svm.decision_function(matrix(collected, height, norm))
        if role in frozen:
            errors[role] = max_error(f'WL/{role}', margins, frozen[role]['score'], plan['tolerances']['wl'])
            margins = np.asarray(frozen[role]['score'], dtype=np.float64)
        if not smoke:
            support[role] = ood(collected, sizes[ids, 0])
            novel = unseen_colors(graphs, ids, tables) if role != 'train' else np.zeros(len(tables))
            for level, out in support[role].items():
                out['unseen_unique_colors_per_graph'] = float(novel[int(level)])
            outputs[f'{role}__score'] = margins
            outputs[f'{role}__sizes'] = sizes[ids]
            outputs[f'{role}__ids'] = np.asarray(ids, dtype=np.int64)
    if not smoke:
        save_npz(folder/'results/wl.npz', outputs)
    save(folder/'results/wl_receipt.json', dict(errors=errors, support=support))
    print('WL', errors, flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    plan = load(EXP/'configs/plan.json')
    replay(Assets.open(plan), args.output, plan, smoke=args.smoke)


if __name__ == '__main__':
    main()
