"""Recover frozen head block contributions and graph-level node pooling."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from s8b_assets import EXP_B, FrozenS8, check_close
from common import Unit, load, publish, save
from features import Inputs, load_models, raw_graphs

BLOCKS = ('L0_mean', 'L0_max', 'L1_mean', 'L1_max')


def pool_nodes(nodes):
    u = np.asarray(nodes, dtype=np.float64)
    mean, maximum = u.mean(axis=0), u.max(axis=0)
    q90 = np.quantile(u, .90, axis=0)
    return dict(mean=mean, max=maximum, sum=u.sum(axis=0), logsumexp=logsumexp(u, axis=0),
                q90=q90, mean_max=np.concatenate((mean, maximum)),
                mean_q90=np.concatenate((mean, q90)),
                mean_std=np.concatenate((mean, u.std(axis=0, ddof=0))))


def head_blocks(full, weight, bias):
    w = np.asarray(weight, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64)
    delta = w[1] - w[0]
    terms = (np.asarray(full, dtype=np.float64).reshape(-1, 4, 64) * delta.reshape(4, 64)).sum(axis=2)
    return terms, delta, float(b[1] - b[0])


def extract_pools(model, graphs, batch_size):
    import torch
    from torch_geometric.data import Batch
    from torch_geometric.nn import global_max_pool, global_mean_pool

    result, native = [], []
    with torch.inference_mode():
        for start in range(0, len(graphs), batch_size):
            batch = Batch.from_data_list(graphs[start:start + batch_size])
            x = batch.x.to(model.head.weight)
            edges = batch.edge_index.T
            degree = torch.bincount(edges.reshape(-1), minlength=len(x))
            layer = model.encoder.layer_nodes(x, degree, edges, batch.edge_type)[-1]
            native.append(torch.cat([pool(layer, batch.batch, size=batch.num_graphs)
                                     for pool in (global_mean_pool, global_max_pool)], dim=1).double().numpy())
            nodes = layer.numpy()
            offsets = batch.ptr.tolist()
            result.extend(pool_nodes(nodes[a:b]) for a, b in zip(offsets[:-1], offsets[1:], strict=True))
    pools = {name: np.stack([row[name] for row in result]) for name in result[0]}
    return pools, np.concatenate(native)


def extract(frozen, split, seed, cases, plan):
    import torch
    from cela.data import _encode
    from cela.warmup import SourceClassifier, graph_data

    archive = frozen.archive
    torch.set_num_threads(1)
    frozen_rows = frozen.features(split, seed)
    _, s7 = archive.s7_model('B', split, seed)
    keep = set()
    for case in cases:
        item = frozen.unit(Unit('B', split, case, seed))
        for role in ('source', 'calibration', 'target', 'evaluation'):
            keep.update(item['roles'][role])
    ids = [gid for gid in frozen_rows.ids.tolist() if gid in keep]
    if set(ids) != keep:
        raise ValueError('S8 archived features lack a required graph')
    indices = frozen_rows.indices(ids)
    inputs = Inputs(archive)
    cp, _, _ = load_models(archive, inputs, split, seed, 'B', s7['roles'])
    # Reproduce S8's original batch boundaries, including sibling graphs when
    # a partial replay requests only some of the members of an original batch.
    batch_size = cp['settings']['batch_size']
    archived_ids = frozen_rows.ids.tolist()
    batches = [archived_ids[start:start + batch_size] for start in range(0, len(archived_ids), batch_size)]
    batch_ids = [gid for batch in batches if keep.intersection(batch) for gid in batch]
    keep_rows = np.array([gid in keep for gid in batch_ids])
    raw = raw_graphs(archive, inputs, split, seed, batch_ids)
    with torch.random.fork_rng(devices=[]):
        model = SourceClassifier(cp['preprocessing'], 64, cp['settings']['backbone'], cp['readout'])
    model.load_state_dict(cp['model'], strict=True)
    model.eval().requires_grad_(False)
    graphs = [graph_data(_encode(gid, raw[gid], cp['preprocessing'])) for gid in batch_ids]
    pools, native = extract_pools(model, graphs, batch_size)
    pools = {name: value[keep_rows] for name, value in pools.items()}
    native = native[keep_rows]
    full = frozen_rows.full_prehead_256[indices].astype(np.float64)
    gine, wl = frozen_rows.gine[indices], frozen_rows.wl[indices]
    terms, delta, bias = head_blocks(full, model.head.weight.detach().numpy(), model.head.bias.detach().numpy())
    tolerances = plan['tolerances']
    errors = dict(
        gine_decomposition=check_close('GINE block sum', bias + terms.sum(axis=1), gine,
                                       tolerances['gine_decomposition']),
        mean_max=check_close('mean_max', native, full[:, 128:], tolerances['mean_max']))
    fp64_pool_gap = float(np.max(np.abs(pools['mean_max'] - native)))
    # Only this pool is the S8 representation anchor. Retain the original
    # frozen torch accumulation before converting the pooled values to float64.
    pools['mean_max'] = native
    sizes = np.array([[len(raw[gid][0]), len(raw[gid][1])] for gid in ids], dtype=np.int64)
    return dict(ids=np.array(ids), gine=gine, wl=wl, full=full, terms=terms, head_delta=delta,
                head_bias=np.array(bias), sizes=sizes, **pools), dict(
        split=split, seed=seed, cases=cases, graphs=len(ids), errors=errors,
        mean_max_float64_accumulation_gap=fp64_pool_gap, s8_sha256=plan['s8_sha256'])


def feature_paths(folder, split, seed):
    path = folder / 'results/features' / f'{split}-{seed}'
    return path.with_suffix('.npz'), path.with_suffix('.json')


def save_features(folder, split, seed, arrays, receipt):
    path, info = feature_paths(folder, split, seed)
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    publish(path, stream.getvalue())
    save(info, receipt)


def load_features(folder, split, seed):
    with np.load(feature_paths(folder, split, seed)[0], allow_pickle=False) as data:
        return dict(data)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--split', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--case', help='Extract one registered direction for a read-only replay')
    parser.add_argument('--output', type=Path, default=EXP_B)
    args = parser.parse_args()
    plan = load(EXP_B / 'configs/plan.json')
    cases = [args.case] if args.case else plan['cases']
    arrays, receipt = extract(FrozenS8.open(plan), args.split, args.seed, cases, plan)
    save_features(args.output, args.split, args.seed, arrays, receipt)
    print('FEATURES', receipt, flush=True)


if __name__ == '__main__':
    main()
