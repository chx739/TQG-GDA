"""Deterministic graph geometry using raw, edge-marked WL colors."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp, softmax

from common import seed_for


def wl_features(source_ids, target_ids, graphs, depth=2):
    """Build one shared vocabulary, with an independent coordinate for every color."""
    ids = [*source_ids, *target_ids]
    if len(set(ids)) != len(ids):
        raise ValueError('Structure roles overlap or contain duplicate IDs')
    atoms = [graphs[gid][0].tolist() for gid in ids]
    if any(not row for row in atoms):
        raise ValueError('Empty graph in WL features')
    neighbors = [[[] for _ in row] for row in atoms]
    for gid, graph_neighbors in zip(ids, neighbors, strict=True):
        _, edges, bonds, _ = graphs[gid]
        for (i, j), bond in zip(edges, bonds.tolist(), strict=True):
            graph_neighbors[i].append((bond, j))
            graph_neighbors[j].append((bond, i))

    columns, rows, data = [], [], []
    vocabularies, overlap = [], []
    labels = atoms
    offset = 0
    for layer in range(depth + 1):
        vocabulary = sorted(set(color for row in labels for color in row))
        numbering = {color: i for i, color in enumerate(vocabulary)}
        colors = [[numbering[color] for color in row] for row in labels]
        counts = [Counter(row) for row in colors]
        source = set().union(*(c.keys() for c in counts[:len(source_ids)]))
        target = set().union(*(c.keys() for c in counts[len(source_ids):]))
        novel = target - source
        extras = [sum(c[j] for j in novel.intersection(c)) for c in counts[len(source_ids):]]
        sizes = [len(row) for row in colors[len(source_ids):]]
        overlap.append(dict(layer=layer, source_colors=len(source), target_colors=len(target),
                            target_only_colors=len(novel),
                            target_only_node_mass=sum(extras) / sum(sizes) if sizes else None,
                            target_only_graph_mean_mass=float(np.mean(np.divide(extras, sizes))) if sizes else None))
        for i, count in enumerate(counts):
            for color, n in sorted(count.items()):
                rows.append(i)
                columns.append(offset + color)
                data.append(np.sqrt(n / len(colors[i]) / (depth + 1)))
        vocabularies.append(vocabulary)
        offset += len(vocabulary)
        if layer < depth:
            labels = [[(color, tuple(sorted((bond, row[j]) for bond, j in adjacent)))
                       for color, adjacent in zip(row, adjacency, strict=True)]
                      for row, adjacency in zip(colors, neighbors, strict=True)]

    phi = csr_matrix((data, (rows, columns)), shape=(len(ids), offset), dtype=np.float64)
    if not np.allclose(phi.multiply(phi).sum(axis=1).A1, 1., atol=1e-12, rtol=0):
        raise ValueError('WL feature norm differs from one')
    return phi, vocabularies, overlap


def graph_distance(left, right):
    left_norm = left.multiply(left).sum(axis=1).A1
    right_norm = right.multiply(right).sum(axis=1).A1
    return np.maximum(0., left_norm[:, None] + right_norm - 2 * (left @ right.T).toarray())


def local_pairs(ids, distance, k, max_pairs, seed):
    ids = np.asarray(ids, dtype=np.int64)
    n = len(ids)
    if n < 2:
        return np.empty((0, 2), dtype=np.int64)
    k = min(k, n - 1)
    pairs = set()
    for i, d in enumerate(distance):
        order = np.lexsort((ids, d))
        for j in order[order != i][:k]:
            pairs.add((min(i, j), max(i, j)))
    ordered = sorted(pairs, key=lambda p: tuple(sorted((ids[p[0]], ids[p[1]]))))
    if len(ordered) > max_pairs:
        chosen = np.random.default_rng(seed).choice(len(ordered), max_pairs, replace=False)
        ordered = [ordered[i] for i in sorted(chosen)]
    return np.asarray(ordered, dtype=np.int64).reshape((-1, 2))


def pair_distance(graph_dist, left, right):
    i, j = left.T[:, :, None]
    a, b = right.T[:, None, :]
    return .5 * np.minimum(graph_dist[i, a] + graph_dist[j, b], graph_dist[i, b] + graph_dist[j, a])


def positive_neighbors(distance, k, cutoff):
    count = (distance > cutoff).sum(axis=1)
    exists = count > 0
    if not np.any(exists):
        return np.empty(0, dtype=np.float64)
    within = np.where(distance[exists] > cutoff, distance[exists], np.inf)
    rank = np.minimum(count[exists], k) - 1
    # One partition around the first k columns suffices even when rows have fewer neighbors.
    kth = min(k, within.shape[1]) - 1
    closest = np.sort(np.partition(within, kth, axis=1)[:, :kth + 1], axis=1)
    return closest[np.arange(len(rank)), rank]


def blocks(count, size):
    for start in range(0, count, size):
        yield slice(start, min(start + size, count))


def pair_bandwidth(source_distance, pairs, k, cutoff, size):
    """Exact positive-neighbor bandwidth and off-diagonal median, in bounded blocks."""
    n = len(pairs)
    neighbors = []
    # One triangular vector for the exact median, without a dense pair-by-pair matrix.
    within = np.empty(n * (n - 1) // 2, dtype=np.float64)
    cursor = 0
    for block in blocks(n, size):
        d = pair_distance(source_distance, pairs[block], pairs)
        i = np.arange(block.start, block.stop)
        d[np.arange(len(i)), i] = 0.
        neighbors.extend(positive_neighbors(d, k, cutoff))
        values = d[i[:, None] < np.arange(n)]
        within[cursor:cursor + len(values)] = values
        cursor += len(values)
    return (float(np.median(neighbors)) if neighbors else None,
            float(np.median(within, overwrite_input=True)) if len(within) else None)


def log_assignment(distance, tau2):
    # Subtract in distance space first, so even columns whose q underflows
    # have well-defined assignments around their nearest source pair.
    minimum = distance.min(axis=0)
    relative = -(distance - minimum) / (2 * tau2)
    return relative - logsumexp(relative, axis=0), -minimum / (2 * tau2)


def transfer_weights(n_sources, n_targets, distance, tau2, block_size):
    weights = np.zeros(n_sources, dtype=np.float64)
    q = np.zeros(n_targets, dtype=np.float64)
    cross = np.empty(n_sources * n_targets, dtype=np.float64)
    for block in blocks(n_targets, block_size):
        d = distance(block)
        cross[block.start * n_sources:block.stop * n_sources] = d.ravel()
        if tau2 is not None and n_sources:
            log_assignment_block, log_q = log_assignment(d, tau2)
            q[block] = np.exp(log_q)
            weights += np.exp(log_assignment_block + log_q).sum(axis=1)
    if n_targets:
        weights /= n_targets
    qbar = float(q.mean()) if len(q) else 0.
    if abs(weights.sum() - qbar) >= 1e-12 or not 0 <= qbar <= 1:
        raise ValueError('Pair weight mass differs from mean similarity')
    return weights, q, qbar, float(np.median(cross, overwrite_input=True)) if len(cross) else None


def graph_kernel_weights(source_distance, cross, qbar, k, cutoff, block_size):
    np.fill_diagonal(source_distance, 0.)
    scale = positive_neighbors(source_distance, k, cutoff)
    tau2 = float(np.median(scale)) if len(scale) else None
    if qbar == 0.:
        return np.zeros(len(source_distance), dtype=np.float64), tau2
    if tau2 is None or not cross.shape[1]:
        raise ValueError('Positive pair mass requires a source graph bandwidth and targets')
    # Keep graph-kernel masses in log space until their required rescaling.
    log_mass = np.full(len(source_distance), -np.inf)
    distance_shift = cross.min()
    for block in blocks(cross.shape[1], block_size):
        assignment, log_q = log_assignment(cross[:, block] - distance_shift, tau2)
        log_mass = np.logaddexp(log_mass, logsumexp(assignment + log_q, axis=1))
    v = (2 * qbar) * softmax(log_mass)
    if abs(v.sum() - 2 * qbar) >= 1e-12:
        raise ValueError('Graph kernel mass differs from endpoint Brier mass')
    return v, tau2


@dataclass(frozen=True)
class Geometry:
    source_ids: list
    target_ids: list
    source_pairs: np.ndarray
    target_pairs: np.ndarray
    weights: np.ndarray
    graph_weights: np.ndarray
    q: np.ndarray
    diagnostics: dict


def build_geometry(source_ids, target_ids, graphs, key, cfg):
    phi, _, overlap = wl_features(source_ids, target_ids, graphs, cfg['depth'])
    n = len(source_ids)
    source, target = phi[:n], phi[n:]
    ss = graph_distance(source, source)
    st = graph_distance(source, target)
    pair_sets = [local_pairs(ids, distance, cfg['neighbors'], cfg['max_pairs'],
                 seed_for(cfg['pair_sampling_salt'], *key, role))
                 for ids, distance, role in ((source_ids, ss, 'source'),
                                             (target_ids, graph_distance(target, target), 'target'))]
    ps, pt = pair_sets
    k, cutoff, size = cfg['neighbors'], cfg['positive_distance'], cfg['block_size']
    tau2, within = pair_bandwidth(ss, ps, k, cutoff, size)
    w, q, qbar, cross = transfer_weights(len(ps), len(pt), lambda block: pair_distance(st, ps, pt[block]),
                                        tau2, size)
    v, node_tau2 = graph_kernel_weights(ss, st, qbar, k, cutoff, size)
    relative = w / qbar if qbar else None
    concentration = relative @ relative if qbar else 0.
    ess = 1 / concentration if concentration else None
    q_stats = dict(zip(('min', 'p10', 'p50', 'p90', 'max'), np.quantile(q, [0, .1, .5, .9, 1]))) if len(q) else {}
    diagnostics = dict(qbar=qbar, q_quantiles=q_stats,
                       q_above_0_1=float(np.mean(q > .1)) if len(q) else None,
                       q_zero=float(np.mean(q == 0.)) if len(q) else None,
                       tau2=tau2, node_tau2=node_tau2, median_source_d2=within, median_cross_d2=cross,
                       degenerate=tau2 is None or not len(pt), overlap=overlap,
                       n_source_pairs=len(ps), n_target_pairs=len(pt),
                       tv=.5 * np.abs(relative - 1 / len(ps)).sum() if qbar else None,
                       ess=ess, ess_fraction=ess / len(ps) if ess is not None else None,
                       top_10_mass=np.sort(relative)[-int(np.ceil(len(ps) / 10)):].sum() if qbar else None)
    return Geometry(list(source_ids), list(target_ids), ps, pt, w, v, q, diagnostics)
