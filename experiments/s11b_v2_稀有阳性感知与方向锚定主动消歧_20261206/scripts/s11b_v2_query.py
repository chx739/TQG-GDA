"""Rare-positive-aware probability-space BALD utility and weighted K-Means query selection."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from s11b_v2_io import cohorts, query_tag, rng_for


def entropy(logit):
    s = np.abs(logit)
    return np.logaddexp(0., -s) + s * np.exp(-np.logaddexp(0., s))


def binary_entropy_prob(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1. - 1e-12)
    return -p * np.log(p) - (1. - p) * np.log(1. - p)


def order(ids, utility, eligible):
    return eligible[np.lexsort((ids[eligible], -utility[eligible]))]


def v1_utility(ranks, weights=None, tail=True):
    if weights is None:
        dis = ranks.std(axis=1)
        highest = ranks.max(axis=1)
    else:
        mean = ranks @ weights
        dis = np.sqrt(((ranks - mean[:, None]) ** 2) @ weights)
        highest = ranks[:, weights > 1e-12].max(axis=1)
    return np.sqrt(dis * (highest if tail else 1.))


def v1_diversity(ids, u, phi, eligible, k, cfg, prior=(), total=None):
    cap = max(cfg['candidate_multiple'] * (k if total is None else total), cfg['candidate_floor'])
    pool = order(ids, u, np.asarray(eligible))[:cap]
    if len(pool) < k:
        raise PermissionError('Not enough eligible distinct active query candidates')
    q = list(prior)
    result = []
    similar = np.zeros(len(pool))
    used = np.zeros(len(pool), dtype=bool)

    def discount(j):
        return np.clip((phi[pool] @ phi[j].T).toarray().ravel(), 0., 1.)

    for index in q:
        np.maximum(similar, discount(index), out=similar)
    for _ in range(k):
        value = u[pool] * (1. - similar)
        value[used] = -np.inf
        tied = np.flatnonzero(value == value.max())
        best = tied[np.argmin(ids[pool[tied]])] if q else 0
        j = int(pool[best])
        result.append(j)
        q.append(j)
        used[best] = True
        np.maximum(similar, discount(j), out=similar)
    return np.asarray(result, dtype=np.int64)


def utility_v2(prob_a, weights, gamma_jsd=1.0):
    """Probability-space entropy + Jensen-Shannon mutual information (BALD)."""
    p = np.clip(np.asarray(prob_a, dtype=float), 1e-12, 1. - 1e-12)
    pi = np.asarray(weights, dtype=float)
    pi = pi / pi.sum()
    p_bar = p @ pi
    h_bar = binary_entropy_prob(p_bar)
    h_ind = binary_entropy_prob(p) @ pi
    jsd = np.maximum(0., h_bar - h_ind)
    return h_bar + float(gamma_jsd) * jsd, h_bar, jsd


def weighted_kmeans_select(ids, z_pca, u_vec, eligible, k, cfg):
    """Deterministic farthest-point U_v2-weighted K-Means + medoid-utility selection."""
    eligible = np.asarray(eligible, dtype=np.int64)
    if len(eligible) < k or k < 1:
        raise PermissionError('Not enough eligible candidates for active query budget')
    n_elig = len(eligible)
    n_cand = min(
        n_elig,
        max(
            int(cfg['candidate_multiple']) * k,
            int(np.ceil(float(cfg['candidate_fraction']) * n_elig)),
            int(cfg['candidate_floor']),
        ),
    )
    top = order(ids, u_vec, eligible)[:n_cand]
    # Pre-sort candidate pool by ascending graph ID so np.argmax breaks exact ties deterministically.
    cand = top[np.argsort(ids[top], kind='stable')]
    if len(cand) == k:
        return cand.astype(np.int64)

    Z = np.asarray(z_pca[cand], dtype=float)
    u_cand = np.asarray(u_vec[cand], dtype=float)
    w = np.maximum(u_cand, 1e-12)
    n = len(cand)

    # Step 1: Deterministic farthest-point initialization weighted by U_v2.
    centers = np.empty((k, Z.shape[1]), dtype=float)
    used = np.zeros(n, dtype=bool)
    first = int(np.argmax(u_cand))
    centers[0] = Z[first]
    used[first] = True
    min_d2 = np.sum((Z - centers[0]) ** 2, axis=1)
    for t in range(1, k):
        scores = np.where(used, -1.0, w * min_d2)
        if scores.max() <= 0.:
            pick = int(np.argmax(np.where(used, -np.inf, u_cand)))
        else:
            pick = int(np.argmax(scores))
        centers[t] = Z[pick]
        used[pick] = True
        min_d2 = np.minimum(min_d2, np.sum((Z - centers[t]) ** 2, axis=1))

    # Step 2: Up to 60 U_v2-weighted Lloyd iterations with deterministic empty-cluster splitting.
    max_iter = int(cfg['kmeans_iterations'])
    labels = None
    for it in range(max_iter):
        d2 = cdist(Z, centers, 'sqeuclidean')
        new_labels = np.argmin(d2, axis=1)
        cur_d2 = d2[np.arange(n), new_labels]
        counts = np.bincount(new_labels, minlength=k)
        empty_clusters = np.flatnonzero(counts == 0)
        for c in empty_clusters:
            donors = counts[new_labels] >= 2
            residual = np.where(donors, w * cur_d2, -1.0)
            victim = int(np.argmax(residual))
            old_c = int(new_labels[victim])
            counts[old_c] -= 1
            counts[c] = 1
            new_labels[victim] = c
            centers[c] = Z[victim]
            cur_d2 = np.minimum(cur_d2, np.sum((Z - centers[c]) ** 2, axis=1))
            cur_d2[victim] = 0.

        new_centers = np.empty_like(centers)
        for c in range(k):
            members = np.flatnonzero(new_labels == c)
            wc = w[members]
            new_centers[c] = (wc @ Z[members]) / wc.sum()

        if labels is not None and np.array_equal(new_labels, labels):
            labels = new_labels
            centers = new_centers
            break
        labels = new_labels
        centers = new_centers

    # Step 3: Intra-cluster medoid-utility tradeoff selection.
    penalty = float(cfg.get('medoid_penalty', 0.5))
    selected = []
    for c in range(k):
        members = np.flatnonzero(labels == c)
        dist = np.linalg.norm(Z[members] - centers[c], axis=1)
        tilde_d = dist / (float(np.median(dist)) + 1e-8)
        score = u_cand[members] / (1.0 + penalty * tilde_d)
        best = members[int(np.argmax(score))]
        selected.append(int(cand[best]))
    return np.asarray(selected, dtype=np.int64)


def plan_queries(data, hyps, aux_hyps, grant, plan):
    ids = data.a.ids
    allowed = np.array([i for i, x in enumerate(ids) if int(x) in grant.allowed], dtype=np.int64)
    if len(allowed) < max(plan['budgets']):
        raise PermissionError('Registered active budget exceeds the safe A pool')
    cfg = plan['query']
    ent = entropy(data.anchor.a.gine)
    ranked = order(ids, ent, allowed)
    pool = ranked[:max(max(plan['budgets']), int(np.ceil(len(ranked) * cfg['high_entropy_fraction'])))]
    pool = pool[np.argsort(ids[pool], kind='stable')]
    xs_pool = np.asarray(data.x_a[pool], dtype=float)

    # Precompute U_v2 vectors for all deterministic/seeded committees.
    gamma = float(cfg['gamma_jsd'])
    u_v2_by_seed = {
        seed: utility_v2(h['prob_a'], h['weights'], gamma)[0]
        for seed, h in hyps.items()
    }
    u_no_jsd = utility_v2(hyps[0]['prob_a'], hyps[0]['weights'], 0.0)[0]
    u_no_divdis = utility_v2(aux_hyps['no_divdis']['prob_a'], aux_hyps['no_divdis']['weights'], gamma)[0]
    u_no_dir = utility_v2(aux_hyps['no_dir_anchor']['prob_a'], aux_hyps['no_dir_anchor']['weights'], gamma)[0]
    u_v1 = v1_utility(aux_hyps['v1']['rank_a'], tail=True)

    queries = {}
    for strategy, k, seed in cohorts(plan):
        if strategy == 'random':
            select = rng_for(plan, data.u.name, 'uniform', seed).permutation(allowed)[:k]
        elif strategy == 'entropy':
            select = ranked[:k]
        elif strategy == 'simatta_style':
            sub = max(k, int(np.ceil(len(ranked) * cfg['high_entropy_fraction'])))
            p = pool if len(pool) == sub else ranked[:sub][np.argsort(ids[ranked[:sub]], kind='stable')]
            x = xs_pool if len(pool) == sub else np.asarray(data.x_a[p], dtype=float)
            rs = int(rng_for(plan, data.u.name, 'cluster', seed, k).integers(2 ** 31))
            learner = KMeans(n_clusters=k, random_state=rs, n_init=1, max_iter=cfg['kmeans_iterations'])
            learner.fit(x, sample_weight=np.maximum(ent[p], 1e-12))
            _, near = linear_sum_assignment(cdist(learner.cluster_centers_, x, 'sqeuclidean'))
            select = p[near]
        elif strategy == 'naive_divdis':
            select = order(ids, hyps[0]['rank_a'].std(axis=1), allowed)[:k]
        elif strategy == 'ad_v1_composite':
            select = v1_diversity(ids, u_v1, data.geom, allowed, k, cfg, total=k)
        elif strategy == 'ad_v2_query':
            select = weighted_kmeans_select(ids, data.x_a_pca, u_v2_by_seed[seed], allowed, k, cfg)
        elif strategy == 'v2_no_jsd':
            select = weighted_kmeans_select(ids, data.x_a_pca, u_no_jsd, allowed, k, cfg)
        elif strategy == 'v2_no_cluster':
            select = order(ids, u_v2_by_seed[0], allowed)[:k]
        elif strategy == 'v2_no_divdis':
            select = weighted_kmeans_select(ids, data.x_a_pca, u_no_divdis, allowed, k, cfg)
        elif strategy == 'v2_no_dir_anchor':
            select = weighted_kmeans_select(ids, data.x_a_pca, u_no_dir, allowed, k, cfg)
        elif strategy == 'v2_simatta_query':
            select = queries[query_tag('simatta_style', k, 0)].copy()
        else:
            raise ValueError(f'Unregistered query strategy {strategy}')

        if len(set(select.tolist())) != len(select) or not set(select.tolist()).issubset(set(allowed.tolist())):
            raise PermissionError(f'Selector {strategy} produced duplicate or forbidden graph IDs')
        queries[query_tag(strategy, k, seed)] = np.asarray(select, dtype=np.int64)

    return queries, allowed
