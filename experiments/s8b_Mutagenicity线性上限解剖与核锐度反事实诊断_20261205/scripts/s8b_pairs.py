"""WL kernel sharpness and S8 source-only pair refits."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp, softmax

from s8b_assets import EXP_B, FrozenS8, check_close
from s8b_probes import opt_summary, residual_prediction
from common import Unit, load, save, seed_for
from features import Inputs, geometry_graphs
from residual import Objective, endpoint_weights, optimize, probability_residual
from wl_geometry import blocks, graph_distance, local_pairs, pair_bandwidth, pair_distance, wl_features


def sharpness_specs(plan):
    return ([(f'gamma_{gamma:g}', gamma, None) for gamma in plan['pair']['gammas']] +
            [(f'hard_top{k}', 1., k) for k in plan['pair']['hard_k']])


def hard_assignment(distance, k):
    """Uniform nearest-neighbor mass, sharing a tied boundary's remaining slots."""
    k = min(k, distance.shape[0])
    cut = np.partition(distance, k - 1, axis=0)[k - 1]
    closer, tied = distance < cut, distance == cut
    share = (k - closer.sum(axis=0)) / tied.sum(axis=0)
    return (closer + tied * share) / k


def scan_weights(n_sources, n_targets, distance, tau2, s8_mass, specs, block_size):
    """Accumulate relative weighted masses in log space, even if raw q underflows."""
    if not n_sources or not n_targets or tau2 is None:
        if s8_mass != 0.:
            raise ValueError('S8 has pair mass without a usable kernel')
        return {name: dict(qbar=0., col_ess_fraction=None, raw_mass=np.zeros(n_sources),
                           matched_mass=np.zeros(n_sources)) for name, _, _ in specs}
    mins = np.empty(n_targets, dtype=np.float64)
    for block in blocks(n_targets, block_size):
        mins[block] = distance(block).min(axis=0)
    d_min = mins.min()
    log_masses = {name: np.full(n_sources, -np.inf) for name, _, _ in specs}
    col_ess = {name: np.empty(n_targets) for name, _, _ in specs}
    for block in blocks(n_targets, block_size):
        d = distance(block)
        delta = d - mins[block]
        for name, gamma, k in specs:
            scale = 2 * gamma * tau2
            if k is None:
                relative = -delta / scale
                log_alloc = relative - logsumexp(relative, axis=0)
                allocation = np.exp(log_alloc)
            else:
                allocation = hard_assignment(d, k)
                with np.errstate(divide='ignore'):
                    log_alloc = np.log(allocation)
            log_q_shifted = -(mins[block] - d_min) / scale
            contribution = logsumexp(log_alloc + log_q_shifted, axis=1)
            log_masses[name] = np.logaddexp(log_masses[name], contribution)
            col_ess[name][block] = 1 / np.sum(allocation ** 2, axis=0)
    result = {}
    for name, gamma, _ in specs:
        qbar = float(np.exp(-mins / (2 * gamma * tau2)).mean())
        relative = softmax(log_masses[name])
        raw, matched = qbar * relative, s8_mass * relative
        if abs(raw.sum() - qbar) >= 1e-12 or abs(matched.sum() - s8_mass) >= 1e-12:
            raise ValueError('Kernel masses do not match their registered totals')
        result[name] = dict(qbar=qbar, col_ess_fraction=float(np.median(col_ess[name]) / n_sources),
                            raw_mass=raw, matched_mass=matched)
    return result


def prepare_geometry(frozen, split, case, plan):
    saved = frozen.geometry(split, case)
    source, target = saved['source_ids'], saved['target_ids']
    seed = plan['seeds'][0]
    item = frozen.unit(Unit('B', split, case, seed))
    if (item['roles']['source'], item['roles']['target']) != (source, target):
        raise ValueError('S8 unit and geometry rosters differ')
    graph = geometry_graphs(frozen.archive, Inputs(frozen.archive), split, case, seed, source, target)
    cfg = frozen.plan['geometry']
    phi, _, _ = wl_features(source, target, graph, cfg['depth'])
    n, s8_mass = len(source), saved['diagnostics']['qbar']
    ps, pt = (np.asarray(saved[k], dtype=np.int64).reshape(-1, 2) for k in ('source_pairs', 'target_pairs'))
    ss, tt = graph_distance(phi[:n], phi[:n]), graph_distance(phi[n:], phi[n:])
    for ids, d, role, expected in ((source, ss, 'source', ps), (target, tt, 'target', pt)):
        seed_wl = seed_for(cfg['pair_sampling_salt'], 'B', split, case, role)
        pairs = local_pairs(ids, d, cfg['neighbors'], cfg['max_pairs'], seed_wl)
        if not np.array_equal(expected, pairs):
            raise ValueError(f'S8 {role} graph pairs changed')
    tau2, _ = pair_bandwidth(ss, ps, cfg['neighbors'], cfg['positive_distance'], cfg['block_size'])
    expected_tau = saved['diagnostics']['tau2']
    tol = plan['tolerances']['s8_anchor']
    if tau2 is None or expected_tau is None:
        if tau2 != expected_tau:
            raise ValueError('S8 pair bandwidth degeneracy changed')
        tau_error = 0.
    else:
        tau_error = check_close('tau2', tau2, expected_tau, tol)
    st = graph_distance(phi[:n], phi[n:])
    weights = scan_weights(len(ps), len(pt), lambda block: pair_distance(st, ps, pt[block]),
                           tau2, s8_mass, sharpness_specs(plan), cfg['block_size'])
    anchor = weights['gamma_1']
    check = dict(tau2=tau_error, qbar=check_close('qbar', anchor['qbar'], s8_mass, tol),
                 weights=check_close('gamma_1 weights', anchor['raw_mass'], saved['weights'], tol))
    return dict(split=split, case=case, source_ids=source, target_ids=target, pairs=ps, tau2=tau2,
                n_target_pairs=len(pt), s8_mass=s8_mass, scan=weights, anchors=check)


def geometry_path(folder, split, case):
    return folder / 'results/geometry' / f'{split}-{case}.json'


def cosine(a, b):
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / den, -1., 1.)) if den > 0. else None


def weight_diagnostics(w, y, pairs):
    total = w.sum()
    if not total:
        return dict(mass=0., tv=None, ess_fraction=None, top_10_mass=None, pair_diff_weight_fraction=None)
    i, j = pairs.T
    p = w / total
    count = int(np.ceil(len(p) / 10))
    return dict(mass=float(total), tv=float(.5 * np.abs(p - 1 / len(p)).sum()),
                ess_fraction=float(1 / (len(p) * (p @ p))),
                top_10_mass=float(np.sort(p)[-count:].sum()),
                pair_diff_weight_fraction=float(p[y[i] != y[j]].sum()))


def refit(data, y, pairs, w, optimizer, *, endpoint=False):
    aux = dict(node_weights=endpoint_weights(len(y), pairs, w)) if endpoint else dict(pairs=pairs, pair_weights=w)
    objective = Objective(data.z[data.source], data.base[data.source], y, data.rho, 1., **aux)
    theta, state = optimize(objective, data.theta_s, optimizer, inactive_auxiliary=not np.any(w))
    return theta, opt_summary(state)


def blind_sharpness(data, source_y, geometry, unit, plan, optimizer):
    """Only S8 fixed geometry and source labels determine every kernel refit."""
    if (data.roles['source'], data.roles['target']) != (geometry['source_ids'], geometry['target_ids']):
        raise ValueError('S8b blind geometry roster differs')
    pairs = np.asarray(geometry['pairs'], dtype=np.int64).reshape(-1, 2)
    uniform_update = data.theta_uniform - data.theta_s
    result = {}
    rng_seed = seed_for(plan['pair']['permutation_salt'], *unit.group, unit.seed)
    indices = np.random.default_rng(rng_seed).permutation(len(pairs))
    for name, _, _ in sharpness_specs(plan):
        scan = geometry['scan'][name]
        result[name] = {}
        for mass in plan['pair']['mass']:
            w = np.asarray(scan[mass], dtype=np.float64)
            weights = {'target_contrast': w, 'permuted_weight_pair': w[indices], 'endpoint_brier': w}
            control_results = {}
            for control in plan['pair']['controls']:
                endpoint = control == 'endpoint_brier'
                theta, status = refit(data, source_y, pairs, weights[control], optimizer, endpoint=endpoint)
                delta = theta - data.theta_s
                control_results[control] = dict(theta=theta, theta_shift=float(np.linalg.norm(delta)),
                                                cos_dt_du=cosine(delta, uniform_update), optimizer=status,
                                                prediction=residual_prediction(data, theta))
            result[name][mass] = dict(qbar=scan['qbar'], col_ess_fraction=scan['col_ess_fraction'],
                                      **weight_diagnostics(w, source_y, pairs), methods=control_results)
    return result


def pair_gradients(z, base, y, theta, pairs):
    i, j = pairs.T
    logit = base + z @ theta
    eps = probability_residual(logit, y)
    graph_grad = (expit(logit) * expit(-logit))[:, None] * z
    return 2 * (eps[i] - eps[j])[:, None] * (graph_grad[i] - graph_grad[j])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--split', required=True)
    parser.add_argument('--case', required=True)
    parser.add_argument('--output', type=Path, default=EXP_B)
    args = parser.parse_args()
    plan = load(EXP_B / 'configs/plan.json')
    item = prepare_geometry(FrozenS8.open(plan), args.split, args.case, plan)
    save(geometry_path(args.output, args.split, args.case), item)
    print('GEOMETRY', args.split, args.case, item['anchors'], flush=True)


if __name__ == '__main__':
    main()
