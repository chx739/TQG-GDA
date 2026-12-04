"""Blind geometry and residual adaptation across the registered experiment matrix."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import hashlib

import numpy as np

from access import Archive, read_source
from common import EXP, S7_RUN, Unit, lambda_key, load, save, seed_for, sha, suite_methods
from features import FeatureRows, Inputs, geometry_graphs, model_paths
from residual import (Objective, Standardizer, endpoint_weights, fit_source, fit_temperature,
                      infer, optimize, order_by, prediction, probability_residual, ranking,
                      reference_values)
from wl_geometry import Geometry, build_geometry


@dataclass(frozen=True)
class Roles:
    source: list
    calibration: list
    target: list
    evaluation: list
    validation: list


def roles_for(archive, unit, model_roles):
    allowed = archive.allowed_source(unit.split)
    source = [i for i in model_roles['train'] if i in allowed]
    cal = [i for i in model_roles['cal'] if i in allowed]
    val = [i for i in model_roles['val'] if i in allowed]
    if (cal != model_roles['cal'] or unit.track == 'B'
            and (val != model_roles['val'] or source != model_roles['train'])):
        raise ValueError('Frozen calibration or Track B source contains globally held graph')
    if unit.track == 'A' and cal != val:
        raise ValueError('Track A calibration must use the retained historical validation fold')
    target = archive.expected(unit.split, unit.case, 'A')
    held = archive.expected(unit.split, unit.case, 'H')
    if model_roles['targets'][unit.case] != {'A': target, 'H': held}:
        raise ValueError('Frozen target rosters differ from the archive')
    ids = source + cal + target + held
    if len(set(ids)) != len(ids) or len(val) != len(set(val)):
        raise ValueError('Duplicate or overlapping adaptation roles')
    return Roles(source, cal, target, held, val)


def stratify_calibration(ids, labels, plan):
    """Hash order within classes, with largest remainders enforcing the exact fold size."""
    by_class = [[gid for gid in ids if labels[gid] == y] for y in (0, 1)]
    quotas = np.asarray([len(group) for group in by_class]) * plan['fit_fraction']
    counts = np.floor(quotas).astype(int)
    n_extra = plan['fit_count'] - counts.sum()
    if not 0 <= n_extra <= len(counts) or len(ids) != plan['fit_count'] + plan['val_count']:
        raise ValueError('Unexpected unseen-source calibration count')
    counts[np.argsort(-(quotas - counts), kind='stable')[:n_extra]] += 1

    def split_key(gid):
        return hashlib.sha256(f'{plan["salt"]}\0{gid}'.encode()).digest(), gid

    selected = {gid for class_ids, count in zip(by_class, counts, strict=True)
                for gid in sorted(class_ids, key=split_key)[:count]}
    fit, val = [gid for gid in ids if gid in selected], [gid for gid in ids if gid not in selected]
    if len(fit) != plan['fit_count'] or len(val) != plan['val_count']:
        raise ValueError('Unexpected stratified calibration split')
    return fit, val


def unseen_roles(archive, unit, roles, plan):
    labels = read_source(archive, unit.split, roles.calibration)
    fit, val = stratify_calibration(roles.calibration, labels, plan['sensitivity']['unseen'])
    return Roles(roles.validation + fit, val, roles.target, roles.evaluation, roles.validation)


def geometry_key(unit, plan):
    scope = plan['tracks'][unit.track]['geometry_scope']
    if (unit.track, scope) == ('B', 'direction'):
        return unit.group
    if (unit.track, scope) == ('A', 'seed'):
        return (*unit.group, unit.seed)
    raise ValueError(f'Geometry scope differs from registration for track {unit.track}')


def group_path(folder, key, variant):
    return folder / 'results/run-001/geometry' / ('-'.join(map(str, (*key, variant))) + '.json')


def unit_path(folder, unit):
    return folder / 'results/run-001/units' / (unit.name + '.json')


def geometry_stage(folder, group, archive, plan):
    track, split, case = group
    receipts = Inputs(archive)
    rosters = defaultdict(list)
    for seed in plan['seeds']:
        unit = Unit(track, split, case, seed)
        path, model = archive.s7_model(track, split, seed)
        receipts.record(path, archive.s7_member(path))
        rosters[geometry_key(unit, plan)].append((unit, roles_for(archive, unit, model['roles'])))
    for key, members in rosters.items():
        first, roles = members[0]
        if any(roles != other for _, other in members[1:]):
            raise ValueError(f'Shared structure role IDs differ across seeds for {group}')
        variants = {'main': roles}
        if 'B_unseen_source' in suite_methods(plan, first):
            variants['B_unseen_source'] = unseen_roles(archive, first, roles, plan)
        for variant, selected in variants.items():
            records = geometry_graphs(archive, receipts, split, case, first.seed,
                                      selected.source, selected.target)
            geometry = build_geometry(selected.source, selected.target, records, group, plan['geometry'])
            save(group_path(folder, key, variant), dict(key=key, variant=variant,
                 seeds=[member.seed for member, _ in members], assets=receipts.hashes, geometry=asdict(geometry)))
        print('GEOMETRY', *key, flush=True)


def load_geometry(path):
    item = load(path)['geometry']
    for key in ('source_pairs', 'target_pairs'):
        item[key] = np.asarray(item[key], dtype=np.int64).reshape((-1, 2))
    for key in ('weights', 'graph_weights', 'q'):
        item[key] = np.asarray(item[key], dtype=np.float64)
    return Geometry(**item)


def auxiliary_weights(y, geometry, unit, plan):
    pairs = geometry.source_pairs
    w, qbar = geometry.weights, geometry.diagnostics['qbar']
    i, j = pairs.T
    different = y[i] != y[j]
    uniform = np.full(len(w), qbar / len(w)) if len(w) else np.zeros(0)
    rng = np.random.default_rng(seed_for(plan['geometry']['permutation_salt'], *unit.group, unit.seed))
    weights = {
        'target_contrast': dict(pairs=pairs, pair_weights=w),
        'uniform_pair': dict(pairs=pairs, pair_weights=uniform),
        'permuted_weight_pair': dict(pairs=pairs, pair_weights=rng.permutation(w)),
        'same_class_pair': dict(pairs=pairs, pair_weights=w * ~different),
        'diff_class_pair': dict(pairs=pairs, pair_weights=w * different),
        'endpoint_brier': dict(node_weights=endpoint_weights(len(y), pairs, w)),
        'graph_kernel_brier': dict(node_weights=geometry.graph_weights),
    }
    if abs(uniform.sum() - qbar) >= 1e-12 or abs(weights['endpoint_brier']['node_weights'].sum() - 2 * qbar) >= 1e-12:
        raise ValueError('Control weight mass differs')
    return weights, dict(pair_diff_fraction=float(np.mean(different)) if len(w) else None,
                         pair_diff_weight_fraction=float(w[different].sum() / qbar) if qbar else None)


def _optimizer_summary(state):
    fields = ('converged', 'status', 'nit', 'nfev', 'grad_inf_norm', 'obj_start', 'obj_end',
              'aux_start', 'aux_end', 'failed_searches')
    return dict({key: state[key] for key in fields}, history_len=len(state['history']))


def fit_bundle(features, roles, labels, geometry, reference, representation, unit, plan, requests):
    """Fit one shared source model and its registered controls using source labels only."""
    if (geometry.source_ids, geometry.target_ids) != (roles.source, roles.target):
        raise ValueError('Geometry roster differs from supervised roles')
    if set(labels) != set(roles.source + roles.calibration):
        raise ValueError('Unexpected label grant for adaptation')
    source = features.indices(roles.source)
    cal = features.indices(roles.calibration)
    held = features.indices(roles.evaluation)
    rank, base_action, cut = reference_values(reference, features.ids, features.gine, features.wl)
    y = np.asarray([labels[i] for i in roles.source], dtype=np.float64)
    y_cal = np.asarray([labels[i] for i in roles.calibration], dtype=np.float64)
    temperature = fit_temperature(rank[cal] - cut, y_cal, plan['temperature'])
    alpha = temperature['alpha']
    base = alpha * (rank - cut)
    hidden = getattr(features, representation)
    scaling = Standardizer.fit(hidden[source], plan['representations']['min_std'])
    z = scaling.transform(hidden)
    best, trials = fit_source(z[source], base[source], y, z[cal], base[cal], y_cal, plan)
    theta_s, rho = best['theta'], best['rho']
    weights, class_stats = auxiliary_weights(y, geometry, unit, plan)
    pair_obj = Objective(z[source], base[source], y, rho, 1., **weights['target_contrast'])
    g, w, r = features.gine[held], features.wl[held], rank[held]
    ids = roles.evaluation
    budget = int((g > 0).sum())
    main = {
        'gine': prediction(g, g, (g > 0).astype(np.int8), order_by(ids, g), budget),
        'wl': prediction(w, w, (w > 0).astype(np.int8), order_by(ids, w), budget),
        'fixed_fusion': prediction(r, base[held], base_action[held], order_by(ids, r, gine=g), budget),
    }
    predictions, fits = {}, {}
    for method, strength in dict.fromkeys(requests):
        if method in main:
            predictions[method, strength] = main[method]
            continue
        if method == 'source_residual':
            theta, state = theta_s, best['optimizer']
        else:
            aux = weights[method]
            objective = Objective(z[source], base[source], y, rho, strength, **aux)
            active = strength > 0 and np.any(aux.get('pair_weights', aux.get('node_weights')))
            theta, state = optimize(objective, theta_s, plan['optimizer'], inactive_auxiliary=not active)
        score, natural = infer(theta, z[held], alpha, r, cut, base_action[held])
        predictions[method, strength] = prediction(score, score, natural,
                                                   order_by(ids, score, rank=r, gine=g), budget)
        fits[method, strength] = dict(theta=theta, optimizer=_optimizer_summary(state),
                                     theta_norm=np.linalg.norm(theta),
                                     theta_shift=np.linalg.norm(theta - theta_s),
                                     target_pair_loss=pair_obj(theta)[2])
    diagnostics = dict(reference=reference, t0=cut, temperature=temperature, representation=representation,
                       standardization=asdict(scaling), d_eff=z.shape[1], rho=rho,
                       rho_trials=[dict(trial, optimizer=_optimizer_summary(trial['optimizer']))
                                   for trial in trials],
                       n_source=len(source), n_calibration=len(cal),
                       source_residual_mean_zero=np.abs(probability_residual(base[source], y)).mean(),
                       source_residual_mean_fitted=np.abs(probability_residual(
                           base[source] + z[source] @ theta_s, y)).mean(),
                       source_pair_loss=pair_obj(theta_s)[2], theta_source_norm=np.linalg.norm(theta_s),
                       **class_stats)
    return predictions, fits, diagnostics


def frozen_reference(archive, unit, roles, features, assets):
    decision_path = S7_RUN / 'decisions' / (unit.name + '.json')
    decision = assets.read(decision_path, archive.s7_member(decision_path))
    ref = decision['reference']
    ref_ids = decision['reference_ids']
    if (decision['H'] != roles.evaluation or set(ref_ids) - set(roles.target)
            or sorted(ref_ids + decision['judge_ids']) != sorted(roles.target)):
        raise ValueError('S7 reference/held roster mismatch')
    ix = features.indices(ref_ids)
    if ranking.fit_reference(ref_ids, features.gine[ix], features.wl[ix]) != ref:
        raise ValueError('S7 canonical scores cannot reproduce frozen reference')
    return ref


def adapt_unit(folder, unit, archive, plan, *, geometry_cache=None):
    assets = Inputs(archive)
    _, model = archive.s7_model(unit.track, unit.split, unit.seed)
    roles = roles_for(archive, unit, model['roles'])
    path, receipt_path = model_paths(folder, unit.split, unit.seed, unit.track)
    features, receipt = FeatureRows.load(path), load(receipt_path)
    if (receipt['track'], receipt['split'], receipt['seed'], receipt['cases']) != (
            unit.track, unit.split, unit.seed, plan['splits'][unit.split]):
        raise ValueError('Incorrect feature-stage receipt')
    reference = frozen_reference(archive, unit, roles, features, assets)
    variants = suite_methods(plan, unit)
    core = [(method, plan['lambda_default']) for method in variants['main']]
    sweep = [(method, strength) for strength in plan['lambda_grid'] if lambda_key(strength) in variants
             for method in plan['sensitivity']['lambda_methods']]
    source_labels = read_source(archive, unit.split, roles.source + roles.calibration)
    geometry_cache = {} if geometry_cache is None else geometry_cache
    key = geometry_key(unit, plan)

    def geometry_for(variant):
        path = group_path(folder, key, variant)
        if path not in geometry_cache:
            geometry_cache[path] = load_geometry(path)
        return geometry_cache[path]

    primary = plan['representations']['primary']
    predictions, fits, diagnostics = fit_bundle(features, roles, source_labels, geometry_for('main'),
                                                reference, primary, unit, plan, core + sweep)

    def take(methods, strength, predictions, fits):
        return dict(methods={m: predictions[m, strength] for m in methods},
                    fits={m: fits[m, strength] for m in methods if (m, strength) in fits})

    suites = dict(main=take(variants['main'], plan['lambda_default'], predictions, fits))
    suites['main']['source'] = diagnostics
    for name, methods in variants.items():
        if name == 'main':
            continue
        if name.startswith('lambda_sweep/'):
            suites[name] = take(methods, float(name.split('/')[1]), predictions, fits)
            continue
        selected, selected_labels = roles, source_labels
        ref, rep, variant = reference, primary, 'main'
        if name == 'full_A_ref':
            ix = features.indices(roles.target)
            ref = ranking.fit_reference(roles.target, features.gine[ix], features.wl[ix])
        elif name == 'rep_256':
            rep = plan['representations']['sensitivity']
        elif name == 'B_unseen_source':
            selected, variant = unseen_roles(archive, unit, roles, plan), name
            selected_labels = read_source(archive, unit.split, selected.source + selected.calibration)
        else:
            raise ValueError(f'Unknown sensitivity {name}')
        strength = plan['lambda_default']
        pred, fit, stats = fit_bundle(features, selected, selected_labels, geometry_for(variant),
                                      ref, rep, unit, plan, [(m, strength) for m in methods])
        suites[name] = dict(**take(methods, strength, pred, fit), source=stats, roles=asdict(selected))

    save(unit_path(folder, unit), dict(unit=asdict(unit), ids=roles.evaluation, roles=asdict(roles),
         suites=suites, assets=assets.hashes, feature_sha256=sha(path), feature_receipt_sha256=sha(receipt_path)))
    print('BLIND', unit.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('geometry', 'adapt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--track', required=True, choices=('A', 'B'))
    parser.add_argument('--split', required=True, choices=('node', 'edge'))
    parser.add_argument('--case', required=True)
    args = parser.parse_args()
    plan = load(EXP / 'configs/plan.json')
    archive = Archive.open()
    group = (args.track, args.split, args.case)
    if args.case not in plan['splits'][args.split]:
        raise ValueError('Unregistered direction')
    if args.stage == 'geometry':
        geometry_stage(args.output, group, archive, plan)
    else:
        cache = {}
        for seed in plan['seeds']:
            adapt_unit(args.output, Unit(*group, seed), archive, plan, geometry_cache=cache)


if __name__ == '__main__':
    main()
