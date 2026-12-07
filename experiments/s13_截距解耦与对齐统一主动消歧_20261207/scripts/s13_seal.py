"""Bind and validate every blind artifact before granting any evaluation access."""
from dataclasses import dataclass
from io import BytesIO
import json
import math
import os

import numpy as np

from s10_blind import fusion_cut
from s9_math import fusion
from s11b_v2_hypotheses import groups_by_size
from s11b_v2_io import query_tag
from s11b_v2_oracle import QueryLedger, load_journal
from s13_engine import QUERIED, V2_ALIGNED_CONTROLS, cohorts, methods, native_query_key, paths_for, query_replay, updates_for
from s13_io import (SHA, canonical_path, check_digest, check_private, code_manifest, digest, encode,
                    private_file, publish, verify_pins)
from s13_oracle import OracleClient, audit_in_subprocess
from s13_replay import replay_all
from s13_update import direction_passes


@dataclass
class Snapshot:
    scores: np.ndarray
    metadata: dict
    roles: object
    answers: dict


def assert_external_digest(folder, expected):
    if not isinstance(expected, str) or not SHA.fullmatch(expected):
        raise PermissionError('Supply the original BLIND FREEZE SHA-256')
    path = canonical_path(folder, 'blind_manifest.json')
    raw = path.read_bytes()
    check_digest(digest(raw), expected, path)
    return json.loads(raw)


def _artifact(path, expected, *, private=False):
    if private:
        with private_file(path, os.O_RDONLY) as stream:
            before = check_private(path, stream)
            raw = stream.read()
            after = check_private(path, stream)
            if (before.st_ctime_ns, before.st_mtime_ns) != (after.st_ctime_ns, after.st_mtime_ns):
                raise PermissionError(f'Private receipt changed while reading {path}')
    else:
        raw = path.read_bytes()
    sha = digest(raw)
    if expected is not None:
        check_digest(sha, expected, path)
    return raw, sha


def _finite_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _cv_choice(rows, grid, eligible, min_gain_se, *, complete=False):
    keys = {f'{v:g}': v for v in grid}
    if not set(rows) <= set(keys) or (complete and set(rows) != set(keys)):
        raise PermissionError('Invalid CV candidate grid')
    accepted = []
    for key, row in rows.items():
        if (set(row) != {'gain', 'se'} or not _finite_number(row['gain'])
                or not _finite_number(row['se']) or row['se'] < 0.):
            raise PermissionError('Invalid CV gain or standard error')
        if keys[key] in eligible and row['gain'] > min_gain_se * row['se']:
            accepted.append((-row['gain'], keys[key]))
    return min(accepted)[1] if accepted else 0.


def _validate_committee(meta, unit, roles, plan):
    diag = meta['committee']
    cfg = plan['div']
    groups = groups_by_size(roles.a_sizes, roles.a, cfg['min_exact'], cfg['min_merged'])
    fields = {'group_sizes', 'components', 'delta_size', 'up_scale', 'seeds'}
    if unit.track == 1:
        fields.add('wl_zero_rows')
    if (set(diag) != fields or diag['group_sizes'] != [len(group) for group in groups]
            or diag['delta_size'] != meta['delta_size'] or diag['up_scale'] is not meta['up_scale']
            or type(diag['components']) is not int or not 1 <= diag['components'] <= cfg['pca']
            or set(diag['seeds']) != {str(seed) for seed in (0, *plan['div_seeds'])}
            or (unit.track == 1 and (type(diag['wl_zero_rows']) is not int
                                    or not 0 <= diag['wl_zero_rows'] <= len(roles.a)))):
        raise PermissionError('Committee grouping or seed diagnostics differ from the frozen configuration')
    for row in diag['seeds'].values():
        if set(row) != {'fallback_count', 'effective_classes', 'unique_heads', 'mean_abs_rank_corr'}:
            raise PermissionError('Incomplete committee seed receipt')
        for field, low, high in (('fallback_count', 0, cfg['heads']),
                                 ('effective_classes', 1, cfg['heads'] + 5),
                                 ('unique_heads', 1, cfg['heads'] + 5)):
            if type(row[field]) is not int or not low <= row[field] <= high:
                raise PermissionError(f'Invalid committee seed diagnostic {field}')
        corr = row['mean_abs_rank_corr']
        if corr is not None and (not _finite_number(corr) or not 0. <= corr <= 1. + 2. * np.finfo(float).eps):
            raise PermissionError('Invalid committee rank correlation')


def _validate_updates(meta, plan, upstream_updates):
    expected = {
        query_tag(method, k, seed): (query_tag(strategy, k, seed), method)
        for strategy, k, seed in cohorts(plan) for method in updates_for(strategy, seed)
    }
    if set(meta['updates']) != set(expected):
        raise PermissionError('Incomplete registered update diagnostics')
    reweight_keys = {query_tag(strategy, k, seed) for strategy, k, seed in cohorts(plan)
                     if strategy == 'ad_v2_query'}
    if set(meta['reweight']) != reweight_keys:
        raise PermissionError('Incomplete registered reweight diagnostics')
    beta_grid = upstream_updates['beta']
    mu_grid = upstream_updates['mu']
    min_gain_se = upstream_updates['min_gain_se']
    for key, row in meta['reweight'].items():
        minority = meta['query_audit'][key]['minority']
        if (set(row) != {'beta', 'beta_cv', 'kl', 'fallback', 'single_class', 'n_min', 'cv', 'influence_sd', 'full_kl'}
                or type(row['n_min']) is not int or row['n_min'] != minority or row['single_class'] is not (minority == 0)
                or row['beta'] not in beta_grid or row['beta_cv'] not in beta_grid
                or not _finite_number(row['beta']) or not _finite_number(row['beta_cv'])
                or row['beta'] not in (0., row['beta_cv']) or row['fallback'] is not (row['beta'] == 0.)
                or not _finite_number(row['kl']) or not _finite_number(row['influence_sd']) or row['influence_sd'] < 0.
                or not 0. <= row['kl'] <= upstream_updates['kl']
                or (row['beta'] == 0. and row['kl'] != 0.)
                or (minority < 2 and (row['beta'] != 0. or row['beta_cv'] != 0.))):
            raise PermissionError(f'Invalid reweight or guarded fallback diagnostics for {key}')
        grid = {f'{b:g}': b for b in beta_grid if minority >= 2 and b > 0.}
        full_kl = row['full_kl']
        if (set(full_kl) != set(grid) or any(not _finite_number(kl) or kl < 0. for kl in full_kl.values())
                or (row['beta'] > 0. and row['kl'] != full_kl[f"{row['beta']:g}"])):
            raise PermissionError(f'Invalid full-query reweight KL grid for {key}')
        eligible = {grid[b] for b, kl in full_kl.items() if kl <= upstream_updates['kl']}
        if row['beta_cv'] != _cv_choice(row['cv'], grid.values(), eligible, min_gain_se, complete=True):
            raise PermissionError(f'Reweight step contradicts its CV gain diagnostics for {key}')
    for key, stat in meta['updates'].items():
        cohort, method = expected[key]
        minority = meta['query_audit'][cohort]['minority']
        if (type(stat['fallback']) is not bool or stat['single_class'] is not (minority == 0)
                or (method not in QUERIED and (type(stat.get('n_min')) is not int or stat['n_min'] != minority))):
            raise PermissionError(f'Update diagnostics differ from the queried class counts for {key}')
        if method in QUERIED and minority == 0 and not stat['fallback']:
            raise PermissionError(f'Single-class DFR must use the frozen fixed-fusion fallback for {key}')
        if '_unified' in method:
            weights = np.asarray(stat['weights'])
            width = 11 if method == 'ad_v3_unified_no_reweight' else 12
            if (weights.shape != (width,) or weights.dtype.kind not in 'fiu'
                    or np.any(weights < 0.) or not np.isclose(weights.sum(), 1., atol=1e-9, rtol=0.)
                    or not math.isfinite(stat['bias']) or stat['oof_reverted'] is not (minority < 2)):
                raise PermissionError(f'Invalid simplex diagnostics for {key}')
            prior = np.zeros(width)
            prior[2] = .5 if meta['up_scale'] else 1.
            prior[3] = .5 if meta['up_scale'] else 0.
            is_frozen = np.allclose(weights, prior, atol=1e-12, rtol=0.) and stat['bias'] == 0.
            if stat['fallback'] is not bool(is_frozen) or (minority == 0 and stat['bias'] != 0.):
                raise PermissionError(f'Simplex fallback differs from its frozen prior or zero intercept for {key}')
            direction = ('ad_v2_dir_anchored' if method in ('ad_v2_unified', *V2_ALIGNED_CONTROLS)
                         else 'ad_v3_dir_platt')
            direction_key = direction + key.removeprefix(method)
            beta = 0. if method.endswith('_no_reweight') else meta['reweight'][cohort]['beta']
            if stat['mu_star'] != meta['updates'][direction_key]['mu'] or stat['beta_star'] != beta:
                raise PermissionError(f'Simplex diagnostics disagree with their directional/reweight fits for {key}')
        if method.startswith(('ad_v2_dir_', 'ad_v3_dir_')):
            max_mu = (0., .25, 1.)[minority] if minority < 3 else max(mu_grid)
            for field in ('mu', 'mu_cv'):
                if not _finite_number(stat[field]) or stat[field] not in mu_grid or stat[field] > max_mu:
                    raise PermissionError(f'Invalid guarded directional step for {key}')
            grid = [m for m in mu_grid if 0. < m <= max_mu]
            if (stat['fallback'] is not (stat['mu'] == 0.) or stat['mu'] not in (0., stat['mu_cv'])
                    or stat['max_mu'] != max_mu):
                raise PermissionError(f'Inconsistent directional fallback for {key}')
            eligible = grid
            if method.startswith('ad_v3_dir_'):
                calibrations = stat['calibration']
                affine = stat['affine_folds']
                directional = stat['direction_cv']
                if len(calibrations) != (0 if minority == 0 else 3):
                    raise PermissionError(f'Incomplete directional CV calibration for {key}')
                if (set(affine) != set(stat['cv']) or set(directional) != set(stat['cv'])
                        or any(type(n) is not int or not 0 <= n <= len(calibrations) for n in affine.values())
                        or any(n == len(calibrations) and directional[mu] != dict(gain=0., se=0.)
                               for mu, n in affine.items())):
                    raise PermissionError(f'Invalid affine-only CV fold diagnostics for {key}')
                _cv_choice(stat['cv'], grid, (), min_gain_se)
                _cv_choice(directional, grid, (), min_gain_se)
                eligible = {mu for mu in grid if f'{mu:g}' in directional
                            and direction_passes(directional[f'{mu:g}'], min_gain_se)}
                for calibration in calibrations:
                    slope = calibration['slope']
                    if (set(calibration) != {'slope', 'shift'} or not _finite_number(slope)
                            or not _finite_number(calibration['shift']) or slope < 0.
                            or (method == 'ad_v3_dir_intercept' and slope != 1.)):
                        raise PermissionError(f'Invalid zero-point slope for {key}')
            if stat['mu_cv'] != _cv_choice(stat['cv'], grid, eligible, min_gain_se):
                raise PermissionError(f'Directional step contradicts its CV gain diagnostics for {key}')


def _validate_receipts(meta, schedule, journal, roles, unit, registry):
    plan = registry.plan
    frozen = query_replay(registry, unit)
    expected = [(query_tag(strategy, k, seed), k, frozen[native_query_key(unit, strategy, k, seed)])
                for strategy, k, seed in cohorts(plan)]
    if schedule != [dict(key=key, rounds=[k], first=ids) for key, k, ids in expected]:
        raise PermissionError('Query registration differs from frozen IDs, rounds, or budgets')
    ledger = QueryLedger(roles.grant, schedule)
    for row in load_journal(BytesIO(journal)):
        ledger.commit(row)
    audited = ledger.audit()
    answers = {key: ledger.entries[key, 0]['labels'] for key, _, _ in expected}
    expected_audit = {key: dict(positives=audited[key][0]['positives'],
                                minority=min(sum(answers[key]), k - sum(answers[key])))
                      for key, k, _ in expected}
    if meta['query_audit'] != expected_audit:
        raise PermissionError('Blind query statistics disagree with committed receipts')
    return {key: (row[0]['ids'], answers[key]) for key, row in audited.items()}


def _validate_predictions(raw, metadata, roles, frozen, anchor_atol):
    ref_ids, wl_a, wl_h = frozen.ids, frozen.wl_a, frozen.wl_h
    slots = metadata['methods']
    fields = dict(A_ids=roles.a, H_ids=roles.h, H_sizes=roles.h_sizes, Q5=roles.q5, A_reference_ids=ref_ids)
    expected = set(fields) | {'score', 'logit', 'single_a_reference', 'fusion_a_columns', 'fusion_h_columns'}
    with np.load(BytesIO(raw), allow_pickle=False) as arrays:
        if len(arrays.files) != len(expected) or set(arrays.files) != expected:
            raise PermissionError('Unexpected blind prediction arrays')
        for key, reference in fields.items():
            if arrays[key].dtype.kind not in 'iu' or not np.array_equal(arrays[key], reference):
                raise PermissionError(f'Blind prediction roster differs for {key}')
        scores, logits = (arrays[key] for key in ('score', 'logit'))
        if (scores.ndim != 2 or scores.shape != logits.shape or scores.shape[1] != len(roles.h)
                or not len(roles.h) or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (scores, logits))):
            raise PermissionError('Invalid score or logit array')
        if any(type(slot) is not int for slot in slots.values()) or set(slots.values()) != set(range(len(scores))):
            raise PermissionError('Invalid blind method slot inventory')
        single = sorted(name for name in slots if name.endswith('__single'))
        refs = arrays['single_a_reference']
        if (refs.shape != (len(single), len(ref_ids)) or refs.dtype != np.float64
                or not np.isfinite(refs).all()):
            raise PermissionError('Invalid paired A rank reference matrix')
        _validate_fusion_columns(metadata, arrays, refs, scores, single, len(ref_ids), len(roles.h))
        fixed = 'fixed_fusion__K0__R0__single'
        fixed_reference, fixed_slot = refs[single.index(fixed)], slots[fixed]
        anchor_reference, anchor_h, _ = frozen.zero['dir_source_anchor|S']
        for name, reference in zip(single, refs, strict=True):
            paired = name.removesuffix('__single') + '__wl'
            method = name.split('__')[0]
            slot = slots[name]
            if method in frozen.zero:
                a_zero, h_zero, logit_zero = frozen.zero[method]
                if not (np.array_equal(reference, a_zero) and np.array_equal(scores[slot], h_zero)
                        and np.array_equal(logits[slot], logit_zero)):
                    raise PermissionError(f'Zero-budget A reference or H scores differ from the frozen {method}')
            is_dfr = method in ('random_dfr', 'simatta_dfr')
            if is_dfr and metadata['updates'][name.removesuffix('__single')]['fallback']:
                if not (np.array_equal(reference, fixed_reference)
                        and np.array_equal(scores[slot], scores[fixed_slot])
                        and np.array_equal(logits[slot], logits[fixed_slot])):
                    raise PermissionError(f'DFR fallback differs from the frozen rank fusion for {name}')
            elif method not in ('wl_raw', 'fixed_fusion') and not np.array_equal(scores[slot], logits[slot]):
                raise PermissionError(f'Single-view score differs from its registered logit for {name}')
            if method.startswith(('ad_v2_dir_', 'ad_v3_dir_')) and metadata['updates'][name.removesuffix('__single')]['mu'] == 0.:
                if (not np.allclose(scores[slot], anchor_h, atol=anchor_atol, rtol=0.)
                        or not np.allclose(reference, anchor_reference, atol=anchor_atol, rtol=0.)):
                    raise PermissionError(f'Directional fallback differs from the frozen source anchor for {name}')
            rank = fusion(scores[slot], wl_h, reference, wl_a)
            paired_slot = slots[paired]
            if not np.array_equal(rank, scores[paired_slot]):
                raise PermissionError(f'Paired WL score disagrees with its sealed A reference for {name}')
            if frozen.gine_a is not None and metadata['unit']['dataset'] == 'Mutagenicity':
                rank_a = fusion(reference, wl_a, reference, wl_a)
                cut = fusion_cut(rank_a, reference, ref_ids, frozen.gine_a)[0]
                expected_logit = frozen.alpha * (rank - cut)
            else:
                expected_logit = frozen.alpha * rank + frozen.intercept
            if not np.array_equal(expected_logit, logits[paired_slot]):
                raise PermissionError(f'Paired WL logit differs from the frozen calibration for {name}')
        return scores


def _validate_fusion_columns(metadata, arrays, refs, scores, single, n_a, n_h):
    keys = {key for key in metadata['updates'] if '_unified' in key}
    slots = metadata['fusion_columns']
    if set(slots) != keys:
        raise PermissionError('Incomplete unified fusion column inventory')
    a, h = (arrays[name] for name in ('fusion_a_columns', 'fusion_h_columns'))
    if any(v.ndim != 2 or v.dtype != np.float64 or not np.isfinite(v).all() for v in (a, h)):
        raise PermissionError('Invalid unified fusion input array')
    n = len(a)
    if a.shape != (n, n_a) or h.shape != (n, n_h):
        raise PermissionError('Unified fusion input rosters differ')
    if any(type(slot) is not int for row in slots.values() for slot in row):
        raise PermissionError('Invalid unified fusion column slot')
    if {slot for row in slots.values() for slot in row} != set(range(n)):
        raise PermissionError('Unified fusion column slots differ from the sealed inventory')
    for key, columns in slots.items():
        fit = metadata['updates'][key]
        weight, bias = np.asarray(fit['weights']), fit['bias']
        tag = key + '__single'
        if len(columns) != len(weight):
            raise PermissionError(f'Unified fusion column count differs for {key}')
        for matrix, observed in ((a, refs[single.index(tag)]), (h, scores[metadata['methods'][tag]])):
            replay = np.ascontiguousarray(matrix[columns].T) @ weight + bias
            if not np.allclose(replay, observed, atol=1e-12, rtol=1e-12):
                raise PermissionError(f'Unified fusion parameters disagree with the sealed predictions for {key}')


def base_manifest(folder, registry):
    return dict(schema=1, independent_test=False, diagnostic_only=True, code=code_manifest(folder),
                upstream=registry.plan['pins'], units=[u.row() for u in registry.units])


def preflight(folder, registry, prior=None, *, retain=True, jobs=1):
    verify_pins(registry.plan)
    registry.open_features()
    doc = base_manifest(folder, registry)
    paths = {path.relative_to(folder).as_posix() for u in registry.units for path in paths_for(folder, u)}
    previous = None if prior is None else prior.get('files')
    if prior is not None and (not isinstance(previous, dict) or set(previous) != paths
                              or prior != dict(doc, files=previous)):
        raise PermissionError('Blind manifest differs from the complete code, config, or unit registry')
    snapshot, hashes, audit_requests, replay_queue = {}, {}, [], []
    for unit in registry.units:
        try:
            data = []
            for i, path in enumerate(paths_for(folder, unit)):
                rel = path.relative_to(folder).as_posix()
                expected = None if previous is None else previous[rel]
                if previous is not None and (not isinstance(expected, str) or not SHA.fullmatch(expected)):
                    raise PermissionError(f'Invalid blind file pin for {rel}')
                raw, sha = _artifact(path, expected, private=i == 3)
                data.append(raw)
                hashes[rel] = sha
            prediction, meta, schedule, journal = data
            meta, schedule = json.loads(meta), json.loads(schedule)
            if set(meta) != {'unit', 'methods', 'fusion_columns', 'query_audit', 'updates', 'reweight', 'committee', 'rho',
                             'delta_size', 'up_scale'} or meta['unit'] != unit.row():
                raise PermissionError('Blind unit metadata registration differs')
            if (not math.isfinite(meta['rho']) or meta['rho'] <= 0. or not math.isfinite(meta['delta_size'])
                    or meta['up_scale'] is not (meta['delta_size'] > 0.)):
                raise PermissionError('Invalid blind source fit or direction diagnostics')
            # Reject NaN/Infinity anywhere in the diagnostics, including nested CV records.
            encode(meta)
            if set(meta['methods']) != set(methods(registry.plan, unit)):
                raise PermissionError('Incomplete or extra blind method grid')
            roles = registry.roles(unit)
            frozen = registry.prediction_reference(unit, roles)
            if meta['rho'] != frozen.rho or meta['delta_size'] != frozen.delta_size:
                raise PermissionError('Source ridge or size direction differs from the frozen references')
            upstream = registry.upstream[unit.track]
            _validate_committee(meta, unit, roles, upstream)
            answers = _validate_receipts(meta, schedule, journal, roles, unit, registry)
            _validate_updates(meta, registry.plan, upstream['updates'])
            scores = _validate_predictions(prediction, meta, roles, frozen, registry.upstream[1]['parity'])
            journal_path = paths_for(folder, unit)[-1]
            request = OracleClient(registry.active_channel(unit, roles), roles.grant, schedule, journal_path,
                                   folder, unit=unit.name)
            answer_digest = digest(encode({key: labels for key, (_, labels) in answers.items()}))
            audit_requests.append((request.init, answer_digest))
            pred_path = paths_for(folder, unit)[0]
            replay_queue.append((unit, roles, pred_path, hashes[pred_path.relative_to(folder).as_posix()], meta, answers))
            if retain:
                snapshot[unit.name] = Snapshot(scores, meta, roles, answers)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            raise PermissionError(f'Invalid blind artifacts for {unit.name}: {error}') from error
    audit_in_subprocess(audit_requests)
    replay_all(registry, replay_queue, jobs)
    return dict(doc, files=hashes), snapshot


def freeze(folder, registry, jobs=1):
    path = canonical_path(folder, 'blind_manifest.json')
    if path.exists():
        raise PermissionError('Blind artifacts are already sealed')
    doc, _ = preflight(folder, registry, retain=False, jobs=jobs)
    raw = encode(doc)
    publish(path, raw)
    return digest(raw)
