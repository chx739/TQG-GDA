"""Replay S13 directional evidence and assembly before evaluating any H labels."""
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO

import numpy as np

from s11b_v2_io import query_tag, rng_for
from s11b_v2_update import ActiveFits, Margins, dfr, fold_out, minority_count, simplex, smooth
from s13_io import read_bound
from s13_update import TargetAffine, direction_evidence, legacy_fold_margins, numerical_affine


def replay_direction(fits, rows, labels, folds, mode):
    source = fits.an
    _, evidence = direction_evidence(source, fits.uniform, fits.cfg, rows, labels, folds, mode)
    proposed = evidence['mu_cv']
    if proposed > 0.:
        fitted = source.solve(fits.uniform, rows, labels, proposed)
        if fitted is not None:
            margins = source.margins(fitted)
            if not numerical_affine(margins.la, TargetAffine(source)(fitted, source.base_a)):
                return margins, dict(evidence, mu=proposed, fallback=False)
    return Margins.logits(source.base_a, source.base_h), dict(evidence, mu=0., fallback=True)


def _assert_scores(expected, actual, label):
    if expected.shape != actual.shape or not np.allclose(expected, actual, atol=1e-12, rtol=1e-12):
        raise PermissionError(f'Independent replay differs for {label}')


def _aligned(values_a, values, clip):
    reference = np.clip(values_a, -clip, clip)
    return (np.clip(values, -clip, clip) - reference.mean(axis=0)) / (reference.std(axis=0) + 1e-8)


def _fusion_inputs(fits, hyp, rows, labels, nested, full_direction, full_rw):
    few = minority_count(labels) < 2
    if few:
        full_direction = Margins.logits(fits.an.base_a, fits.an.base_h)
        full_rw = Margins.logits(fits.rw.base_a, fits.rw.base_h)
    a = np.column_stack((hyp['logit_a'], full_direction.la, full_rw.la))
    h = np.column_stack((hyp['logit_h'], full_direction.lh, full_rw.lh))
    full_a, full_h = _aligned(a, a, fits.clip), _aligned(a, h, fits.clip)
    q = full_a[rows].copy()
    if not few:
        for va, direction, rw in nested:
            held = rows[va]
            q[va, -2] = _aligned(direction.la, direction.la[held], fits.clip)
            q[va, -1] = _aligned(rw.la, rw.la[held], fits.clip)
    prior = np.zeros(a.shape[1])
    prior[2] = .5 if fits.data.up_scale else 1.
    prior[3] = .5 if fits.data.up_scale else 0.
    return q, full_a, full_h, prior


def _check_fusion(case, arrays, meta, labels, ref_rows, fits, inputs):
    q, a, h, prior = inputs
    diag = meta['updates'][case]
    weights, bias, _ = simplex(q, labels, fits.cfg['tau_uni'], prior)
    cols = meta['fusion_columns'][case]
    _assert_scores(a[ref_rows], arrays['fusion_a_columns'][cols].T, f'{case} unlabeled A alignment')
    _assert_scores(h, arrays['fusion_h_columns'][cols].T, f'{case} H logits')
    _assert_scores(np.r_[weights, bias], np.r_[diag['weights'], diag['bias']], f'{case} fold-local simplex')
    slot = meta['methods'][case + '__single']
    _assert_scores(h @ weights + bias, arrays['score'][slot], f'{case} simplex prediction')


def _check_active(case, arrays, meta, reference, ref_rows, margins, diagnostics):
    expected = {key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in diagnostics.items()}
    if meta['updates'][case] != expected:
        raise PermissionError(f'Independent replay differs for {case} fit diagnostics')
    slot = meta['methods'][case + '__single']
    _assert_scores(margins.h, arrays['score'][slot], f'{case} H predictions')
    _assert_scores(margins.lh, arrays['logit'][slot], f'{case} H logits')
    _assert_scores(margins.a[ref_rows], reference, f'{case} A predictions')


def _case_replay(registry, unit, roles, committees, fits, arrays, ref_rows, meta, answers, baseline):
    plan = registry.upstream[unit.track]
    id_to_row = {gid: i for i, gid in enumerate(roles.a.tolist())}
    single = sorted(k.removesuffix('__single') for k in meta['methods'] if k.endswith('__single'))
    references = dict(zip(single, arrays['single_a_reference'], strict=True))

    def fold(rows, labels):
        if minority_count(labels) == 0:
            return None
        return fold_out(labels, rng_for(plan, unit.name, 'label-folds', *roles.a[rows].tolist()))

    for key, (ids, response) in answers.items():
        query, budget, seed = key.split('__')
        budget, seed = int(budget[1:]), int(seed[1:])
        order = np.argsort(ids, kind='stable')
        rows = np.asarray([id_to_row[ids[i]] for i in order])
        labels = np.asarray(response, dtype=np.int64)[order]
        if query in ('random', 'simatta'):
            case = query_tag(query + '_dfr', budget, seed)
            p, diag = dfr(fits.data, rows, labels, fits.cfg['dfr_rho'], baseline)
            _check_active(case, arrays, meta, references[case], ref_rows, p, diag)
            continue

        parts = fold(rows, labels)
        v2 = fits.dir_anchored(rows, labels, parts)
        case = query_tag('ad_v2_dir_anchored', budget, seed)
        _check_active(case, arrays, meta, references[case], ref_rows, *v2[:2])
        directions = {}
        for mode in (('platt',) if seed else ('intercept', 'platt')):
            case = query_tag('ad_v3_dir_' + mode, budget, seed)
            prediction, expected = replay_direction(fits, rows, labels, parts, mode)
            _check_active(case, arrays, meta, references[case], ref_rows, prediction, expected)
            directions[mode] = prediction

        reweight = fits.reweight(rows, labels, parts)
        rw, rw_diag, _ = reweight
        full_kl = {}
        if minority_count(labels) >= 2:
            impact = fits.impact(rows, labels)
            full_kl = {f'{b:g}': smooth(impact, b)[1] for b in fits.cfg['beta'] if b > 0.}
        if meta['reweight'][key] != dict(rw_diag, full_kl=full_kl):
            raise PermissionError(f'Independent replay differs for {key} source reweighting')

        hyp = committees[seed]
        if not seed:
            case = query_tag('ad_v2_unified', budget, seed)
            p, diag = fits.unified(hyp, rows, labels, v2, reweight)
            _check_active(case, arrays, meta, references[case], ref_rows, p, diag)
            mats = fits.unified_matrices(hyp, rows, labels, v2, reweight)
            _check_fusion(case, arrays, meta, labels, ref_rows, fits, mats)
        nested_platt, nested_v2 = [], []
        if minority_count(labels) >= 2:
            for tr, va in parts:
                train, y_tr = rows[tr], labels[tr]
                inner = fold(train, y_tr)
                local_rw = fits.reweight(train, y_tr, inner)[0]
                platt, _ = replay_direction(fits, train, y_tr, inner, 'platt')
                nested_platt.append((va, platt, local_rw))
                if not seed:
                    nested_v2.append((va, fits.dir_anchored(train, y_tr, inner)[0], local_rw))
        main = _fusion_inputs(fits, hyp, rows, labels, nested_platt, directions['platt'], rw)
        _check_fusion(query_tag('ad_v3_unified', budget, seed), arrays, meta, labels, ref_rows, fits, main)
        if not seed:
            q, a, h, prior = main
            truncated = q[:, :-1], a[:, :-1], h[:, :-1], prior[:-1]
            _check_fusion(query_tag('ad_v3_unified_no_reweight', budget, seed), arrays, meta,
                          labels, ref_rows, fits, truncated)
            legacy = legacy_fold_margins(fits, rows, labels, parts, v2, reweight)
            aligned_v2 = _fusion_inputs(fits, hyp, rows, labels, legacy, v2[0], rw)
            _check_fusion(query_tag('ad_v3_unified_v2dir', budget, seed), arrays, meta,
                          labels, ref_rows, fits, aligned_v2)
            matched_v2 = _fusion_inputs(fits, hyp, rows, labels, nested_v2, v2[0], rw)
            _check_fusion(query_tag('ad_v3_unified_v2dir_nested_oof', budget, seed), arrays, meta,
                          labels, ref_rows, fits, matched_v2)


def _replay_unit(registry, job):
    # Resolve the upstream preparation at execution, as the normal blind worker does.
    from s13_engine import prepare_input, registered_queries, zero_margins

    unit, roles, path, expected, meta, answers = job
    data, committees, committee_diag, queries, pack = prepare_input(registry, unit, roles)
    if not (np.array_equal(data.a.ids, roles.a) and np.array_equal(data.h.ids, roles.h)):
        raise PermissionError(f'Independent replay rosters differ for {unit.name}')
    expected_queries = {row['key']: row['first'] for _, _, _, _, row in registered_queries(registry, unit, roles, queries)}
    if {key: ids for key, (ids, _) in answers.items()} != expected_queries:
        raise PermissionError(f'Independent query replay differs for {unit.name}')
    plan = registry.upstream[unit.track]
    diagnostics = dict(committee_diag, seeds={
        str(seed): {field: model['diagnostic'][field] for field in (
            'fallback_count', 'effective_classes', 'unique_heads', 'mean_abs_rank_corr',
        )}
        for seed, model in committees.items()
    })
    if diagnostics != meta['committee']:
        raise PermissionError(f'Independent committee replay differs for {unit.name}')
    fits = ActiveFits(data, plan['updates'], clip=float(plan['logit_clip']))
    ref_rows = pack.anchor.refs if unit.track == 1 else np.arange(len(roles.a))
    with np.load(BytesIO(read_bound(path, expected)), allow_pickle=False) as arrays:
        baseline = zero_margins(unit, data)['fixed_fusion']
        _case_replay(registry, unit, roles, committees, fits, arrays, ref_rows, meta, answers, baseline)


_replay_registry = None


def _initialize(registry):
    global _replay_registry
    _replay_registry = registry


def _task(job):
    return _replay_unit(_replay_registry, job)


def replay_all(registry, queue, jobs):
    if jobs == 1:
        for job in queue:
            _replay_unit(registry, job)
    else:
        with ProcessPoolExecutor(max_workers=jobs, initializer=_initialize, initargs=(registry,)) as workers:
            list(workers.map(_task, queue))
