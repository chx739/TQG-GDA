"""Run the two frozen query paths and assemble the shared S13 blind grid."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from s11b_v2_blind import Pack as Track1Pack, anchors
from s11b_v2_hypotheses import hypothesis_set, prepare
from s11b_v2_io import query_tag, rng_for, tag
from s11b_v2_oracle import ActiveOracle
from s11b_v2_query import plan_queries
from s11b_v2_update import Margins, dfr, fold_out, minority_count, smooth
from s12_engine import BlindPack as Track2Pack, build_committees, plan_unit_queries, prepare_unit
from s13_io import canonical_path, encode, publish
from s13_oracle import OracleClient
from s13_update import AlignedFits


ZERO = ('gnn_raw', 'wl_raw', 'fixed_fusion', 'plain_source_ridge', 'size_weighted_wl/1|S', 'dir_source_anchor|S')
QUERIED = ('random_dfr', 'simatta_dfr')
V2_ALIGNED_CONTROLS = ('ad_v3_unified_v2dir', 'ad_v3_unified_v2dir_nested_oof')
ACTIVE = ('ad_v2_dir_anchored', 'ad_v2_unified', 'ad_v3_dir_intercept', 'ad_v3_dir_platt',
          *V2_ALIGNED_CONTROLS, 'ad_v3_unified', 'ad_v3_unified_no_reweight')
STABILITY = ('ad_v2_dir_anchored', 'ad_v3_dir_platt', 'ad_v3_unified')
VIEWS = ('single', 'wl')


def zero_methods(unit):
    return ZERO + (('tent',) if unit.track == 2 else ())


def cohorts(plan):
    for k in plan['budgets']:
        for strategy in ('random', 'simatta'):
            for seed in plan['query_seeds']:
                yield strategy, k, seed
        yield 'ad_v2_query', k, 0
    for seed in plan['div_seeds']:
        yield 'ad_v2_query', plan['gate_budget'], seed


def updates_for(strategy, seed):
    if strategy in ('random', 'simatta'):
        return (strategy + '_dfr',)
    return STABILITY if seed else ACTIVE


def methods(plan, unit):
    for method in zero_methods(unit):
        for view in VIEWS:
            yield tag(method, 0, 0, view)
    for strategy, k, seed in cohorts(plan):
        for method in updates_for(strategy, seed):
            for view in VIEWS:
                yield tag(method, k, seed, view)


def paths_for(folder, unit):
    folder = canonical_path(folder, Path('results/blind') / unit.name)
    return tuple(canonical_path(folder, p) for p in ('predictions.npz', 'metadata.json', 'registration.json', 'oracle.jsonl'))


def native_query_key(unit, strategy, k, seed):
    if unit.track == 1 and strategy == 'simatta':
        strategy = 'simatta_style'
    return query_tag(strategy, k, seed)


def zero_margins(unit, data):
    if unit.track == 1:
        frozen = anchors(data)
        return {name: frozen['gine_raw' if name == 'gnn_raw' else name] for name in ZERO}
    return {
        'gnn_raw': Margins.logits(data.gnn_a, data.gnn_h),
        'tent': Margins.logits(data.tent_a, data.tent_h),
        'wl_raw': Margins(data.wl_a, data.wl_h, data.wl_la, data.wl_lh),
        'fixed_fusion': Margins(data.fus_a, data.fus_h, data.fus_la, data.fus_lh),
        'plain_source_ridge': Margins.logits(data.plain_a, data.plain_h),
        'size_weighted_wl/1|S': Margins.logits(data.sw_a, data.sw_h),
        'dir_source_anchor|S': Margins.logits(data.dir_a, data.dir_h),
    }


def prepare_input(registry, unit, roles):
    u, plan = unit.native, registry.upstream[unit.track]
    if unit.track == 1:
        data = prepare(registry.a1, u, plan)
        committees, aux, diag = hypothesis_set(data, plan)
        queries, _ = plan_queries(data, committees, aux, roles.grant, plan)
        pack = Track1Pack(data)
    else:
        data = prepare_unit(u, plan, registry.stage_a, registry.assets_dir)
        committees, diag = build_committees(data, plan)
        queries = plan_unit_queries(data, committees, plan)
        pack = Track2Pack(data)
    return data, committees, diag, queries, pack


def query_replay(registry, unit):
    """Historical blind selections are the label-free parity witness."""
    if unit.track == 1:
        return {key: row['rounds'][0]['ids']
                for key, row in registry.blind[1]['query_audit'][unit.name].items()}
    return registry.track2_history(unit)['query_ids']


def registered_queries(registry, unit, roles, queries):
    planned = []
    reference = query_replay(registry, unit)
    for strategy, k, seed in cohorts(registry.plan):
        key = native_query_key(unit, strategy, k, seed)
        rows = np.asarray(queries[key])
        if (rows.shape != (k,) or rows.dtype.kind not in 'iu'
                or np.any(rows < 0) or np.any(rows >= len(roles.a))):
            raise PermissionError(f'Out-of-roster query row for {unit.name}/{key}')
        ids = roles.a[rows].tolist()
        if ids != reference[key] or len(set(ids)) != k or not set(ids) <= roles.grant.allowed:
            raise PermissionError(f'Frozen query parity or A-only grant failed for {unit.name}/{key}')
        planned.append((strategy, k, seed, rows, dict(key=query_tag(strategy, k, seed), rounds=[k], first=ids)))
    return planned


def active_predictions(fits, hyp, ix, y, split, *, stable_seed):
    folds = split(ix, y)
    dir_platt = fits.dir_calibrated(ix, y, folds, method='platt')
    dir_v2 = fits.dir_anchored(ix, y, folds)
    reweight = fits.reweight(ix, y, folds)
    aligned_rw = fits.aligned_oof(ix, y, folds, fits.reweight, split)
    aligned_platt = fits.aligned_oof(ix, y, folds,
                                   lambda rows, labels, parts: fits.dir_calibrated(rows, labels, parts, method='platt'),
                                   split)
    main = fits.aligned_matrices(hyp, ix, y, dir_platt, reweight, aligned_platt, aligned_rw)
    pred = {
        'ad_v2_dir_anchored': (*dir_v2[:2], None),
        'ad_v3_dir_platt': (*dir_platt[:2], None),
        'ad_v3_unified': fits.aligned_unified(main, y, dir_platt, reweight),
    }
    if not stable_seed:
        aligned_v2, legacy_rw = fits.aligned_legacy_oof(ix, y, folds, dir_v2, reweight)
        ref = fits.aligned_matrices(hyp, ix, y, dir_v2, reweight, aligned_v2, legacy_rw)
        nested_v2 = fits.aligned_oof(ix, y, folds, fits.dir_anchored, split)
        comparison = fits.aligned_matrices(hyp, ix, y, dir_v2, reweight, nested_v2, aligned_rw)
        _, old_a, old_h, _ = fits.unified_matrices(hyp, ix, y, dir_v2, reweight)
        pred.update({
            'ad_v2_unified': (*fits.unified(hyp, ix, y, dir_v2, reweight), (old_a, old_h)),
            'ad_v3_dir_intercept': (*fits.dir_calibrated(ix, y, folds, method='intercept')[:2], None),
            'ad_v3_unified_v2dir': fits.aligned_unified(ref, y, dir_v2, reweight),
            'ad_v3_unified_v2dir_nested_oof': fits.aligned_unified(comparison, y, dir_v2, reweight),
            'ad_v3_unified_no_reweight': fits.aligned_unified(main, y, dir_platt, reweight, drop_reweight=True),
        })
    rw_info = reweight[1]
    full_kl = {}
    if rw_info['n_min'] >= 2:
        impact = fits.impact(ix, y)
        full_kl = {f'{beta:g}': smooth(impact, beta)[1] for beta in fits.cfg['beta'] if beta > 0.}
    return pred, dict(rw_info, full_kl=full_kl)


def record_pair(unit, pack, name, budget, seed, margins, *, official_fallback=False):
    if unit.track == 1:
        native_name = 'gine_raw' if name == 'gnn_raw' else name
        pack.pair(native_name, budget, seed, margins, official_fallback=official_fallback,
                  has_logit=name != 'wl_raw' or unit.native.dataset == 'mut')
    else:
        pack.pair(name, budget, seed, margins)


def save_predictions(path, arrays):
    from io import BytesIO

    with BytesIO() as buffer:
        np.savez_compressed(buffer, **arrays)
        publish(path, buffer.getbuffer())


class FusionColumns:
    """Store each distinct pair of A-reference and H columns once."""

    def __init__(self, reference_rows):
        self.reference_rows = reference_rows
        self.slots = {}
        self.columns = []
        self.index = {}

    def record(self, key, matrices):
        a, h = matrices
        slots = []
        for aa, hh in zip(a[self.reference_rows].T, h.T, strict=True):
            aa, hh = (np.ascontiguousarray(v, dtype=np.float64) for v in (aa, hh))
            digest = sha256(aa.tobytes() + hh.tobytes()).digest()
            if digest not in self.index:
                self.index[digest] = len(self.columns)
                self.columns.append((aa, hh))
            slots.append(self.index[digest])
        self.slots[key] = slots

    def arrays(self):
        a, h = (np.stack(v) for v in zip(*self.columns, strict=True))
        return dict(fusion_a_columns=a, fusion_h_columns=h)


def blind_unit(registry, unit, folder):
    plan = registry.upstream[unit.track]
    roles = registry.roles(unit)
    data, committees, committee_diag, queries, pack = prepare_input(registry, unit, roles)
    if not np.array_equal(data.a.ids, roles.a) or not np.array_equal(data.h.ids, roles.h):
        raise PermissionError(f'Prepared feature order differs from the label grant for {unit.name}')
    planned = registered_queries(registry, unit, roles, queries)
    prediction, metadata, registration_file, journal = paths_for(folder, unit)
    registration = [p[-1] for p in planned]
    raw = encode(registration)
    if registration_file.exists() and registration_file.read_bytes() != raw:
        raise PermissionError(f'Cannot change preregistered cohorts on resume for {unit.name}')
    if not registration_file.exists():
        publish(registration_file, raw)
    if set(committees) != {0, *plan['div_seeds']}:
        raise PermissionError(f'Incomplete committee seeds for {unit.name}')
    committee_diag = dict(committee_diag, seeds={
        str(seed): {field: committee['diagnostic'][field] for field in (
            'fallback_count', 'effective_classes', 'unique_heads', 'mean_abs_rank_corr',
        )}
        for seed, committee in committees.items()
    })

    frozen = zero_margins(unit, data)
    reference_rows = pack.anchor.refs if unit.track == 1 else np.arange(len(roles.a))
    fusion_inputs = FusionColumns(reference_rows)
    references = {}
    for name, p in frozen.items():
        record_pair(unit, pack, name, 0, 0, p)
        references[tag(name, 0, 0, 'single')] = p.a[reference_rows]
    fits = AlignedFits(data, plan['updates'], clip=float(plan['logit_clip']))
    audits, diagnostics, reweight_diagnostics = {}, {}, {}

    def split(ids, labels):
        return (fold_out(labels, rng_for(plan, unit.name, 'label-folds', *roles.a[ids].tolist()))
                if minority_count(labels) else None)

    with OracleClient(registry.active_channel(unit, roles), roles.grant, registration, journal, folder,
                      unit=unit.name) as reader:
        for strategy, k, seed, ix, cohort in planned:
            oracle = ActiveOracle(roles.grant, reader, k, name=cohort['key'])
            y = oracle.query(cohort['first'])
            audits[cohort['key']] = dict(positives=int(y.sum()), minority=minority_count(y))
            order = np.argsort(roles.a[ix], kind='stable')
            ix, y = ix[order], y[order]
            if strategy in ('random', 'simatta'):
                p, diag = dfr(data, ix, y, plan['updates']['dfr_rho'], frozen['fixed_fusion'])
                active = {strategy + '_dfr': (p, diag, None)}
            else:
                active, rw = active_predictions(fits, committees[seed], ix, y, split, stable_seed=seed != 0)
                reweight_diagnostics[cohort['key']] = rw
            for method, (p, diag, matrix) in active.items():
                record_pair(unit, pack, method, k, seed, p, official_fallback=(
                    strategy in ('random', 'simatta') and diag['fallback']
                ))
                references[tag(method, k, seed, 'single')] = p.a[reference_rows]
                key = query_tag(method, k, seed)
                diagnostics[key] = {
                    k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in diag.items()
                }
                if matrix is not None:
                    fusion_inputs.record(key, matrix)
    result = pack.result()
    arrays = {k: result[k] for k in ('A_ids', 'H_ids', 'H_sizes', 'Q5', 'score', 'logit')}
    arrays['A_reference_ids'] = roles.a[reference_rows]
    arrays['single_a_reference'] = np.asarray([references[key] for key in sorted(references)], dtype=np.float64)
    arrays.update(fusion_inputs.arrays())
    save_predictions(prediction, arrays)
    slots = {('gnn_raw' + key[len('gine_raw'):] if key.startswith('gine_raw__') else key): row['slot']
             for key, row in pack.out.items()}
    meta = dict(unit=unit.row(), methods=slots, fusion_columns=fusion_inputs.slots,
                query_audit=audits, updates=diagnostics, reweight=reweight_diagnostics, committee=committee_diag,
                rho=float(data.rho), delta_size=float(data.delta_size), up_scale=bool(data.up_scale))
    publish(metadata, encode(meta))
