"""Query transactions and blind H prediction assembly for S11B-v2."""
from hashlib import sha256

import numpy as np

from s11b_v2_io import (
    ANCHORS,
    DIR_ANCHORED_METHODS,
    OFFICIAL_FALLBACK_METHODS,
    QUERY_METHODS,
    UNIFIED_METHODS,
    cohorts,
    methods,
    oracle_files,
    query_tag,
    rng_for,
    save,
    tag,
)
from s10_blind import fusion_calls, fusion_cut
from s10_stats import q5
from s9_math import fusion

from s11b_v2_hypotheses import hypothesis_set, prepare
from s11b_v2_oracle import ActiveOracle, OracleClient
from s11b_v2_query import plan_queries
from s11b_v2_update import ActiveFits, Margins, dfr, disambig, fold_out, naive


def anchors(data):
    return {
        name: Margins(data.scores_a[:, i], data.scores_h[:, i], data.logits_a[:, i], data.logits_h[:, i])
        for i, name in enumerate(ANCHORS)
    }


class Pack:
    """Reuse identical output arrays while retaining every registered method row."""

    def __init__(self, data):
        self.d = data
        self.anchor = data.anchor
        self.out = {}
        self.arrays = []
        self.index = {}
        self.pi = float(data.y.mean())
        self.mut = data.u.dataset == 'mut'
        self.budget = int((data.anchor.h.gine > 0).sum())

    def record(self, name, p, cut=None, tie=None, has_logit=True, rule='binary'):
        natural = (
            self.anchor.h.fixed_calls if rule == 'official' else (p.lh > 0 if self.mut else p.lh >= 0)
        ) if cut is None else cut
        e = (
            np.ascontiguousarray(p.h, dtype=np.float64),
            np.ascontiguousarray(p.lh, dtype=np.float64),
            np.ascontiguousarray(natural, dtype=np.bool_),
            np.ascontiguousarray(p.a[self.anchor.refs], dtype=np.float64),
        )
        if any(v.shape != self.d.h.ids.shape for v in e[:3]) or not all(np.isfinite(v).all() for v in e):
            raise ValueError('Incomplete or nonfinite held prediction')
        fp = sha256()
        for v in e:
            fp.update(v)
        key = fp.digest()
        slot = self.index.get(key)
        if slot is None:
            slot = len(self.arrays)
            self.index[key] = slot
            self.arrays.append(e)
        threshold = self.budget if self.mut else float(np.quantile(p.a[self.anchor.refs], 1. - self.pi))
        self.out[name] = dict(slot=slot, threshold=threshold, tie=tie, has_logit=has_logit, rule=rule)

    def pair(self, name, k, seed, p, *, official_fallback=False, has_logit=True):
        a = self.anchor
        single, wl = (tag(name, k, seed, view) for view in ('single', 'wl'))
        official = name == 'fixed_fusion' or official_fallback
        self.record(
            single,
            p,
            tie='gine_raw__K0__R0__single' if official else None,
            has_logit=has_logit,
            rule='official' if official else 'binary',
        )
        ix = a.refs
        ra, rh = [fusion(x, w, p.a[ix], a.a.wl[ix]) for x, w in ((p.a, a.a.wl), (p.h, a.h.wl))]
        if self.mut:
            cut = fusion_cut(ra[ix], p.a[ix], a.a.ids[ix], a.a.gine[ix])
            la, lh = (a.alpha * (x - cut[0]) for x in (ra, rh))
            natural = fusion_calls(rh, p.h, a.h.ids, cut)
        else:
            la, lh = (a.alpha * x + a.intercept for x in (ra, rh))
            natural = lh >= 0.
        self.record(wl, Margins(ra, rh, la, lh), cut=natural, tie=single, rule='fusion')

    def result(self):
        scores, logits, calls, references = (np.stack(v) for v in zip(*self.arrays, strict=True))
        a, h = self.d.a, self.d.h
        return dict(
            A_ids=a.ids,
            H_ids=h.ids,
            H_sizes=h.sizes,
            Q5=q5(h.ids, h.sizes) if not self.mut and self.d.u.case == 'H3' else np.empty(0, dtype=np.int64),
            score=scores,
            logit=logits,
            calls=calls,
            ref_score=references,
            anchor_a=self.d.scores_a,
        )


def registration(data, plan, planned):
    queries, _ = planned
    return [
        dict(
            key=query_tag(strategy, k, seed),
            rounds=[k],
            first=data.a.ids[queries[query_tag(strategy, k, seed)]].tolist(),
        )
        for strategy, k, seed in cohorts(plan)
    ]


def adapt(data, hyps, aux_hyps, group_diag, grant, reader, plan, preplanned=None):
    query, allowed = preplanned if preplanned is not None else plan_queries(data, hyps, aux_hyps, grant, plan)
    inds = data.a.ids
    a = anchors(data)
    out = Pack(data)
    for name, p in a.items():
        out.pair(name, 0, 0, p, has_logit=name != 'wl_raw' or data.u.dataset == 'mut')
    updates = ActiveFits(data, plan['updates'], clip=float(plan['logit_clip']))
    audit = {}
    uniform_labels = {}
    # Memoization is keyed by the exact queried indices and current oracle labels.
    fits = {}

    def get_folds(rows, y):
        if np.unique(y).size < 2:
            return None
        fkey = ('folds', rows.tobytes(), y.tobytes())
        if fkey not in fits:
            fits[fkey] = fold_out(y, rng_for(plan, data.u.name, 'label-folds', *inds[rows].tolist()))
        return fits[fkey]

    def get_reweight(rows, y):
        rkey = ('rw', rows.tobytes(), y.tobytes())
        if rkey not in fits:
            fits[rkey] = updates.reweight(rows, y, get_folds(rows, y))
        return fits[rkey]

    def get_dir_anchored(rows, y, force_up=False):
        dkey = ('dir', bool(force_up), rows.tobytes(), y.tobytes())
        if dkey not in fits:
            fits[dkey] = updates.dir_anchored(rows, y, get_folds(rows, y), force_up=force_up)
        return fits[dkey]

    for strategy, k, seed in cohorts(plan):
        cohort = query_tag(strategy, k, seed)
        rows = query[cohort]
        oracle = ActiveOracle(
            grant, reader, k, name=cohort if isinstance(reader, OracleClient) else None,
        )
        y = oracle.query([int(q) for q in inds[rows]])
        ksort = np.argsort(inds[rows], kind='stable')
        rows, y = rows[ksort], y[ksort]
        if strategy == 'random':
            unique = uniform_labels.setdefault(k, {})
            for gid, label in zip(inds[rows].tolist(), y.tolist(), strict=True):
                if gid in unique and unique[gid] != label:
                    raise PermissionError('Repeated oracle label changed')
                unique[gid] = label

        status = {}
        cfg = plan['updates']
        for method in QUERY_METHODS[strategy]:
            official_fb = False
            if method in ('random_dfr', 'entropy_dfr', 'simatta_dfr'):
                p, n = dfr(data, rows, y, cfg['dfr_rho'], a['fixed_fusion'])
                official_fb = n['fallback']
                if official_fb:
                    p = a['fixed_fusion']
            elif method == 'naive_divdis_select':
                p, n = naive(hyps[0], rows, y)
            elif method == 'v1_disambig':
                p, n = disambig(aux_hyps['v1'], rows, y, cfg)
                official_fb = n['fallback']
                if official_fb:
                    p = a['fixed_fusion']
            elif method == 'ad_v2_disambig':
                p, n = disambig(hyps[seed], rows, y, cfg)
                official_fb = n['fallback']
                if official_fb:
                    p = a['fixed_fusion']
            elif method == 'ad_v2_reweight':
                p, n, _ = get_reweight(rows, y)
            elif method in DIR_ANCHORED_METHODS:
                force_up = method == 'v2_no_dir_anchor_dir_anchored'
                p, n, _ = get_dir_anchored(rows, y, force_up=force_up)
            elif method in UNIFIED_METHODS:
                if method == 'ad_v2_unified':
                    hyp = hyps[seed]
                    force_up, up_prior = False, None
                elif method == 'v2_no_divdis_unified':
                    hyp = aux_hyps['no_divdis']
                    force_up, up_prior = False, None
                elif method == 'v2_no_dir_anchor_unified':
                    hyp = aux_hyps['no_dir_anchor']
                    force_up, up_prior = True, True
                else:
                    hyp = hyps[0]
                    force_up, up_prior = False, None
                dir_res = get_dir_anchored(rows, y, force_up=force_up)
                rw_res = get_reweight(rows, y)
                p, n = updates.unified(hyp, rows, y, dir_res, rw_res, up_prior=up_prior)
            else:
                raise ValueError(f'Unregistered updater {method}')

            if method in OFFICIAL_FALLBACK_METHODS and n['fallback'] != official_fb:
                raise AssertionError('Official fallback flag mismatch')
            status[method] = n
            out.pair(method, k, seed, p, official_fallback=official_fb)
        audit[cohort] = dict(queried_positives=int(y.sum()), rounds=oracle.audit, updates=status)

    if set(out.out) != {tag(*v) for v in methods(plan)}:
        raise PermissionError('Incomplete S11B-v2 blind method matrix')
    random_reference = {str(k): dict(n=len(v), positives=sum(v.values())) for k, v in uniform_labels.items()}
    size_by_id = dict(zip(inds.tolist(), data.a.sizes.tolist(), strict=True))
    meta = dict(
        unit=vars(data.u),
        eligible=len(allowed),
        n_a=len(inds),
        query_sizes={k: [size_by_id[i] for rr in v['rounds'] for i in rr['ids']] for k, v in audit.items()},
        hyp={str(k): v['diagnostic'] for k, v in hyps.items()},
        random_reference=random_reference,
        groups=group_diag,
        parity=data.audit,
        source_prior=out.pi,
        queries=audit,
        methods=out.out,
    )
    return meta, out.result()


def blind_unit(assets, u, plan, *, folder=None, synthetic=None, source_cache=None):
    data = prepare(assets, u, plan, source_cache=source_cache)
    a, h, grant = assets.rosters(u)
    if not np.array_equal(a, data.a.ids) or not np.array_equal(h, data.h.ids):
        raise PermissionError('Active grant and feature order disagree')
    hyps, aux_hyps, notes = hypothesis_set(data, plan)
    planned = plan_queries(data, hyps, aux_hyps, grant, plan)
    if synthetic is not None:
        return adapt(data, hyps, aux_hyps, notes, grant, synthetic, plan, preplanned=planned)
    from s11b_v2_seal import safe_path
    reg, journal = oracle_files(folder, u)
    safe_path(folder, reg)
    safe_path(folder, journal)
    schedule = registration(data, plan, planned)
    save(reg, schedule)
    with OracleClient(assets.label_spec(u.dataset), grant, schedule, journal, root=folder) as reader:
        return adapt(data, hyps, aux_hyps, notes, grant, reader, plan, preplanned=planned)
