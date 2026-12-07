"""Stage-B active disambiguation engine reusing frozen S11B-v2 / S11A / S10a math verbatim."""
from __future__ import annotations

from dataclasses import dataclass
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from operator import index
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from s12_io import (
    EXP,
    Unit,
    artifact_writer_lock,
    check_pin,
    cohorts,
    load_json,
    query_tag,
    read_pinned,
    save_json,
    save_npz,
    tag,
    verify_registered_plan,
)
from s10_laplacian import neighbors, scale_operator
from s10_linear import Head, Scaler, logistic_head, select_ridge
from s10_stats import q5
from s11_operators import supported_operator, weighted_affinities
from s11b_v2_hypotheses import (
    Ranks,
    _pack_committee,
    fit_div_v2,
    fit_penalized_head,
    groups_by_size,
    same_center,
)
from s11b_v2_io import rng_for as frozen_rng_for
from s11b_v2_query import entropy, order, utility_v2, weighted_kmeans_select
from s11b_v2_update import (
    ActiveFits,
    Margins,
    build_source_preconditioner,
    dfr,
    fold_out,
    naive,
)
from s9_math import fusion
from s12_wl import fit_rank_calibrator


@dataclass
class RoleView:
    ids: np.ndarray
    sizes: np.ndarray


@dataclass
class PreparedUnit:
    u: Unit
    s: RoleView
    a: RoleView
    h: RoleView
    y: np.ndarray
    y_cal: np.ndarray
    x_s: np.ndarray
    x_cal: np.ndarray
    x_a: np.ndarray
    x_h: np.ndarray
    x_s_pca: np.ndarray
    x_cal_pca: np.ndarray
    x_a_pca: np.ndarray
    x_h_pca: np.ndarray
    base_pca: Head
    rho: float
    base: Head
    sw_wl: Head
    sw_penalty: np.ndarray
    dir_head: Head
    dir_penalty: np.ndarray | None
    delta_size: float
    up_scale: bool
    precond: object
    gnn_a: np.ndarray
    gnn_h: np.ndarray
    tent_a: np.ndarray
    tent_h: np.ndarray
    wl_a: np.ndarray
    wl_h: np.ndarray
    wl_la: np.ndarray
    wl_lh: np.ndarray
    fus_a: np.ndarray
    fus_h: np.ndarray
    fus_la: np.ndarray
    fus_lh: np.ndarray
    plain_a: np.ndarray
    plain_h: np.ndarray
    sw_a: np.ndarray
    sw_h: np.ndarray
    dir_a: np.ndarray
    dir_h: np.ndarray
    alpha: float
    intercept: float
    source_ids: frozenset
    heldout_ids: frozenset


def _load_csr(z, prefix: str) -> csr_matrix:
    return csr_matrix(
        (z[f'{prefix}_data'], z[f'{prefix}_indices'], z[f'{prefix}_indptr']),
        shape=tuple(int(v) for v in z[f'{prefix}_shape']),
        dtype=np.float64,
    )


def prepare_unit(u: Unit, plan: dict, stage_a_manifest: dict, assets_dir: Path) -> PreparedUnit:
    split_info = stage_a_manifest['splits'][u.split_key]
    split = json.loads(read_pinned(assets_dir / split_info['path'], split_info['sha256']))

    g_info = stage_a_manifest['datasets'][u.dataset]
    with np.load(BytesIO(read_pinned(assets_dir / g_info['path'], g_info['sha256'])), allow_pickle=False) as g_npz:
        all_sizes = g_npz['sizes'].astype(np.int64)

    gnn_info = stage_a_manifest['units'][u.name]
    with np.load(BytesIO(read_pinned(assets_dir / gnn_info['path'], gnn_info['sha256'])), allow_pickle=False) as z:
        gnn = {k: z[k] for k in ('train_feat', 'cal_feat', 'a_feat', 'h_feat', 'train_gnn',
                                 'cal_gnn', 'a_gnn', 'h_gnn', 'a_tent', 'h_tent')}

    wl_info = stage_a_manifest['wl'][u.split_key]
    with np.load(BytesIO(read_pinned(assets_dir / wl_info['path'], wl_info['sha256'])), allow_pickle=False) as z:
        d2_tr = _load_csr(z, 'd2_tr')
        train_wl, cal_wl, a_wl, h_wl = (z[k].astype(np.float64) for k in ('train_wl', 'cal_wl', 'a_wl', 'h_wl'))

    tr_ids = np.asarray(split['train_ids'], dtype=np.int64)
    va_ids = np.asarray(split['val_ids'], dtype=np.int64)
    ca_ids = np.asarray(split['cal_ids'], dtype=np.int64)
    a_ids = np.asarray(split['a_ids'], dtype=np.int64)
    h_ids = np.asarray(split['h_ids'], dtype=np.int64)
    y_s = np.asarray(split['train_y'], dtype=np.int64)
    y_cal = np.asarray(split['cal_y'], dtype=np.int64)

    s_sizes = all_sizes[tr_ids]
    a_sizes = all_sizes[a_ids]
    h_sizes = all_sizes[h_ids]

    # Exact S11A/S11B-v2 standardization in float32 parity
    tr_feat = gnn['train_feat'].astype(np.float32)
    ca_feat = gnn['cal_feat'].astype(np.float32)
    a_feat = gnn['a_feat'].astype(np.float32)
    h_feat = gnn['h_feat'].astype(np.float32)

    scaler = Scaler.fit(tr_feat)
    x_s = scaler(tr_feat)
    x_cal = scaler(ca_feat)
    x_a = scaler(a_feat)
    x_h = scaler(h_feat)

    # Select ridge rho strictly on source train -> cal
    rho, base = select_ridge(x_s, y_s, x_cal, y_cal, plan['rho_grid'])
    if not base.converged:
        raise RuntimeError(f'Source ridge failed to converge for {u.name}')

    # Exact S11A size_weighted_wl/1 operator on source train graphs
    w_knn = neighbors(d2_tr, tr_ids, int(plan['wl_k']))
    wl_cfg = dict(
        size_scale_floor=float(plan['wl_size_scale_floor']),
        gap=[3, 2, 1],
        min_gap_edge_fraction=0.1,
        same_sigma=0.5,
    )
    size_w, _, _, _ = weighted_affinities(w_knn, s_sizes, wl_cfg)
    ds_op = supported_operator(x_s, size_w)
    sw_penalty = scale_operator(ds_op, 1.0, float(plan['wl_trace_floor']))
    sw_wl = fit_penalized_head(x_s, y_s, rho, sw_penalty, float(plan['updates']['dir_lambda']), base)
    if not sw_wl.converged:
        raise RuntimeError(f'Size-weighted WL source head failed to converge for {u.name}')

    # Label-free direction gate (exact S11B-v2 rule)
    delta_size = float(np.median(a_sizes) - np.median(s_sizes))
    up_scale = delta_size > 0.0
    dir_head = sw_wl if up_scale else base
    dir_penalty = sw_penalty * float(plan['updates']['dir_lambda']) if up_scale else None

    # PCA-64 for divdis_v2 & ad_v2_query (exact S11B-v2 eigh projection)
    xs64 = np.asarray(x_s, dtype=float)
    xc64 = np.asarray(x_cal, dtype=float)
    xa64 = np.asarray(x_a, dtype=float)
    xh64 = np.asarray(x_h, dtype=float)
    pca_dim = int(plan['div']['pca'])
    if xs64.shape[1] > pca_dim:
        _, vectors = np.linalg.eigh(xs64.T @ xs64 / len(xs64))
        pca_proj = vectors[:, -pca_dim:]
        x_s_pca, x_cal_pca = xs64 @ pca_proj, xc64 @ pca_proj
        x_a_pca, x_h_pca = xa64 @ pca_proj, xh64 @ pca_proj
    else:
        x_s_pca, x_cal_pca, x_a_pca, x_h_pca = xs64, xc64, xa64, xh64
    base_pca = logistic_head(x_s_pca, y_s, rho)
    if not base_pca.converged:
        raise RuntimeError(f'PCA source head failed to converge for {u.name}')

    # Preconditioner for dir_anchored & unified
    up_pen = sw_penalty * float(plan['updates']['dir_lambda'])
    precond = build_source_preconditioner(x_s, y_s, rho, base, sw_wl, up_pen)

    # Raw GNN, TENT, WL, and S9 fixed_fusion calibrated on source cal
    cal_gnn = gnn['cal_gnn'].astype(np.float64)
    a_gnn = gnn['a_gnn'].astype(np.float64)
    h_gnn = gnn['h_gnn'].astype(np.float64)
    a_tent = gnn['a_tent'].astype(np.float64)
    h_tent = gnn['h_tent'].astype(np.float64)

    # Fit S9 rank-fusion calibrator strictly on source cal
    train_gnn = gnn['train_gnn'].astype(np.float64)
    cal_fus_rank = fusion(cal_gnn, cal_wl, train_gnn, train_wl)
    alpha, intercept = fit_rank_calibrator(cal_fus_rank, y_cal)

    # Fixed-fusion temperature/intercept also calibrate the WL prior, with
    # source-train predictions as the rank reference as in S9/S8c.
    # Frozen S11B-v2 hypothesis_set ranks both A and H against the A-only
    # reference distribution for the WL prior.
    wl_rank = Ranks(a_wl[:, None])
    wl_la = alpha * wl_rank(a_wl[:, None])[:, 0] + intercept
    wl_lh = alpha * wl_rank(h_wl[:, None])[:, 0] + intercept

    fus_a = fusion(a_gnn, a_wl, a_gnn, a_wl)
    fus_h = fusion(h_gnn, h_wl, a_gnn, a_wl)
    fus_la = alpha * fus_a + intercept
    fus_lh = alpha * fus_h + intercept

    plain_a, plain_h = base(x_a), base(x_h)
    sw_a, sw_h = sw_wl(x_a), sw_wl(x_h)
    dir_a, dir_h = (sw_a, sw_h) if up_scale else (plain_a, plain_h)

    source_ids = frozenset(int(i) for i in np.concatenate([tr_ids, va_ids, ca_ids]))
    heldout_ids = frozenset(int(i) for i in split.get('veto_h_ids', h_ids)) | frozenset(map(int, h_ids))
    return PreparedUnit(
        u=u,
        s=RoleView(tr_ids, s_sizes),
        a=RoleView(a_ids, a_sizes),
        h=RoleView(h_ids, h_sizes),
        y=y_s,
        y_cal=y_cal,
        x_s=x_s,
        x_cal=x_cal,
        x_a=x_a,
        x_h=x_h,
        x_s_pca=x_s_pca,
        x_cal_pca=x_cal_pca,
        x_a_pca=x_a_pca,
        x_h_pca=x_h_pca,
        base_pca=base_pca,
        rho=rho,
        base=base,
        sw_wl=sw_wl,
        sw_penalty=sw_penalty,
        dir_head=dir_head,
        dir_penalty=dir_penalty,
        delta_size=delta_size,
        up_scale=up_scale,
        precond=precond,
        gnn_a=a_gnn,
        gnn_h=h_gnn,
        tent_a=a_tent,
        tent_h=h_tent,
        wl_a=a_wl,
        wl_h=h_wl,
        wl_la=wl_la,
        wl_lh=wl_lh,
        fus_a=fus_a,
        fus_h=fus_h,
        fus_la=fus_la,
        fus_lh=fus_lh,
        plain_a=plain_a,
        plain_h=plain_h,
        sw_a=sw_a,
        sw_h=sw_h,
        dir_a=dir_a,
        dir_h=dir_h,
        alpha=alpha,
        intercept=intercept,
        source_ids=source_ids,
        heldout_ids=heldout_ids,
    )


def build_committees(data: PreparedUnit, plan: dict):
    """Build domain-agnostic 10-head committee (5 structural priors + 5 annealed divdis_v2 heads)."""
    cfg = plan['div']
    clip = float(plan['logit_clip'])
    dedup_corr = float(cfg['dedup_corr'])
    groups = groups_by_size(data.a.sizes, data.a.ids, int(cfg['min_exact']), int(cfg['min_merged']))
    exact_groups = groups_by_size(data.a.sizes, data.a.ids, 1, 1)
    centered = same_center(data.x_a_pca, groups)
    gram = centered.T @ centered

    # 5 domain-agnostic native calibrated log-odds structural prior heads:
    # 0: gnn_raw, 1: wl_raw (cal), 2: fixed_fusion, 3: dir_source_anchor|S, 4: opp_direction_ridge|S
    opp_a, opp_h = (data.plain_a, data.plain_h) if data.up_scale else (data.sw_a, data.sw_h)
    prior_la = np.column_stack((data.gnn_a, data.wl_la, data.fus_la, data.dir_a, opp_a))
    prior_lh = np.column_stack((data.gnn_h, data.wl_lh, data.fus_lh, data.dir_h, opp_h))

    committees = {}
    for j in (0, *plan['div_seeds']):
        heads, receipt = fit_div_v2(
            data.x_s_pca, data.y, data.x_cal_pca, data.y_cal,
            gram, data.rho, data.base_pca,
            frozen_rng_for(plan, data.u.name, 'div_v2', j), cfg,
        )
        dla = np.column_stack([est(data.x_a_pca) for est in heads])
        dlh = np.column_stack([est(data.x_h_pca) for est in heads])
        committees[int(j)] = _pack_committee(
            np.column_stack((prior_la, dla)),
            np.column_stack((prior_lh, dlh)),
            clip, dedup_corr, groups, exact_groups, receipt,
        )
    meta = dict(
        group_sizes=[len(g) for g in groups],
        components=int(data.x_s_pca.shape[1]),
        delta_size=data.delta_size,
        up_scale=data.up_scale,
    )
    return committees, meta


def simatta_select(ids, x_a, ent, ranked, k, cfg, rng):
    """The SimATTA branch of frozen S11B-v2 plan_queries."""
    sub = max(k, int(np.ceil(len(ranked) * cfg['high_entropy_fraction'])))
    pool = ranked[:sub]
    pool = pool[np.argsort(ids[pool], kind='stable')]
    x = np.asarray(x_a[pool], dtype=float)
    rs = int(rng.integers(2 ** 31))
    learner = KMeans(n_clusters=k, random_state=rs, n_init=1, max_iter=cfg['kmeans_iterations'])
    learner.fit(x, sample_weight=np.maximum(ent[pool], 1e-12))
    _, near = linear_sum_assignment(cdist(learner.cluster_centers_, x, 'sqeuclidean'))
    return pool[near]


def plan_unit_queries(data: PreparedUnit, committees: dict, plan: dict) -> dict[str, np.ndarray]:
    """Deterministically plan all query cohorts strictly on unlabeled A."""
    n_a = len(data.a.ids)
    eligible = np.arange(n_a, dtype=np.int64)
    qcfg = plan['query']
    ent_a = entropy(data.gnn_a)
    ranked = order(data.a.ids, ent_a, eligible)

    planned = {}
    for k in plan['budgets']:
        k = int(k)
        if not 0 < k <= n_a:
            raise PermissionError(f'Invalid budget K={k} for adaptation pool size {n_a} on {data.u.name}')
        # Random (10 query seeds)
        for qseed in plan['query_seeds']:
            permutation = frozen_rng_for(plan, data.u.name, 'uniform', qseed).permutation(eligible)
            planned[query_tag('random', k, qseed)] = permutation[:k]
        # Entropy (deterministic)
        planned[query_tag('entropy', k, 0)] = ranked[:k]
        # SimATTA (10 query seeds)
        for qseed in plan['query_seeds']:
            planned[query_tag('simatta', k, qseed)] = simatta_select(
                data.a.ids, data.x_a, ent_a, ranked, k, qcfg,
                frozen_rng_for(plan, data.u.name, 'cluster', qseed, k),
            )
        # ad_v2_query (seed 0)
        u_v2, _, _ = utility_v2(committees[0]['prob_a'], committees[0]['weights'], float(qcfg['gamma_jsd']))
        planned[query_tag('ad_v2_query', k, 0)] = weighted_kmeans_select(
            data.a.ids, data.x_a_pca, u_v2, eligible, k, qcfg,
        )

    # Extra div_seeds at div_seed_budget (K=20)
    k_div = int(plan['div_seed_budget'])
    for dseed in plan['div_seeds']:
        dseed = int(dseed)
        u_v2, _, _ = utility_v2(committees[dseed]['prob_a'], committees[dseed]['weights'], float(qcfg['gamma_jsd']))
        planned[query_tag('ad_v2_query', k_div, dseed)] = weighted_kmeans_select(
            data.a.ids, data.x_a_pca, u_v2, eligible, k_div, qcfg,
        )
    return planned


class BlindPack:
    """Deduplicating held-out H prediction pack with both single and +WL views."""

    def __init__(self, data: PreparedUnit):
        self.d = data
        self.out = {}
        self.arrays = []
        self.index = {}

    def record(self, name: str, p: Margins):
        e = (
            np.ascontiguousarray(p.h, dtype=np.float64),
            np.ascontiguousarray(p.lh, dtype=np.float64),
        )
        if any(v.shape != self.d.h.ids.shape for v in e) or not all(np.isfinite(v).all() for v in e):
            raise ValueError(f'Invalid held-out prediction for {name}')
        fp = sha256()
        for v in e:
            fp.update(v)
        key = fp.digest()
        slot = self.index.get(key)
        if slot is None:
            slot = len(self.arrays)
            self.index[key] = slot
            self.arrays.append(e)
        self.out[name] = dict(slot=slot)

    def pair(self, method: str, k: int, seed: int, p: Margins):
        self.record(tag(method, k, seed, 'single'), p)
        # Exact S9 zero-label rank-space +WL fusion anchored on A
        ra = fusion(p.a, self.d.wl_a, p.a, self.d.wl_a)
        rh = fusion(p.h, self.d.wl_h, p.a, self.d.wl_a)
        la = self.d.alpha * ra + self.d.intercept
        lh = self.d.alpha * rh + self.d.intercept
        self.record(tag(method, k, seed, 'wl'), Margins(ra, rh, la, lh))

    def result(self) -> dict:
        scores, logits = (np.stack(v) for v in zip(*self.arrays, strict=True))
        q5_mask = q5(self.d.h.ids, self.d.h.sizes) if self.d.u.dataset == 'molhiv' else np.empty(0, dtype=np.int64)
        return dict(
            A_ids=self.d.a.ids,
            H_ids=self.d.h.ids,
            H_sizes=self.d.h.sizes,
            Q5=q5_mask,
            score=scores,
            logit=logits,
        )


class NpzActiveOracle:
    """Parent-side client for the separate A-only registered-label broker."""

    def __init__(self, u, data, stage_a_manifest, assets_dir, receipt_dir, registrations, planned, *, resume=False):
        from s12_oracle import NpzOracleClient
        la_info = stage_a_manifest["labels"][f"{u.split_key}_A"]
        expected = Path("labels") / f"{u.split_key}_A.npz"
        la_path = assets_dir / expected
        if Path(la_info["path"]) != expected or la_path.resolve() != assets_dir.resolve() / expected:
            raise PermissionError(f"Unexpected A-only label path on {u.name}")
        self.allowed = tuple(map(int, data.a.ids))
        self.veto = data.heldout_ids | data.source_ids
        if len(set(self.allowed)) != len(self.allowed) or set(self.allowed) & self.veto:
            raise PermissionError(f"Invalid A roster or A intersects vetoed H/S set on {u.name}")
        reg = {}
        for row in registrations:
            key = row["key"]
            if key in reg:
                raise PermissionError(f"Duplicate active query registration on {u.name}")
            ids = data.a.ids[np.asarray(planned[key], dtype=np.int64)]
            if len(ids) != int(row["budget"]):
                raise PermissionError(f"Registered active budget mismatch on {u.name}/{key}")
            reg[key] = {"budget": int(row["budget"]), "ids": list(map(int, ids))}
        if set(reg) != set(planned):
            raise PermissionError(f"Query plan and oracle registration differ on {u.name}")
        self._expected_ids = {key: tuple(row['ids']) for key, row in reg.items()}
        self._client = NpzOracleClient(
            la_path, la_info["sha256"], self.allowed, self.veto, reg,
            receipt_dir / f"{u.name}.jsonl",
        )
        self._client.__enter__()
        self.transactions = 0

    def query(self, cohort_key, graph_ids):
        try:
            req = [index(i) for i in graph_ids if not isinstance(i, (bool, np.bool_))]
        except TypeError as exc:
            raise PermissionError(f'Invalid graph ID for {cohort_key}') from exc
        if len(req) != len(graph_ids):
            raise PermissionError(f'Invalid graph ID for {cohort_key}')
        if cohort_key not in self._client.initial["registrations"]:
            raise PermissionError(f"Unregistered cohort: {cohort_key}")
        if len(req) != len(set(req)) or any(i not in self.allowed or i in self.veto for i in req):
            raise PermissionError("VETO: oracle query violates the A-only H/S gate")
        if tuple(req) != self._expected_ids[cohort_key]:
            raise PermissionError('Oracle query differs from the exact registered IDs')
        ans = self._client.query(cohort_key, req)
        self.transactions += 1
        return ans

    def finish(self):
        self._client.__exit__(None, None, None)

def run_blind_unit(u: Unit, plan: dict, stage_a_manifest: dict, exp_dir: Path = EXP) -> dict:
    """Run blind Stage-B adaptation for one unit; NEVER accesses H labels."""
    if Path(exp_dir).resolve() == EXP.resolve():
        verify_registered_plan(exp_dir / 'configs/plan.json')
    with artifact_writer_lock(exp_dir, exclusive=False):
        if (exp_dir / 'blind_manifest.json').exists():
            raise PermissionError('Blind assets are immutable after BLIND FREEZE')
        receipt_dir = exp_dir / 'results' / 'receipts'
        receipt_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(receipt_dir / f'{u.name}.lock', os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'wb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _run_blind_unit(u, plan, stage_a_manifest, exp_dir, receipt_dir)


def _run_blind_unit(u, plan, stage_a_manifest, exp_dir, receipt_dir):
    assets_dir = exp_dir / 'results' / 'assets'
    blind_dir = exp_dir / 'results' / 'blind'
    blind_dir.mkdir(parents=True, exist_ok=True)

    data = prepare_unit(u, plan, stage_a_manifest, assets_dir)
    committees, meta = build_committees(data, plan)
    planned = plan_unit_queries(data, committees, plan)

    regs = [
        dict(key=query_tag(strategy, k, seed), budget=int(k))
        for strategy, k, seed in cohorts(plan)
    ]
    oracle = NpzActiveOracle(u, data, stage_a_manifest, assets_dir, receipt_dir, regs, planned, resume=True)

    pack = BlindPack(data)
    # Zero-label methods (K=0)
    pack.pair('gnn_raw', 0, 0, Margins.logits(data.gnn_a, data.gnn_h))
    pack.pair('tent', 0, 0, Margins.logits(data.tent_a, data.tent_h))
    pack.pair('wl_raw', 0, 0, Margins(data.wl_a, data.wl_h, data.wl_la, data.wl_lh))
    pack.pair('fixed_fusion', 0, 0, Margins(data.fus_a, data.fus_h, data.fus_la, data.fus_lh))
    pack.pair('plain_source_ridge', 0, 0, Margins.logits(data.plain_a, data.plain_h))
    pack.pair('size_weighted_wl/1|S', 0, 0, Margins.logits(data.sw_a, data.sw_h))
    pack.pair('dir_source_anchor|S', 0, 0, Margins.logits(data.dir_a, data.dir_h))

    # Build ActiveFits (reusing exact frozen S11B-v2 dir_anchored & unified solvers!)
    fits = ActiveFits(data, plan['updates'], clip=float(plan['logit_clip']))
    dfr_rho = float(plan['updates']['dfr_rho'])
    dir_baseline = Margins.logits(data.dir_a, data.dir_h)
    fixed_fusion_baseline = Margins(data.fus_a, data.fus_h, data.fus_la, data.fus_lh)

    query_diag = {}
    method_diag = {}

    def fetch(strategy: str, k: int, seed: int):
        qkey = query_tag(strategy, k, seed)
        ix = planned[qkey]
        gids = data.a.ids[ix].tolist()
        yq = oracle.query(qkey, gids)
        by_id = np.argsort(data.a.ids[ix], kind='stable')
        ix, yq = ix[by_id], yq[by_id]
        pos = int(yq.sum())
        neg = int(len(yq) - pos)
        query_diag[qkey] = dict(k=int(k), pos=pos, neg=neg, min_count=min(pos, neg))
        return ix, yq

    for k in plan['budgets']:
        k = int(k)
        # 1. random_dfr (10 query seeds)
        for qseed in plan['query_seeds']:
            ix, yq = fetch('random', k, qseed)
            pred, diag = dfr(data, ix, yq, dfr_rho, fixed_fusion_baseline)
            pack.pair('random_dfr', k, qseed, pred)
            method_diag[f'random_dfr__K{k}__R{qseed}'] = diag

        # 2. entropy_dfr (seed 0)
        ix, yq = fetch('entropy', k, 0)
        pred, diag = dfr(data, ix, yq, dfr_rho, fixed_fusion_baseline)
        pack.pair('entropy_dfr', k, 0, pred)
        method_diag[f'entropy_dfr__K{k}__R0'] = diag

        # 3. simatta_dfr (10 query seeds)
        for qseed in plan['query_seeds']:
            ix, yq = fetch('simatta', k, qseed)
            pred, diag = dfr(data, ix, yq, dfr_rho, fixed_fusion_baseline)
            pack.pair('simatta_dfr', k, qseed, pred)
            method_diag[f'simatta_dfr__K{k}__R{qseed}'] = diag

        # 4. ad_v2_query (seed 0): naive_divdis_select, ad_v2_dir_anchored, ad_v2_unified
        ix, yq = fetch('ad_v2_query', k, 0)
        folds = fold_out(yq, frozen_rng_for(
            plan, u.name, 'label-folds', *data.a.ids[ix].tolist(),
        ))
        pred_naive, d_naive = naive(committees[0], ix, yq)
        pack.pair('naive_divdis_select', k, 0, pred_naive)
        method_diag[f'naive_divdis_select__K{k}__R0'] = d_naive

        dir_res = fits.dir_anchored(ix, yq, folds)
        pred_dir, d_dir, _ = dir_res
        pack.pair('ad_v2_dir_anchored', k, 0, pred_dir)
        method_diag[f'ad_v2_dir_anchored__K{k}__R0'] = d_dir

        rw_res = fits.reweight(ix, yq, folds)
        pred_uni, d_uni = fits.unified(committees[0], ix, yq, dir_res, rw_res)
        d_uni = {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in d_uni.items()}
        pack.pair('ad_v2_unified', k, 0, pred_uni)
        method_diag[f'ad_v2_unified__K{k}__R0'] = d_uni

    # 5. Extra div_seeds at K=20 for ad_v2_dir_anchored & ad_v2_unified stability audit
    k_div = int(plan['div_seed_budget'])
    for dseed in plan['div_seeds']:
        dseed = int(dseed)
        ix, yq = fetch('ad_v2_query', k_div, dseed)
        folds = fold_out(yq, frozen_rng_for(
            plan, u.name, 'label-folds', *data.a.ids[ix].tolist(),
        ))
        dir_res = fits.dir_anchored(ix, yq, folds)
        pred_dir, d_dir, _ = dir_res
        pack.pair('ad_v2_dir_anchored', k_div, dseed, pred_dir)
        method_diag[f'ad_v2_dir_anchored__K{k_div}__R{dseed}'] = d_dir

        # Registered stability audit is for direction anchoring; unified remains seed 0.

    oracle.finish()
    # Serialize blind predictions and metadata (ZERO H labels!)
    npz_path = save_npz(blind_dir / f'{u.name}.npz', pack.result())
    div_diags = {
        str(j): dict(
        fallbacks=int(committees[j]['diagnostic'].get('fallback_count', 0)),
            effective_classes=int(committees[j]['diagnostic']['effective_classes']),
            unique_heads=int(committees[j]['diagnostic']['unique_heads']),
            mean_abs_rank_corr=committees[j]['diagnostic']['mean_abs_rank_corr'],
        )
        for j in (0, *plan['div_seeds'])
    }
    meta_doc = dict(
        unit=u.name,
        dataset=u.dataset,
        direction=u.direction,
        backbone=u.backbone,
        seed=u.seed,
        n_s=int(len(data.s.ids)),
        n_a=int(len(data.a.ids)),
        n_h=int(len(data.h.ids)),
        rho=float(data.rho),
        delta_size=float(data.delta_size),
        up_scale=bool(data.up_scale),
        transactions=int(oracle.transactions),
        query_ids={key: data.a.ids[np.asarray(ix, dtype=np.int64)].astype(int).tolist()
                   for key, ix in planned.items()},
        methods=pack.out,
        query_diag=query_diag,
        method_diag=method_diag,
        div_diag=div_diags,
        meta=meta,
    )
    json_path = save_json(blind_dir / f'{u.name}.json', meta_doc)
    return dict(unit=u.name, npz=str(npz_path), json=str(json_path), transactions=oracle.transactions)
