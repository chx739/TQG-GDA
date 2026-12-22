"""Independent blind scoring, byte-exact verification, ECE, ablations, and SOP §6 diagnostic curves."""
import csv
import json
import mmap
from types import SimpleNamespace as NS

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from v20_config import (
    ADAPTERS,
    DIRS,
    ECE_BINS,
    PRIMARY,
    SEEDS,
    ablation_keys_at,
    csv20,
    digest,
    encode,
    get_np,
    need,
    readj,
    require_v19_repo,
    same,
    sha,
)


def inputs20(cfg, unit):
    require_v19_repo(cfg.repo)
    import data as vd
    ds, _ = unit.split('_')
    spec = NS(repo=cfg.repo, data=cfg.data)
    files = vd.paths(spec, unit)
    return vd.indices(files, ds), files, vd.label_path(spec, unit)


def classes20(path, ids, count):
    """Decode only requested domain graph rows in indexed order."""
    wanted = set(ids)
    values = {}
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        start = 0
        for i in range(count):
            need(start < len(mm), 'short label file')
            end = mm.find(b'\n', start)
            if end < 0:
                end = len(mm)
            if i in wanted:
                values[i] = int(mm[start:end])
            start = end + 1
        need(start >= len(mm), 'long label file')
    cls = sorted(set(values.values()))
    need(len(cls) == 2 and len(ids) == len(values), 'expected two classes and distinct IDs')
    return np.asarray([int(values[i] == cls[1]) for i in ids], dtype=np.int64), cls


def _ece_vectorized(z, pos, bins=ECE_BINS):
    probs = expit(z)
    y_f = pos.astype(np.float64)[None, :]
    n = probs.shape[1]
    ece = np.zeros(probs.shape[0], dtype=np.float64)
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        in_bin = (probs >= lo) & (probs <= hi if b == bins - 1 else probs < hi)
        cnt = in_bin.sum(axis=1)
        mask = cnt > 0
        if np.any(mask):
            avg_p = (probs * in_bin).sum(axis=1)[mask] / cnt[mask]
            avg_y = (y_f * in_bin).sum(axis=1)[mask] / cnt[mask]
            ece[mask] += (cnt[mask] / n) * np.abs(avg_p - avg_y)
    return ece


def _ece_scalar_ref(a, y, bins=ECE_BINS):
    p = 1.0 / (1.0 + np.exp(-np.clip(a, -500.0, 500.0)))
    n = len(y)
    total = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idx = [i for i in range(n) if (lo <= p[i] <= hi if b == bins - 1 else lo <= p[i] < hi)]
        if idx:
            conf = sum(p[i] for i in idx) / len(idx)
            acc = sum(float(y[i]) for i in idx) / len(idx)
            total += (len(idx) / n) * abs(conf - acc)
    return total


def metrics20(z, y, expected_rows, verify=False):
    """Compute ACC, AUROC, Bal-ACC, NLL, ECE, positive_pct; independently verify when verify=True."""
    pos = y == 1
    n = int(pos.sum())
    m = len(pos) - n
    need(n > 0 and m > 0 and z.shape == (expected_rows, len(pos)) and bool(np.isfinite(z).all()),
         'invalid prediction/target')
    ok = (z >= 0.0) == pos[None, :]
    auc = (rankdata(z, axis=1)[:, pos].sum(1) - n * (n + 1) / 2.0) / (n * m)
    ece = _ece_vectorized(z, pos, ECE_BINS)
    values = np.column_stack([
        100.0 * ok.mean(1),
        100.0 * auc,
        50.0 * (ok[:, pos].mean(1) + ok[:, ~pos].mean(1)),
        np.logaddexp(0.0, np.where(pos, -z, z)).mean(1),
        ece,
        100.0 * (z >= 0.0).mean(1),
    ])
    if verify:
        for a, r in zip(z, values):
            idx = np.unique(a, return_inverse=True)[1]
            neg = np.bincount(idx, weights=1 - y)
            pairs = np.sum((np.cumsum(neg) - 0.5 * neg)[idx[pos]])
            hit0 = np.count_nonzero(a[~pos] < 0.0)
            hit1 = np.count_nonzero(a[pos] >= 0.0)
            check = [
                100.0 * (hit0 + hit1) / len(y),
                100.0 * pairs / (m * n),
                50.0 * (hit0 / m + hit1 / n),
                float(np.mean(np.logaddexp(a, 0.0) - y * a)),
                _ece_scalar_ref(a, y, ECE_BINS),
                100.0 * np.count_nonzero(a >= 0.0) / len(y),
            ]
            np.testing.assert_allclose(r, check, atol=1e-9, rtol=0.0)
    return values


def _aggregate_source_diagnostics(cfg, unit, src_loader):
    curve_rows = []
    profile_rows = []
    selection_rows = []
    for s in range(4):
        per_seed_curves = []
        per_seed_profiles = []
        for seed in SEEDS:
            bundle = src_loader(unit, s, seed)
            if 'source_curves' in bundle:
                per_seed_curves.append(json.loads(bundle['source_curves'].tobytes()))
            if 'source_profile' in bundle:
                profile = json.loads(bundle['source_profile'].tobytes())
                per_seed_profiles.append(profile)
                for item in profile['epoch_selection']:
                    a, b, c = item['checkpoints']
                    for candidate in item['candidates']:
                        selection_rows.append(dict(
                            unit=unit, source=s, seed=seed, fold=item['fold'], T=item['T'],
                            ck1=a, ck2=b, ck3=c, epoch=candidate['epoch'],
                            mean_auroc=candidate['auroc'], mean_nll=candidate['nll'],
                        ))
        # Each seed contains fold means. Only folds actually reaching ep contribute.
        for ep in sorted({e for sc in per_seed_curves for e in sc}, key=int):
            active = [sc[ep] for sc in per_seed_curves if ep in sc]
            counts = [a['n_folds'] for a in active]
            row = dict(unit=unit, source=s, epoch=int(ep), n_folds=sum(counts), n_seeds=len(active))
            for mk in active[0]:
                if mk != 'n_folds':
                    row[mk] = float(np.average([a[mk] for a in active], weights=counts))
            curve_rows.append(row)
        if per_seed_profiles:
            p0 = per_seed_profiles[0]
            row = dict(
                unit=unit,
                source=s,
                n_total=int(p0['n_total']),
                n_pos=int(p0['n_pos']),
                pos_rate=float(p0['pos_rate']),
                min_val_cls=int(p0['min_val_cls']),
                beta_g=float(np.mean([p['beta_g'] for p in per_seed_profiles])),
                beta_k=float(np.mean([p['beta_k'] for p in per_seed_profiles])),
                beta_0=float(np.mean([p['beta_0'] for p in per_seed_profiles])),
            )
            profile_rows.append(row)
    return curve_rows, profile_rows, selection_rows


def _aggregate_adapt_diagnostics(unit, pred_loader):
    rows = []
    for s, t in DIRS:
        per_seed = []
        for seed in SEEDS:
            pack = pred_loader(unit, s, t, seed)
            if 'adapt_curves' in pack:
                per_seed.append(json.loads(pack['adapt_curves'].tobytes()))
        if not per_seed or not per_seed[0]:
            continue
        for m_label in sorted(per_seed[0].keys()):
            steps = sorted(per_seed[0][m_label].keys(), key=int)
            mkeys = list(per_seed[0][m_label][steps[0]].keys())
            for st in steps:
                row = dict(unit=unit, direction=f'{s}->{t}', method=m_label, step=int(st))
                for mk in mkeys:
                    row[mk] = float(np.mean([ps[m_label][st][mk] for ps in per_seed]))
                rows.append(row)
    return rows


def results20(cfg, unit, verify, pred_loader, src_loader, labelfile_fn, receiptfile_fn=None):
    require_v19_repo(cfg.repo)
    import config as vcfg

    ds, shift = unit.split('_')
    ids, _, label_path = inputs20(cfg, unit)
    refs = ADAPTERS[ds]['shifts'][shift]
    H = dict(zip(map(tuple, vcfg.PLAN['reference_order']), refs['H_directions']))
    keys = cfg.keys
    grid = cfg.grid
    cand = cfg.candidates

    archive = cfg.repo / 'experiments' / 'GraphCPF-v19' / 'reports' / unit / 'directions.csv'
    ref_b = {}
    if archive.exists():
        with archive.open('r', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if row['method'] == 'source_ce':
                    ref_b[int(row['source']), int(row['target'])] = float(row['ACC'])
    if set(ref_b) != set(DIRS):
        ref_b = {}

    ys = []
    for i in range(4):
        y, _ = classes20(label_path, ids[i], vcfg.COUNTS[ds])
        lf = labelfile_fn(unit, i)
        need(lf.is_file(), f'missing private source shard: {lf}')
        part = readj(lf)
        need(part == dict(ids=ids[i], y=y.tolist()), 'labels/graph order changed after production')
        if receiptfile_fn is not None:
            rf = receiptfile_fn(unit, i)
            need(rf.is_file(), f'missing source preparation receipt: {rf}')
            rc = readj(rf)
            need(
                rc.get('unit') == unit and rc.get('source') == i
                and rc.get('ids_sha256') == sha(encode(ids[i]))
                and rc.get('shard_sha256') == digest(lf),
                f'source receipt mismatch for {unit} s{i}',
            )
        ys.append(y)

    all_values = []
    for s, t in DIRS:
        one = []
        for seed in SEEDS:
            a = pred_loader(unit, s, t, seed)
            need(
                np.array_equal(a['ids'], ids[t])
                and a['methods'].tolist() == keys
                and a['job'].tolist() == [unit, str(s), str(t), str(seed)],
                'wrong prediction identity',
            )
            one.append(metrics20(a['z'], ys[t], len(keys), verify=verify))
        all_values.append(one)

    raw = np.asarray(all_values)  # [12, 5, M, 6]
    names = ['ACC', 'AUROC', 'balanced', 'NLL', 'ECE', 'positive_pct']
    D = raw.mean(1)
    A = D.mean(0)
    si = keys.index('source_ce')
    eps = 1e-8

    def tab(values, j, h):
        v = values[j]
        return dict(
            zip(names, v),
            delta_source_ce=v[0] - values[si, 0],
            delta_AUROC=v[1] - values[si, 1],
            delta_H=v[0] - h,
        )

    seeds_rows, dirs_rows, sums_rows, tune_rows = [], [], [], []
    sum_by_key = {}

    for j, key in enumerate(keys):
        gain = raw[:, :, j, 0] - raw[:, :, si, 0]
        dg = gain.mean(1)
        sg = gain.mean(0)
        for i, (s, t) in enumerate(DIRS):
            for b, seed in enumerate(SEEDS):
                seeds_rows.append(dict(unit=unit, method=key, source=s, target=t, seed=seed,
                                       **tab(raw[i, b], j, H[s, t])))
            dirs_rows.append(dict(
                unit=unit, method=key, source=s, target=t,
                **tab(D[i], j, H[s, t]),
                seed_wins=int((gain[i] > eps).sum()),
                H=H[s, t],
                archived_B=ref_b.get((s, t), ''),
                B_drift=D[i, si, 0] - ref_b[s, t] if ref_b else '',
            ))
        worst = int(dg.argmin())
        row = dict(
            unit=unit,
            method=key,
            primary=int(key == PRIMARY),
            **tab(A, j, refs['H_average']),
            win=int((dg > eps).sum()),
            tie=int((np.abs(dg) <= eps).sum()),
            loss=int((dg < -eps).sum()),
            win_H=sum(int(D[i, j, 0] > H[k] + eps) for i, k in enumerate(DIRS)),
            seed_wins=int((sg > eps).sum()),
            seed_sd=float(sg.std(ddof=1)) if len(SEEDS) > 1 else 0.0,
            worst_dir=f'{DIRS[worst][0]}->{DIRS[worst][1]}',
            worst_delta=float(dg[worst]),
            loss_ge_2=int((dg <= -2.0 + eps).sum()),
            min_leave_one_out=float((dg.sum() - dg.max()) / 11.0),
            min_seed_delta=float(sg.min()),
            extreme=int(((D[:, j, 5] <= 5.0) | (D[:, j, 5] >= 95.0)).sum()),
            H=refs['H_average'],
            B=float(A[si, 0]),
            archived_B=float(np.mean(list(ref_b.values()))) if ref_b else '',
            max_dir_B_drift=float(max(abs(D[i, si, 0] - ref_b[k]) for i, k in enumerate(DIRS))) if ref_b else '',
            **{f'delta_seed_{seed}': float(sg[b]) for b, seed in enumerate(SEEDS)},
        )
        sums_rows.append(row)
        sum_by_key[key] = row

        if key not in cand:
            continue
        parts = key.rsplit('_', 3)
        tag, mode, _, cut = parts
        def gap(v):
            return float(A[j, 0] - A[keys.index(v), 0])
        ctrl = gap(f'ce_plus_{cut}')
        ss = gap(f'{tag}_SS_SS_{cut}')
        swap = gap(f'{tag}_SS_TT_{cut}')
        robust = (
            row['delta_source_ce'] > eps
            and row['min_leave_one_out'] > eps
            and row['seed_wins'] > len(SEEDS) // 2
            and row['win'] > row['loss']
        )
        tune_rows.append(dict(
            **row,
            train=mode,
            step=int(cut),
            delta_ce_plus=ctrl,
            delta_SS_SS=ss,
            delta_SS_TT=swap,
            stable=int(robust),
            beats_controls=int(min(ss, ctrl, swap) > eps),
            **grid[tag]['cfg'],
        ))

    tune_rows.sort(key=lambda r: (-r['stable'], -r['beats_controls'], -r['delta_source_ce'], -r['worst_delta'], r['method']))

    # Dedicated Design §3.8 & §3.9 falsification ablation table at step=16
    abl_rows = []
    if 16 in cfg.cuts:
        prim_acc = sum_by_key[PRIMARY]['ACC']
        for ak in ablation_keys_at(16):
            if ak in sum_by_key:
                r = dict(sum_by_key[ak])
                r['delta_vs_primary'] = float(r['ACC'] - prim_acc)
                abl_rows.append(r)

    payload = {
        'seeds.csv': csv20(seeds_rows),
        'directions.csv': csv20(dirs_rows),
        'summary.csv': csv20(sums_rows),
        'tuning.csv': csv20(tune_rows),
    }
    if abl_rows:
        payload['ablations.csv'] = csv20(abl_rows)

    src_curves, src_profiles, selections = _aggregate_source_diagnostics(cfg, unit, src_loader)
    if src_curves:
        payload['source_curves.csv'] = csv20(src_curves)
    if src_profiles:
        payload['source_profile.csv'] = csv20(src_profiles)
    if selections:
        # Retain round-trip precision for the AUROC cutoff and 9-digit NLL tie-break.
        payload['source_epoch_selection.csv'] = csv20([
            dict(r, mean_auroc=repr(r['mean_auroc']), mean_nll=repr(r['mean_nll'])) for r in selections
        ])
    adapt_curves = _aggregate_adapt_diagnostics(unit, pred_loader)
    if adapt_curves:
        payload['adapt_curves.csv'] = csv20(adapt_curves)

    print(
        f"{unit} B {A[si, 0]:.3f}  primary {A[keys.index(PRIMARY), 0]:.3f}  "
        f"delta {A[keys.index(PRIMARY), 0] - A[si, 0]:+.3f} pp  H {refs['H_average']:.2f}  "
        f"ECE {A[keys.index(PRIMARY), 4]:.4f}  stable {sum(a['stable'] for a in tune_rows)}/{len(cand)}  "
        f"max_B_drift {sums_rows[si]['max_dir_B_drift']}",
        flush=True,
    )
    return payload, {r['method']: r for r in tune_rows}, abl_rows


def score20_all(cfg, verify, manifest_fn, pred_loader, src_loader, labelfile_fn,
                receiptfile_fn=None, approval_id='', seal_path=None):
    """Score or independently rescore all sealed blind predictions byte-for-byte."""
    need(isinstance(approval_id, str) and len(approval_id.strip()) > 0,
         'approval_id required for scoring/verify')
    seal_p = seal_path or (cfg.root / 'seal' / 'blind_manifest.json')
    need(seal_p.is_file(), f'missing sealed blind_manifest.json: {seal_p}')
    frozen_manifest = readj(seal_p)
    need(frozen_manifest.get('approval_id') == approval_id,
         f"blind_manifest approval_id mismatch: {frozen_manifest.get('approval_id')} != {approval_id}")
    current_manifest = manifest_fn(cfg, approval_id)
    need(frozen_manifest == current_manifest, 'blind predictions or inputs changed')
    blind_sha = digest(seal_p)

    prev_score = None
    prev_score_sha = None
    if verify:
        score_rec_path = cfg.root / 'score_receipt.json'
        need(score_rec_path.is_file(), 'missing score_receipt.json before verify')
        prev_score = readj(score_rec_path)
        prev_score_sha = digest(score_rec_path)
        need(
            prev_score.get('stage') == 'score'
            and prev_score.get('approval_id') == approval_id
            and prev_score.get('blind_sha256') == blind_sha
            and prev_score.get('primary') == PRIMARY,
            'score_receipt.json mismatch (stage/approval_id/blind_sha256/primary)',
        )

    def emit(path, blob):
        if verify:
            need(path.is_file() and path.read_bytes() == blob, f'report differs: {path}')
        else:
            same(path, blob)

    units_tune = {}
    all_abl = []
    report_digests = {}
    for u in cfg.units:
        files, units_tune[u], abl = results20(
            cfg, u, verify, pred_loader, src_loader, labelfile_fn, receiptfile_fn=receiptfile_fn
        )
        all_abl.extend(abl)
        report_digests[u] = {}
        for name, raw in files.items():
            emit(cfg.root / u / 'reports' / name, raw)
            report_digests[u][name] = sha(raw)

    rows = []
    for key in cfg.candidates:
        a = [units_tune[u][key] for u in cfg.units]
        row = dict(
            method=key,
            primary=int(key == PRIMARY),
            units=len(a),
            positive_units=sum(int(r['delta_source_ce'] > 1e-8) for r in a),
            stable_units=sum(r['stable'] for r in a),
            stable_and_beats_controls=sum(r['stable'] * r['beats_controls'] for r in a),
            min_delta_B=min(r['delta_source_ce'] for r in a),
            min_delta_SS=min(r['delta_SS_SS'] for r in a),
            worst_direction=min(r['worst_delta'] for r in a),
        )
        for u, r in zip(cfg.units, a):
            for k in ('ACC', 'delta_source_ce', 'delta_AUROC', 'ECE', 'delta_ce_plus',
                      'delta_SS_SS', 'delta_SS_TT', 'delta_H', 'win', 'loss', 'seed_wins', 'stable'):
                row[f'{u}_{k}'] = r[k]
        rows.append(row)
    rows.sort(key=lambda x: (
        -x['stable_and_beats_controls'], -x['stable_units'], -x['positive_units'],
        -x['min_delta_B'], -x['worst_direction'], x['method'],
    ))
    top_digests = {}
    for fname, payload_bytes in [
        ('stability.csv', csv20(rows)),
        ('primary.csv', csv20([units_tune[u][PRIMARY] for u in cfg.units])),
        *( [('ablations_all.csv', csv20(all_abl))] if all_abl else [] ),
    ]:
        emit(cfg.root / fname, payload_bytes)
        top_digests[fname] = sha(payload_bytes)

    if verify:
        need(prev_score.get('units') == report_digests, 'unit report hashes differ from score_receipt.json')
        need(prev_score.get('top_reports') == top_digests, 'top report hashes differ from score_receipt.json')

    receipt = dict(
        stage='verify' if verify else 'score',
        rescored=bool(verify),
        approval_id=approval_id,
        blind_sha256=blind_sha,
        primary=PRIMARY,
        units=report_digests,
        top_reports=top_digests,
    )
    if verify:
        receipt['score_receipt_sha256'] = prev_score_sha
    receipt_sha = sha(encode(receipt))
    if verify:
        same(cfg.root / 'verify_receipt.json', encode(receipt))
        for u in cfg.units:
            print(f'INDEPENDENT VERIFY rescored=True unit={u} receipt={receipt_sha}', flush=True)
    else:
        same(cfg.root / 'score_receipt.json', encode(receipt))
        for u in cfg.units:
            print(f'SCORED unit={u} receipt={receipt_sha}', flush=True)
    return receipt_sha
