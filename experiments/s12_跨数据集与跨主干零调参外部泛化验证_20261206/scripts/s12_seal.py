"""Dual-stage blind seal (BLIND FREEZE), Stage-2 scoring, bootstrap CIs, P2 gate, and independent verify."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import stat

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from s12_io import (
    ACTIVE_METHODS,
    artifact_writer_lock,
    DATASETS_DIR,
    EXP,
    VIEWS,
    ZERO_METHODS,
    Unit,
    check_pin,
    cohorts,
    code_files,
    digest_file,
    json_text,
    load_json,
    query_tag,
    read_pinned,
    rng_for,
    save_json,
    save_text,
    tag,
    units,
    verify_registered_plan,
    verify_upstream_pins,
)
from s11b_v2_hypotheses import groups_by_size
from s10_stats import q5
from s12_datasets import _read_raw_label_subset


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(y) < 2 or np.unique(y).size < 2:
        return float('nan')
    return float(roc_auc_score(y, s))


def _safe_ap(y: np.ndarray, s: np.ndarray) -> float:
    if len(y) < 2 or np.unique(y).size < 2:
        return float('nan')
    return float(average_precision_score(y, s))


def _nanmean(values) -> float:
    values = np.asarray(values, dtype=float)
    valid = values[~np.isnan(values)]
    return float(valid.mean()) if len(valid) else float('nan')


def _same_size_auc(y: np.ndarray, s: np.ndarray, sizes: np.ndarray, ids: np.ndarray) -> float:
    if len(y) < 2:
        return float('nan')
    groups = groups_by_size(sizes, ids, 1, 1)
    num = 0.0
    den = 0.0
    for g in groups:
        yg = y[g]
        n1 = int((yg == 1).sum())
        n0 = len(yg) - n1
        if n1 > 0 and n0 > 0:
            w = float(n1 * n0)
            num += w * float(roc_auc_score(yg, s[g]))
            den += w
    return float(num / den) if den > 0 else float('nan')


def _paired_bootstrap_delta(y: np.ndarray, s1: np.ndarray, s0: np.ndarray, b: int, rng: np.random.Generator):
    n = len(y)
    s1 = np.asarray(s1, dtype=np.float64)
    s0 = np.asarray(s0, dtype=np.float64)
    if s0.ndim == 1:
        s0 = s0[None, :]
    point = _safe_auc(y, s1) - _nanmean([_safe_auc(y, row) for row in s0])
    deltas = []
    attempts = 0
    while len(deltas) < int(b) and attempts < max(100, 100 * int(b)):
        attempts += 1
        ix = rng.integers(0, n, size=n)
        yb = y[ix]
        if np.unique(yb).size < 2:
            continue
        seed_auc = [roc_auc_score(yb, row[ix]) for row in s0]
        deltas.append(float(roc_auc_score(yb, s1[ix]) - np.mean(seed_auc)))
    if not deltas:
        return dict(delta=point, lo=float('nan'), hi=float('nan'))
    arr = np.asarray(deltas, dtype=np.float64)
    return dict(
        delta=float(point),
        lo=float(np.quantile(arr, 0.025)),
        hi=float(np.quantile(arr, 0.975)),
        draws=arr,
    )


def _verify_stage_a_files(sa: dict, assets_dir: Path, unit_list):
    split_keys = {u.split_key for u in unit_list}
    inventory = {
        'datasets': {u.dataset for u in unit_list},
        'splits': split_keys,
        'labels': {f'{key}_A' for key in split_keys},
        'wl': split_keys,
        'units': {u.name for u in unit_list},
    }
    for section, expected in inventory.items():
        if section == 'labels':
            extra = set(sa[section]) - expected
            if extra and extra != {f'{key}_H' for key in split_keys}:
                raise PermissionError('Stage-A label inventory contains unregistered roles')
            if not expected <= set(sa[section]):
                raise PermissionError('Stage-A is missing an A-only label asset')
            items = sa[section].items()
        else:
            if sa[section].keys() != expected:
                raise PermissionError(f'Stage-A {section} inventory differs from the registered plan')
            items = sa[section].items()
        for key, info in items:
            rel = Path(info['path'])
            asset = assets_dir / rel
            if rel.is_absolute() or asset.resolve() != assets_dir.resolve() / rel or '..' in rel.parts:
                raise PermissionError(f'Invalid Stage-A {section} path for {key}')
            if section == 'labels' and rel != Path('labels') / f'{key}.npz':
                raise PermissionError(f'Invalid Stage-A label path for {key}')
            check_pin(asset, info['sha256'])
    if 'dataset_manifest' in sa:
        info = sa['dataset_manifest']
        path = Path(info['path'])
        if path != Path('dataset_manifest.json'):
            raise PermissionError('Invalid Stage-A input manifest path')
        check_pin(assets_dir / path, info['sha256'])


def _blind_paths(unit_list):
    return (
        rel
        for u in unit_list
        for rel in (
            f'results/blind/{u.name}.npz',
            f'results/blind/{u.name}.json',
            f'results/receipts/{u.name}.jsonl',
        )
    )


def _unit_rows(unit_list):
    return [dict(dataset=u.dataset, direction=u.direction, backbone=u.backbone, seed=u.seed, name=u.name)
            for u in unit_list]


def _label_pins(sa, unit_list, role):
    expected = {f'{u.split_key}_{role}' for u in unit_list}
    return {k: dict(path=f'results/assets/{sa["labels"][k]["path"]}', sha256=sa['labels'][k]['sha256'])
            for k in sorted(expected)}


def _label_h_registration(plan, sa, unit_list):
    split_keys = {u.split_key for u in unit_list}
    if all(f'{key}_H' in sa['labels'] for key in split_keys):
        return dict(mode='isolated', pins=_label_pins(sa, unit_list, 'H'))
    raw = {}
    for u in unit_list:
        if u.dataset in raw:
            continue
        kind = plan['datasets'][u.dataset]['kind']
        key = {'tu': f'{u.dataset}.zip', 'ogb': 'bbbp.zip', 's6_molhiv': 'molhiv_raw_label'}[kind]
        raw[u.dataset] = dict(pin_key=key, sha256=plan['dataset_pins'][key])
    return dict(mode='deferred_raw', pins=raw)


def _raw_h_label(plan, u, h_ids, split):
    kind = plan['datasets'][u.dataset]['kind']
    if kind == 'tu':
        key = f'{u.dataset}.zip'
        raw = read_pinned(DATASETS_DIR / u.dataset / f'{u.dataset}.zip', plan['dataset_pins'][key])
        source = (raw, f'{u.dataset}/{u.dataset}_graph_labels.txt')
        raw = _read_raw_label_subset('tu', source, h_ids, int(split['n_graphs']))
    elif kind == 'ogb':
        raw_archive = read_pinned(DATASETS_DIR / 'ogbg-molbbbp' / 'bbbp.zip', plan['dataset_pins']['bbbp.zip'])
        raw = _read_raw_label_subset('ogb_zip', (raw_archive, 'bbbp/raw/graph-label.csv.gz'), h_ids, int(split['n_graphs']))
    elif kind == 's6_molhiv':
        key = 'molhiv_raw_label'
        raw_gzip = read_pinned(DATASETS_DIR / 'ogbg-molhiv/hiv/raw/graph-label.csv.gz', plan['dataset_pins'][key])
        raw = _read_raw_label_subset('ogb', raw_gzip, h_ids, int(split['n_graphs']))
    else:
        raise ValueError(f'Unsupported label source for {u.dataset}')
    if not np.isin(raw, np.asarray(split.get('label_classes', [0, 1]))).all():
        raise PermissionError(f'H label classes exceed the registered source label domain for {u.name}')
    return (raw == int(split['positive_label'])).astype(np.int64)


def _blind_seal_locked(plan: dict, exp_dir: Path = EXP) -> tuple[dict, str]:
    """Verify Stage-A and blind Stage-B bytes and seal them without decoding H labels."""
    if Path(exp_dir).resolve() == EXP.resolve():
        verify_registered_plan(exp_dir / 'configs/plan.json')
    upstream_pins = verify_upstream_pins(plan)
    assets_dir = exp_dir / 'results' / 'assets'
    sa_path = assets_dir / 'stage_a_manifest.json'
    sa_bytes = sa_path.read_bytes()
    sa = json.loads(sa_bytes)
    blind_files = {}
    unit_list = units(plan)
    _verify_stage_a_files(sa, assets_dir, unit_list)
    for rel in _blind_paths(unit_list):
        path = exp_dir / rel
        _check_receipt_mode(path)
        blind_files[rel] = digest_file(path)

    _preflight_blind_artifacts(plan, exp_dir, sa, unit_list, blind_files)

    manifest = dict(
        independent_test=bool(plan['independent_test']),
        salt=plan['salt'],
        seed=int(plan['seed']),
        plan_sha256=sha256(json_text(plan).encode('utf-8')).hexdigest(),
        code=code_files(exp_dir),
        upstream_pins=upstream_pins,
        stage_a_manifest_sha256=sha256(sa_bytes).hexdigest(),
        units=_unit_rows(unit_list),
        blind_files=blind_files,
        label_a_pins=_label_pins(sa, unit_list, 'A'),
        label_h_pins=_label_h_registration(plan, sa, unit_list),
    )
    m_path = exp_dir / 'blind_manifest.json'
    payload = (json_text(manifest) + '\n').encode('utf-8')
    # BLIND FREEZE is a one-way boundary: never replace an existing seal.
    fd = os.open(m_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    blind_sha = digest_file(m_path)
    print(f'BLIND FREEZE {blind_sha}', flush=True)
    return manifest, blind_sha


def blind_seal(plan: dict, exp_dir: Path = EXP) -> tuple[dict, str]:
    with artifact_writer_lock(exp_dir, exclusive=True):
        return _blind_seal_locked(plan, exp_dir)


def _check_receipt_mode(path):
    if path.suffix == '.jsonl' and (path.is_symlink() or stat.S_IMODE(path.stat().st_mode) != 0o600):
        raise PermissionError(f'Invalid active receipt permissions: {path}')


def _expected_method_keys(plan):
    expected = {tag(m, 0, 0, view) for m in ZERO_METHODS for view in VIEWS}
    for k in map(int, plan['budgets']):
        for m, seeds in (
            ('random_dfr', plan['query_seeds']), ('simatta_dfr', plan['query_seeds']),
            ('entropy_dfr', [0]), ('naive_divdis_select', [0]),
            ('ad_v2_dir_anchored', [0]), ('ad_v2_unified', [0]),
        ):
            expected.update(tag(m, k, int(s), view) for s in seeds for view in VIEWS)
    k_div = int(plan['div_seed_budget'])
    for seed in plan['div_seeds']:
        expected.update(tag('ad_v2_dir_anchored', k_div, int(seed), view) for view in VIEWS)
    return expected


def _preflight_blind_artifacts(plan, exp_dir, sa, unit_list, blind_files):
    """Validate every blind artifact's complete matrix, roles and oracle journal before any H decode."""
    roles_by_dataset = {}
    for u in unit_list:
        info = sa['splits'][u.split_key]
        raw_split = read_pinned(exp_dir / 'results/assets' / info['path'], info['sha256'])
        roles_by_dataset.setdefault(u.dataset, {})[u.split_key] = json.loads(raw_split)
    for dataset, role_docs in roles_by_dataset.items():
        docs = list(role_docs.values())
        source = set(i for d in docs for i in d['train_ids'] + d['val_ids'] + d['cal_ids'])
        adaptations = [set(d['a_ids']) for d in docs]
        all_a = set().union(*adaptations)
        all_h = set(i for d in docs for i in d['h_ids'])
        if (source & all_a or source & all_h or all_a & all_h
                or sum(map(len, adaptations)) != len(all_a)):
            raise PermissionError(
                f'Cross-direction S/A/H role overlap in {dataset}: '
                f'S/A={len(source & all_a)}, S/H={len(source & all_h)}, '
                f'A/H={len(all_a & all_h)}, duplicate_A={sum(map(len, adaptations))-len(all_a)}'
            )
        for d in docs:
            if set(d.get('global_h_ids', [])) != all_h:
                raise PermissionError(f'Incomplete global H veto roster in {dataset}/{d.get("direction")}')
    for u in unit_list:
        key = u.split_key
        split = roles_by_dataset[u.dataset][key]
        a_expected = np.asarray(split['a_ids'], dtype=np.int64)
        h_expected = np.asarray(split['h_ids'], dtype=np.int64)
        source_ids = np.asarray(split['train_ids'] + split['val_ids'] + split['cal_ids'], dtype=np.int64)
        veto_ids = np.asarray(split.get('veto_h_ids', split['h_ids']), dtype=np.int64)
        veto = set(map(int, veto_ids)) | set(map(int, source_ids))
        expected_scope = f'{u.dataset}/{u.direction}'
        if (split.get('protocol_scope') != expected_scope
                or len(np.unique(a_expected)) != len(a_expected) or len(np.unique(h_expected)) != len(h_expected)
                or len(np.unique(veto_ids)) != len(veto_ids) or set(a_expected.tolist()) & veto
                or not set(h_expected.tolist()) <= set(veto_ids.tolist())
                or not set(np.asarray(split.get('global_h_ids', []), dtype=np.int64).tolist()) <= set(veto_ids.tolist())):
            raise PermissionError(f'Invalid pre-registered A/H/S role split on {u.name}')
        graph_info = sa['datasets'][u.dataset]
        graph_raw = read_pinned(exp_dir / 'results/assets' / graph_info['path'], graph_info['sha256'])
        with np.load(BytesIO(graph_raw), allow_pickle=False) as graphs:
            all_sizes = graphs['sizes'].astype(np.int64)
        meta_rel = f'results/blind/{u.name}.json'
        npz_rel = f'results/blind/{u.name}.npz'
        receipt_rel = f'results/receipts/{u.name}.jsonl'
        meta = json.loads(read_pinned(exp_dir / meta_rel, blind_files[meta_rel]))
        raw = read_pinned(exp_dir / npz_rel, blind_files[npz_rel])
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            required = {'A_ids', 'H_ids', 'H_sizes', 'Q5', 'score', 'logit'}
            if set(z.files) != required:
                raise PermissionError(f'Invalid blind prediction arrays on {u.name}')
            a_ids, h_ids, sizes, q5_mask, scores, logits = (z[k] for k in ('A_ids', 'H_ids', 'H_sizes', 'Q5', 'score', 'logit'))
        if (not np.array_equal(a_ids, a_expected) or not np.array_equal(h_ids, h_expected)
                or sizes.shape != h_ids.shape or not np.issubdtype(sizes.dtype, np.integer)
                or np.any(h_ids < 0) or np.any(h_ids >= len(all_sizes))
                or not np.array_equal(sizes, all_sizes[h_ids])):
            raise PermissionError(f'Blind role roster/size mismatch on {u.name}')
        expected_q5 = q5(h_ids, sizes) if u.dataset == 'molhiv' else np.empty(0, dtype=np.int64)
        if not np.array_equal(q5_mask, expected_q5):
            raise PermissionError(f'Blind Q5 mask mismatch on {u.name}')
        methods = meta.get('methods')
        if not isinstance(methods, dict) or set(methods) != _expected_method_keys(plan):
            raise PermissionError(f'Blind method matrix differs from registration on {u.name}')
        slots = []
        for value in methods.values():
            slot = value.get('slot') if isinstance(value, dict) else None
            if isinstance(slot, bool) or not isinstance(slot, int):
                raise PermissionError(f'Invalid prediction slot on {u.name}')
            slots.append(slot)
        if (scores.ndim != 2 or logits.shape != scores.shape or scores.shape[1] != len(h_ids)
                or scores.shape[0] == 0 or not np.isfinite(scores).all() or not np.isfinite(logits).all()
                or min(slots, default=-1) < 0 or max(slots, default=-1) >= scores.shape[0]
                or set(slots) != set(range(scores.shape[0]))):
            raise PermissionError(f'Invalid blind prediction matrix/slot map on {u.name}')
        if (meta.get('unit') != u.name or meta.get('dataset') != u.dataset or meta.get('direction') != u.direction
                or meta.get('backbone') != u.backbone or int(meta.get('seed', -1)) != u.seed
                or int(meta.get('n_a', -1)) != len(a_ids) or int(meta.get('n_h', -1)) != len(h_ids)):
            raise PermissionError(f'Blind metadata identity/count mismatch on {u.name}')
        qdiag = meta.get('query_diag', {})
        expected_q = {query_tag(s, k, seed) for s, k, seed in cohorts(plan)}
        if set(qdiag) != expected_q:
            raise PermissionError(f'Blind query diagnostics differ from registration on {u.name}')
        query_ids = meta.get('query_ids')
        if not isinstance(query_ids, dict) or set(query_ids) != expected_q:
            raise PermissionError(f'Blind query ID roster differs from registration on {u.name}')
        for cohort in expected_q:
            qd = qdiag[cohort]
            if (not isinstance(qd, dict) or set(qd) != {'k', 'pos', 'neg', 'min_count'}
                    or any(type(qd[k]) is not int for k in ('k', 'pos', 'neg', 'min_count'))
                    or qd['k'] <= 0 or qd['pos'] < 0 or qd['neg'] < 0
                    or qd['pos'] + qd['neg'] != qd['k']
                    or qd['min_count'] != min(qd['pos'], qd['neg'])):
                raise PermissionError(f'Invalid blind query diagnostic fields on {u.name}/{cohort}')
            ids = query_ids[cohort]
            if (not isinstance(ids, list) or len(ids) != qd['k']
                    or any(type(i) is not int for i in ids) or len(ids) != len(set(ids))):
                raise PermissionError(f'Invalid blind exact query ID list on {u.name}/{cohort}')
        if int(meta.get('transactions', -1)) != len(expected_q):
            raise PermissionError(f'Blind transaction count differs from registration on {u.name}')
        try:
            journal_raw = read_pinned(exp_dir / receipt_rel, blind_files[receipt_rel])
            events = [json.loads(line) for line in journal_raw.decode('utf-8').splitlines()]
        except Exception as exc:
            raise PermissionError(f'Invalid oracle journal on {u.name}') from exc
        if len(events) != 2 * len(expected_q):
            raise PermissionError(f'Oracle journal transaction inventory mismatch on {u.name}')
        receipt_rows = []
        for i in range(0, len(events), 2):
            reserve, row = events[i:i + 2]
            if (reserve.get('state') != 'reserved' or row.get('state') != 'complete'
                    or reserve.get('cohort') != row.get('cohort') or reserve.get('ids') != row.get('ids')):
                raise PermissionError(f'Oracle journal has incomplete/mismatched transaction on {u.name}')
            receipt_rows.append(row)
        if {r.get('cohort') for r in receipt_rows} != expected_q:
            raise PermissionError(f'Oracle journal cohort inventory mismatch on {u.name}')
        a_sha = sa['labels'][f'{key}_A']['sha256']
        for row in receipt_rows:
            cohort = row['cohort']
            qd = qdiag[cohort]
            ids = row.get('ids', [])
            labels = row.get('labels', [])
            expected_k = int(cohort.split('__K', 1)[1].split('__', 1)[0])
            if (ids != query_ids.get(cohort) or len(ids) != expected_k or len(set(ids)) != len(ids)
                    or any(i not in set(a_expected.tolist()) or i in veto for i in ids)
                    or int(qd.get('k', -1)) != expected_k
                    or int(row.get('count', -1)) != expected_k
                    or len(labels) != expected_k or any(type(y) is not int or y not in (0, 1) for y in labels)
                    or int(row.get('pos', -1)) != int(qd.get('pos', -2))
                    or int(row.get('pos', -1)) != sum(labels)
                    or row.get('label_sha256') != a_sha
                    or expected_k - int(row.get('pos', -1)) != int(qd.get('neg', -2))):
                raise PermissionError(f'Oracle receipt disagrees with query diagnostics on {u.name}/{cohort}')


def _verify_blind_manifest(plan: dict, exp_dir: Path, expected_blind_sha: str) -> tuple[dict, str]:
    if Path(exp_dir).resolve() == EXP.resolve():
        verify_registered_plan(exp_dir / 'configs/plan.json')
    m_path = exp_dir / 'blind_manifest.json'
    if not expected_blind_sha:
        raise PermissionError('Scoring requires the external BLIND FREEZE SHA-256')
    doc = json.loads(read_pinned(m_path, expected_blind_sha))
    # Re-verify code, upstream scripts, Stage-A manifest, blind files, and label pins
    current_code = code_files(exp_dir)
    if current_code != doc['code']:
        raise PermissionError('Code/config modified after BLIND FREEZE')
    if sha256(json_text(plan).encode('utf-8')).hexdigest() != doc['plan_sha256']:
        raise PermissionError('Run plan differs from BLIND FREEZE')
    expected_new = {name for name, cfg in plan['datasets'].items() if cfg['kind'] != 's6_molhiv'}
    expected_backbones = {bb for name in expected_new for bb in plan['datasets'][name]['backbones']}
    if (set(plan['p2']['new_datasets']) != expected_new
            or set(plan['p2']['backbones']) != expected_backbones
            or int(plan['p2']['budget']) not in set(map(int, plan['budgets']))):
        raise PermissionError('P2 scope differs from the complete registered plan matrix')
    if verify_upstream_pins(plan) != doc['upstream_pins']:
        raise PermissionError('Upstream pin roster differs from BLIND FREEZE')
    assets_dir = exp_dir / 'results/assets'
    sa_path = assets_dir / 'stage_a_manifest.json'
    sa = json.loads(read_pinned(sa_path, doc['stage_a_manifest_sha256']))
    unit_list = units(plan)
    if doc['units'] != _unit_rows(unit_list) or doc['blind_files'].keys() != set(_blind_paths(unit_list)):
        raise PermissionError('Blind artifact inventory differs from registered units')
    _verify_stage_a_files(sa, assets_dir, unit_list)
    for role in ('A', 'H'):
        expected_labels = _label_pins(sa, unit_list, 'A') if role == 'A' else _label_h_registration(plan, sa, unit_list)
        if doc[f'label_{role.lower()}_pins'] != expected_labels:
            raise PermissionError(f'{role} label inventory differs from the Stage-A manifest')
    for rel, expected in doc['blind_files'].items():
        _check_receipt_mode(exp_dir / rel)
        check_pin(exp_dir / rel, expected)
    _preflight_blind_artifacts(plan, exp_dir, sa, unit_list, doc['blind_files'])
    if doc['label_h_pins']['mode'] == 'deferred_raw':
        # Authenticate all target-bearing raw files before opening any H record.
        for ds, info in doc['label_h_pins']['pins'].items():
            kind = plan['datasets'][ds]['kind']
            if kind == 'tu':
                check_pin(DATASETS_DIR / ds / f'{ds}.zip', info['sha256'])
            elif kind == 'ogb':
                check_pin(DATASETS_DIR / 'ogbg-molbbbp' / 'bbbp.zip', info['sha256'])
            else:
                check_pin(DATASETS_DIR / 'ogbg-molhiv/hiv/raw/graph-label.csv.gz', info['sha256'])
    return doc, expected_blind_sha


def _score_one_unit(args):
    u_dict, plan, doc, exp_dir_str = args
    exp_dir = Path(exp_dir_str)
    u = Unit(u_dict['dataset'], u_dict['direction'], u_dict['backbone'], int(u_dict['seed']))

    npz_rel = f'results/blind/{u.name}.npz'
    json_rel = f'results/blind/{u.name}.json'
    meta = json.loads(read_pinned(exp_dir / json_rel, doc['blind_files'][json_rel]))
    prediction = read_pinned(exp_dir / npz_rel, doc['blind_files'][npz_rel])
    with np.load(BytesIO(prediction), allow_pickle=False) as z:
        a_ids, h_ids, h_sizes, q5_mask, scores_all = (z[k] for k in ('A_ids', 'H_ids', 'H_sizes', 'Q5', 'score'))
    h_roster_sha = sha256(np.asarray(h_ids, dtype=np.int64).tobytes()).hexdigest()

    la_info = doc['label_a_pins'][f'{u.split_key}_A']
    a_snapshot = read_pinned(exp_dir / la_info['path'], la_info['sha256'])
    with np.load(BytesIO(a_snapshot), allow_pickle=False) as za:
        if not np.array_equal(a_ids, za['ids']):
            raise PermissionError(f'Adaptation A ID mismatch on {u.name}')
        y_a = za['y']
    sa_bytes = read_pinned(exp_dir / 'results/assets/stage_a_manifest.json', doc['stage_a_manifest_sha256'])
    sa = json.loads(sa_bytes)
    split_info = sa['splits'][u.split_key]
    split_raw = read_pinned(exp_dir / 'results/assets' / split_info['path'], split_info['sha256'])
    split = json.loads(split_raw)
    if doc['label_h_pins']['mode'] == 'isolated':
        lh_info = doc['label_h_pins']['pins'][f'{u.split_key}_H']
        h_snapshot = read_pinned(exp_dir / lh_info['path'], lh_info['sha256'])
        with np.load(BytesIO(h_snapshot), allow_pickle=False) as zh:
            if not np.array_equal(h_ids, zh['ids']):
                raise PermissionError(f'Held-out H ID mismatch on {u.name}')
            y_h = zh['y']
    else:
        y_h = _raw_h_label(plan, u, h_ids, split)
    if (y_a.shape != a_ids.shape or y_h.shape != h_ids.shape
            or not np.isin(y_a, (0, 1)).all() or not np.isin(y_h, (0, 1)).all()):
        raise PermissionError(f'Invalid A/H label data on {u.name}')
    if scores_all.ndim != 2 or scores_all.shape[1] != len(h_ids) or not np.isfinite(scores_all).all():
        raise PermissionError(f'Invalid blind prediction matrix on {u.name}')

    # Determine minority class on A (class-polarity agnostic: works for ~3.5% pos on molhiv AND ~24% neg on molbbbp!)
    pi_a_pos = float(y_a.mean())
    minority_cls = 1 if pi_a_pos <= 0.5 else 0
    pi_a_min = min(pi_a_pos, 1.0 - pi_a_pos)
    pi_h_pos = float(y_h.mean())

    methods_map = meta['methods']
    metric_rows = {}
    for mkey, minfo in methods_map.items():
        s = scores_all[int(minfo['slot'])]
        rec = dict(
            auc=_safe_auc(y_h, s),
            ap=_safe_ap(y_h, s),
            same_v_auc=_same_size_auc(y_h, s, h_sizes, h_ids),
        )
        if len(q5_mask) > 0:
            rec['q5_auc'] = _safe_auc(y_h[q5_mask], s[q5_mask])
            rec['q5_ap'] = _safe_ap(y_h[q5_mask], s[q5_mask])
        metric_rows[mkey] = rec

    # Paired bootstrap at bootstrap_budget (K=20)
    b_rep = int(plan['bootstrap'])
    boot = {}
    boot_draws = {}
    for view in VIEWS:
        for k_boot in map(int, plan['budgets']):
            s_main = scores_all[int(methods_map[tag('ad_v2_dir_anchored', k_boot, 0, view)]['slot'])]
            comps = [
                ('gnn_raw', 0, 0),
                ('tent', 0, 0),
                ('fixed_fusion', 0, 0),
                ('dir_source_anchor|S', 0, 0),
                ('random_dfr', k_boot, None),
                ('simatta_dfr', k_boot, None),
            ]
            for cname, ck, cseed in comps:
                if cseed is None:
                    s_ref = np.stack([
                        scores_all[int(methods_map[tag(cname, ck, int(seed), view)]['slot'])]
                        for seed in plan['query_seeds']
                    ])
                else:
                    s_ref = scores_all[int(methods_map[tag(cname, ck, cseed, view)]['slot'])]
                boot_key = f'{view}__K{k_boot}__vs__{cname}'
                boot_rng = rng_for(plan, 'shared_h_bootstrap', u.dataset, u.direction, h_roster_sha)
                boot_row = _paired_bootstrap_delta(y_h, s_main, s_ref, b_rep, boot_rng)
                boot_draws[boot_key] = boot_row.pop('draws', np.empty(0)).tolist()
                boot[boot_key] = boot_row

    # Minority-class query enrichment diagnostics across strategies & budgets
    enrichment = {}
    qdiag = meta['query_diag']
    for k in plan['budgets']:
        k = int(k)
        for strat, seeds in (
            ('random', plan['query_seeds']),
            ('entropy', [0]),
            ('simatta', plan['query_seeds']),
            ('ad_v2_query', [0]),
        ):
            rates = []
            counts = []
            for s_id in seeds:
                qd = qdiag[query_tag(strat, k, s_id)]
                c_min = int(qd['pos'] if minority_cls == 1 else qd['neg'])
                counts.append(c_min)
                rates.append((c_min / k) / pi_a_min if pi_a_min > 0 else float('nan'))
            enrichment[f'{strat}__K{k}'] = dict(
                min_count_mean=float(np.mean(counts)),
                enrichment_mean=float(np.mean(rates)),
            )

    # Selected mu & divdis_v2 diagnostics
    dir_mu = {
        f'K{int(k)}': float(meta['method_diag'][f'ad_v2_dir_anchored__K{int(k)}__R0']['mu'])
        for k in plan['budgets']
    }
    div0 = meta['div_diag']['0']

    return dict(
        unit=u.name,
        dataset=u.dataset,
        direction=u.direction,
        backbone=u.backbone,
        seed=u.seed,
        n_s=int(meta['n_s']),
        n_a=int(meta['n_a']),
        n_h=int(meta['n_h']),
        delta_size=float(meta['delta_size']),
        up_scale=bool(meta['up_scale']),
        pi_a_pos=pi_a_pos,
        pi_a_min=pi_a_min,
        pi_h_pos=pi_h_pos,
        minority_cls=minority_cls,
        div0_fallbacks=int(div0['fallbacks']),
        div0_eff_cls=int(div0['effective_classes']),
        dir_mu=dir_mu,
        metrics=metric_rows,
        bootstrap=boot,
        _bootstrap_draws=boot_draws,
        enrichment=enrichment,
    )


def _method_unit_score(unit_rec: dict, method: str, k: int, view: str, plan: dict, metric: str = 'auc') -> float:
    m = unit_rec['metrics']
    if method in ZERO_METHODS:
        return float(m[tag(method, 0, 0, view)][metric])
    if method in ('random_dfr', 'simatta_dfr'):
        vals = [float(m[tag(method, k, s, view)][metric]) for s in plan['query_seeds']]
        return _nanmean(vals)
    return float(m[tag(method, k, 0, view)][metric])


def _aggregate_group(unit_recs: list[dict], plan: dict) -> dict:
    """Aggregate metrics across a group of units (averaging across seeds inside scopes first, then scopes)."""
    by_scope = {}
    for rec in unit_recs:
        sc = f'{rec["dataset"]}/{rec["direction"]}/{rec["backbone"]}'
        by_scope.setdefault(sc, []).append(rec)

    all_methods_zero = list(ZERO_METHODS)
    all_methods_active = list(ACTIVE_METHODS)

    out = dict(n_units=len(unit_recs), n_scopes=len(by_scope), views={})
    for view in VIEWS:
        v_doc = dict(zero={}, active={})
        for meth in all_methods_zero:
            sc_vals = {
                sc: {
                    met: _nanmean([_method_unit_score(r, meth, 0, view, plan, met) for r in rs])
                    for met in ('auc', 'ap', 'same_v_auc')
                }
                for sc, rs in by_scope.items()
            }
            v_doc['zero'][meth] = {
                met: _nanmean([v[met] for v in sc_vals.values()])
                for met in ('auc', 'ap', 'same_v_auc')
            }
            if unit_recs and all('q5_auc' in r['metrics'][tag(meth, 0, 0, view)] for r in unit_recs):
                for metric in ('q5_auc', 'q5_ap'):
                    v_doc['zero'][meth][metric] = _nanmean([
                        _nanmean([_method_unit_score(r, meth, 0, view, plan, metric) for r in rs])
                        for rs in by_scope.values()
                    ])

        for k in plan['budgets']:
            k = int(k)
            k_doc = {}
            for meth in all_methods_active:
                sc_vals = {
                    sc: {
                        met: _nanmean([_method_unit_score(r, meth, k, view, plan, met) for r in rs])
                        for met in ('auc', 'ap', 'same_v_auc')
                    }
                    for sc, rs in by_scope.items()
                }
                k_doc[meth] = {
                    met: _nanmean([v[met] for v in sc_vals.values()])
                    for met in ('auc', 'ap', 'same_v_auc')
                }
                # Across-seed std when single scope
                if len(by_scope) == 1:
                    rs = next(iter(by_scope.values()))
                    values = np.array([_method_unit_score(r, meth, k, view, plan, 'auc') for r in rs])
                    valid = values[~np.isnan(values)]
                    k_doc[meth]['auc_std'] = float(valid.std()) if len(valid) else float('nan')
                if unit_recs and all('q5_auc' in r['metrics'][tag(meth, k, 0, view)] for r in unit_recs):
                    for metric in ('q5_auc', 'q5_ap'):
                        k_doc[meth][metric] = _nanmean([
                            _nanmean([_method_unit_score(r, meth, k, view, plan, metric) for r in rs])
                            for rs in by_scope.values()
                        ])
            v_doc['active'][f'K{k}'] = k_doc
        out['views'][view] = v_doc

    # Div-seed 6-seed stability at K=20 for ad_v2_dir_anchored
    k_div = int(plan['div_seed_budget'])
    div_stab = {}
    for view in VIEWS:
        per_unit_means = []
        per_unit_stds = []
        for r in unit_recs:
            vals = [float(r['metrics'][tag('ad_v2_dir_anchored', k_div, ds, view)]['auc']) for ds in (0, *plan['div_seeds'])]
            per_unit_means.append(float(np.mean(vals)))
            per_unit_stds.append(float(np.std(vals)))
        div_stab[view] = dict(
            mean_auc=_nanmean(per_unit_means),
            mean_within_unit_std=_nanmean(per_unit_stds),
            max_within_unit_std=max((v for v in per_unit_stds if not np.isnan(v)), default=float('nan')),
        )
    out['div_seed_stability_K20'] = div_stab

    # Enrichment summary at K=20
    k_p2 = int(plan['p2']['budget'])
    enr = {}
    for strat in ('random', 'entropy', 'simatta', 'ad_v2_query'):
        enr[strat] = dict(
            min_count_mean=_nanmean([r['enrichment'][f'{strat}__K{k_p2}']['min_count_mean'] for r in unit_recs]),
            enrichment_mean=_nanmean([r['enrichment'][f'{strat}__K{k_p2}']['enrichment_mean'] for r in unit_recs]),
        )
    out['enrichment_K20'] = enr
    out['div0_fallbacks_mean'] = _nanmean([r['div0_fallbacks'] for r in unit_recs])
    out['div0_eff_cls_mean'] = _nanmean([r['div0_eff_cls'] for r in unit_recs])
    scope_boot = {}
    keys = set.intersection(*(set(r.get('_bootstrap_draws', {})) for r in unit_recs)) if unit_recs else set()
    for key in sorted(keys):
        scope_draws = {}
        scope_arrays = []
        for sc, rs in by_scope.items():
            arrays = [np.asarray(r['_bootstrap_draws'][key], dtype=np.float64) for r in rs]
            if not arrays or len({len(a) for a in arrays}) != 1 or not len(arrays[0]):
                continue
            reps = np.mean(np.stack(arrays), axis=0)
            scope_arrays.append(reps)
            scope_draws[sc] = dict(
                delta=_nanmean([r['bootstrap'][key]['delta'] for r in rs]),
                lo=float(np.quantile(reps, 0.025)),
                hi=float(np.quantile(reps, 0.975)),
            )
        if scope_arrays:
            macro_reps = np.mean(np.stack(scope_arrays), axis=0)
            scope_boot[key] = dict(
                complete=len(scope_draws) == len(by_scope),
                missing_scopes=sorted(set(by_scope) - set(scope_draws)),
                scopes=scope_draws,
                macro=dict(
                    delta=_nanmean([v['delta'] for v in scope_draws.values()]),
                    lo=float(np.quantile(macro_reps, 0.025)) if len(scope_draws) == len(by_scope) else float('nan'),
                    hi=float(np.quantile(macro_reps, 0.975)) if len(scope_draws) == len(by_scope) else float('nan'),
                ),
            )
        else:
            scope_boot[key] = dict(complete=False, missing_scopes=sorted(by_scope), scopes={},
                                   macro=dict(delta=float('nan'), lo=float('nan'), hi=float('nan')))
    out['synchronized_graph_bootstrap'] = scope_boot
    return out


def evaluate_p2_gate(agg: dict, plan: dict) -> dict:
    p2 = plan['p2']
    k_key = f'K{int(p2["budget"])}'

    def finite_contributions(datasets, directions, backbones, methods, views):
        selected = [u for u in units(plan) if u.dataset in datasets
                    and u.direction in directions and u.backbone in backbones]
        if not selected:
            return False
        for u in selected:
            rec = agg['units'].get(u.name)
            if rec is None:
                return False
            for method, budget in methods:
                seeds = plan['query_seeds'] if method in {'random_dfr', 'simatta_dfr'} and budget else [0]
                for view in views:
                    for seed in seeds:
                        row = rec['metrics'].get(tag(method, budget, int(seed), view))
                        if row is None or not np.isfinite(float(row.get('auc', float('nan')))):
                            return False
        return True

    # P2-1: Cross-dataset macro win on 3 brand-new datasets (NCI1, DD, molbbbp)
    new_macro = agg['summary']['new_3_datasets']
    p2_1_views = {}
    if new_macro['n_units'] > 0:
        for view in VIEWS:
            v = new_macro['views'][view]
            ours = v['active'][k_key]['ad_v2_dir_anchored']['auc']
            p2_1_views[view] = dict(
                ad_v2_dir_anchored=ours,
                vs_gnn_raw=ours - v['zero']['gnn_raw']['auc'],
                vs_fixed_fusion=ours - v['zero']['fixed_fusion']['auc'],
                vs_random_dfr=ours - v['active'][k_key]['random_dfr']['auc'],
                vs_simatta_dfr=ours - v['active'][k_key]['simatta_dfr']['auc'],
                passed=bool(
                    ours > v['zero']['gnn_raw']['auc']
                    and ours > v['zero']['fixed_fusion']['auc']
                    and ours > v['active'][k_key]['random_dfr']['auc']
                    and ours > v['active'][k_key]['simatta_dfr']['auc']
                ),
            )
    p2_1_complete = finite_contributions(
        set(p2['new_datasets']), {d for d in ('up', 'down') if any(
            d in cfg['directions'] for cfg in plan['datasets'].values())},
        {bb for ds in p2['new_datasets'] for bb in plan['datasets'][ds]['backbones']},
        [('ad_v2_dir_anchored', int(p2['budget'])), ('random_dfr', int(p2['budget'])),
         ('simatta_dfr', int(p2['budget'])), ('gnn_raw', 0), ('fixed_fusion', 0)], VIEWS,
    )
    p2_1_complete = p2_1_complete and all(
        new_macro['synchronized_graph_bootstrap'].get(
            f'{view}__K{int(p2["budget"])}__vs__{method}', {}).get('complete', False)
        for view in VIEWS for method in ('gnn_raw', 'fixed_fusion', 'random_dfr', 'simatta_dfr')
    )
    p2_1_pass = p2_1_complete and bool(p2_1_views) and all(v['passed'] for v in p2_1_views.values())

    # P2-2: Cross-backbone consistency on GCN, GIN, GINE (3 new datasets)
    p2_2_backbones = {}
    for bb in p2['backbones']:
        if bb not in agg['by_backbone_new']:
            continue
        b_doc = agg['by_backbone_new'][bb]['views']['single']
        ours = b_doc['active'][k_key]['ad_v2_dir_anchored']['auc']
        d_gnn = ours - b_doc['zero']['gnn_raw']['auc']
        d_dir = ours - b_doc['zero']['dir_source_anchor|S']['auc']
        p2_2_backbones[bb] = dict(
            auc=ours,
            vs_gnn_raw=d_gnn,
            vs_dir_anchor=d_dir,
            passed=bool(d_gnn > 0.0 and d_dir > 0.0),
        )
    p2_2_complete = finite_contributions(
        set(p2['new_datasets']), {'up', 'down'}, set(p2['backbones']),
        [('ad_v2_dir_anchored', int(p2['budget'])), ('gnn_raw', 0), ('dir_source_anchor|S', 0)],
        ('single',),
    )
    p2_2_complete = p2_2_complete and all(
        all(agg['by_backbone_new'][bb]['synchronized_graph_bootstrap'].get(
            f'single__K{int(p2["budget"])}__vs__{method}', {}).get('complete', False)
            for method in ('gnn_raw', 'dir_source_anchor|S'))
        for bb in p2['backbones'] if bb in agg['by_backbone_new']
    )
    p2_2_pass = p2_2_complete and set(p2_2_backbones) == set(p2['backbones']) and all(v['passed'] for v in p2_2_backbones.values())

    # P2-3: Rare-positive cross-backbone on molhiv H3 (GCN & GIN)
    p2_3_molhiv = {}
    for bb in ('gcn', 'gin'):
        sc_key = f'molhiv/up/{bb}'
        if sc_key not in agg['by_scope']:
            continue
        sc_doc = agg['by_scope'][sc_key]
        v = sc_doc['views']['single']
        ours = v['active'][k_key]['ad_v2_dir_anchored']['auc']
        enr = sc_doc['enrichment_K20']['ad_v2_query']['enrichment_mean']
        p2_3_molhiv[bb] = dict(
            auc=ours,
            enrichment=enr,
            vs_gnn_raw=ours - v['zero']['gnn_raw']['auc'],
            vs_fixed_fusion=ours - v['zero']['fixed_fusion']['auc'],
            vs_simatta_dfr=ours - v['active'][k_key]['simatta_dfr']['auc'],
            passed=bool(
                enr >= float(p2['min_enrichment_molhiv'])
                and ours > v['zero']['gnn_raw']['auc']
                and ours > v['zero']['fixed_fusion']['auc']
                and ours > v['active'][k_key]['simatta_dfr']['auc']
            ),
        )
    p2_3_complete = finite_contributions(
        {'molhiv'}, {'up'}, {'gcn', 'gin'},
        [('ad_v2_dir_anchored', int(p2['budget'])), ('gnn_raw', 0),
         ('fixed_fusion', 0), ('simatta_dfr', int(p2['budget']))],
        ('single',),
    )
    p2_3_complete = p2_3_complete and all(
        np.isfinite(float(agg['units'][u.name]['enrichment'].get(
            f'ad_v2_query__K{int(p2["budget"])}', {}).get('enrichment_mean', float('nan'))))
        for u in units(plan) if u.dataset == 'molhiv' and u.direction == 'up' and u.backbone in {'gcn', 'gin'}
    )
    p2_3_pass = p2_3_complete and set(p2_3_molhiv) == {'gcn', 'gin'} and all(v['passed'] for v in p2_3_molhiv.values())

    # P2-4: Bi-directional safety (up & down on 3 new datasets)
    p2_4_dirs = {}
    tol = float(p2['direction_noninferiority'])
    for d in ('up', 'down'):
        if d not in agg['by_direction_new']:
            continue
        v = agg['by_direction_new'][d]['views']['single']
        ours = v['active'][k_key]['ad_v2_dir_anchored']['auc']
        delta_dir = ours - v['zero']['dir_source_anchor|S']['auc']
        p2_4_dirs[d] = dict(auc=ours, vs_dir_anchor=delta_dir, passed=bool(delta_dir >= tol))
    p2_4_complete = finite_contributions(
        set(p2['new_datasets']), {'up', 'down'}, {bb for ds in p2['new_datasets']
                                                  for bb in plan['datasets'][ds]['backbones']},
        [('ad_v2_dir_anchored', int(p2['budget'])), ('dir_source_anchor|S', 0)], ('single',),
    )
    p2_4_complete = p2_4_complete and all(
        all(agg['by_direction_new'][d]['synchronized_graph_bootstrap'].get(
            f'single__K{int(p2["budget"])}__vs__{method}', {}).get('complete', False)
            for method in ('dir_source_anchor|S',))
        for d in ('up', 'down') if d in agg['by_direction_new']
    )
    p2_4_pass = p2_4_complete and set(p2_4_dirs) == {'up', 'down'} and all(v['passed'] for v in p2_4_dirs.values())

    return dict(
        P2_1_cross_dataset_macro=dict(passed=p2_1_pass, views=p2_1_views),
        P2_2_cross_backbone=dict(passed=p2_2_pass, backbones=p2_2_backbones),
        P2_3_molhiv_rare_pos=dict(passed=p2_3_pass, backbones=p2_3_molhiv),
        P2_4_bidirectional_safety=dict(passed=p2_4_pass, directions=p2_4_dirs),
        all_passed=bool(p2_1_pass and p2_2_pass and p2_3_pass and p2_4_pass),
    )


def _score_results(plan, exp_dir, jobs, expected_blind_sha):
    doc, blind_sha = _verify_blind_manifest(plan, exp_dir, expected_blind_sha=expected_blind_sha)
    tasks = [(u_dict, plan, doc, str(exp_dir)) for u_dict in doc['units']]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            unit_recs = list(ex.map(_score_one_unit, tasks))
    else:
        unit_recs = [_score_one_unit(t) for t in tasks]

    expected_units = {u.name for u in units(plan)}
    got_units = [r['unit'] for r in unit_recs]
    if len(got_units) != len(set(got_units)) or set(got_units) != expected_units:
        raise PermissionError('Scored unit matrix differs from the full registered dataset/direction/backbone/seed scope')

    new_ds = set(plan['p2']['new_datasets'])
    new_recs = [r for r in unit_recs if r['dataset'] in new_ds]

    by_scope = {}
    for r in unit_recs:
        by_scope.setdefault(f'{r["dataset"]}/{r["direction"]}/{r["backbone"]}', []).append(r)

    by_dataset = {}
    for r in unit_recs:
        by_dataset.setdefault(r['dataset'], []).append(r)

    by_dataset_dir = {}
    for r in unit_recs:
        by_dataset_dir.setdefault(f'{r["dataset"]}/{r["direction"]}', []).append(r)

    by_backbone_new = {}
    for r in new_recs:
        by_backbone_new.setdefault(r['backbone'], []).append(r)

    by_direction_new = {}
    for r in new_recs:
        by_direction_new.setdefault(r['direction'], []).append(r)

    agg = dict(
        blind_sha256=blind_sha,
        n_units=len(unit_recs),
        summary=dict(
            all_4_datasets=_aggregate_group(unit_recs, plan),
            new_3_datasets=_aggregate_group(new_recs, plan),
        ),
        by_dataset={k: _aggregate_group(v, plan) for k, v in sorted(by_dataset.items())},
        by_dataset_dir={k: _aggregate_group(v, plan) for k, v in sorted(by_dataset_dir.items())},
        by_backbone_new={k: _aggregate_group(v, plan) for k, v in sorted(by_backbone_new.items())},
        by_direction_new={k: _aggregate_group(v, plan) for k, v in sorted(by_direction_new.items())},
        by_scope={k: _aggregate_group(v, plan) for k, v in sorted(by_scope.items())},
        units={r['unit']: r for r in unit_recs},
    )
    agg['p2_gate'] = evaluate_p2_gate(agg, plan)
    for rec in unit_recs:
        rec.pop('_bootstrap_draws', None)

    return agg, blind_sha


def _scored_outputs(agg, plan, blind_sha):
    from s12_report import render_report

    aggregate = json_text(agg)
    report = render_report(agg, plan)
    diagnostic = json_text(dict(
        blind_sha256=blind_sha,
        results_aggregate_sha256=sha256(aggregate.encode('utf-8')).hexdigest(),
        report_sha256=sha256(report.encode('utf-8')).hexdigest(),
        units=len(agg['units']),
        p2_all_passed=bool(agg['p2_gate']['all_passed']),
    ))
    return {'results_aggregate.json': aggregate, 'REPORT.md': report, 'diagnostic_manifest.json': diagnostic}


def score_all(plan: dict, exp_dir: Path = EXP, *, jobs: int = 4, expected_blind_sha: str | None = None) -> tuple[dict, str, str]:
    agg, blind_sha = _score_results(plan, exp_dir, jobs, expected_blind_sha)
    outputs = _scored_outputs(agg, plan, blind_sha)
    for name, contents in outputs.items():
        save_text(exp_dir / name, contents)
    return agg, blind_sha, digest_file(exp_dir / 'diagnostic_manifest.json')


def verify_independent(plan: dict, exp_dir: Path = EXP, *, blind_sha256: str, jobs: int = 4) -> dict:
    """Independently re-verify blind manifest, all files, and re-score every unit from scratch."""
    if not blind_sha256:
        raise PermissionError('Independent verify requires the external BLIND FREEZE SHA-256')
    previous = load_json(exp_dir / 'diagnostic_manifest.json')
    if previous['blind_sha256'] != blind_sha256:
        raise PermissionError('Scored outputs refer to a different BLIND FREEZE')
    check_pin(exp_dir / 'results_aggregate.json', previous['results_aggregate_sha256'])
    check_pin(exp_dir / 'REPORT.md', previous['report_sha256'])

    agg, actual_blind_sha = _score_results(plan, exp_dir, jobs, blind_sha256)
    outputs = _scored_outputs(agg, plan, actual_blind_sha)
    for name, contents in outputs.items():
        check_pin(exp_dir / name, sha256(contents.encode('utf-8')).hexdigest())

    result = dict(
        blind_sha256=actual_blind_sha,
        diagnostic_sha256=digest_file(exp_dir / 'diagnostic_manifest.json'),
        units=len(agg['units']),
        rescored=True,
    )
    print(f'INDEPENDENT VERIFY {result}', flush=True)
    return result
