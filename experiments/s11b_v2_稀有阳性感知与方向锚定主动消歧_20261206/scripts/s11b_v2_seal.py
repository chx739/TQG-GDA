"""Validate complete blind batches and active query receipts before any H evaluation access."""
from hashlib import sha256
from io import BytesIO
import json
import os
from zipfile import BadZipFile

import numpy as np

from s11b_v2_io import (
    ANCHORS,
    DIR_ANCHORED_METHODS,
    OFFICIAL_FALLBACK_METHODS,
    QUERY_METHODS,
    blind_files,
    cohorts,
    encode,
    methods,
    oracle_files,
    query_tag,
    rng_for,
    save,
    scored_files,
    tag,
    units,
)
from s11b_v2_oracle import QueryLedger, identity, load_journal
from s11b_v2_query import entropy, order
from s10_blind import fusion_calls, fusion_cut
from s10_seal import code_hashes, receipt
from s10_stats import q5
from s9_math import fusion


def safe_path(folder, path):
    expected = folder.resolve() / path.relative_to(folder)
    if path.resolve() != expected or path.is_symlink():
        raise PermissionError(f'Unsafe artifact path {path}')


def artifact(folder, path, *, private=False):
    safe_path(folder, path)
    if not path.is_file():
        raise PermissionError(f'Missing artifact {path}')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as stream:
        start = os.fstat(stream.fileno())
        if private and start.st_mode & 0o077:
            raise PermissionError('Query journal is not private')
        expected = identity(start)
        raw = stream.read()
        if identity(os.fstat(stream.fileno())) != expected or identity(path.stat()) != expected:
            raise PermissionError(f'Artifact moved while reading {path}')
    return raw


def digest(raw):
    return sha256(raw).hexdigest()


def bind(folder, name, payload, verify):
    path = folder / name
    safe_path(folder, path)
    raw = encode(payload)
    if verify:
        if artifact(folder, path) != raw:
            raise PermissionError(f'Invalid or altered {name}')
    else:
        if path.is_symlink():
            raise PermissionError(f'Unsafe {name}')
        save(path, payload)
    return digest(raw)


def validate_queries(meta, grant, plan):
    grid = {query_tag(*row): row for row in cohorts(plan)}
    if meta['eligible'] != len(grant.allowed) or set(meta['queries']) != set(grid):
        raise PermissionError('Missing active query transaction')
    random_ids = {str(k): set() for k in plan['budgets']}
    for key, (strategy, k, _) in grid.items():
        row = meta['queries'][key]
        lengths = [k]
        rounds = row['rounds']
        if len(lengths) != len(rounds) or set(row['updates']) != set(QUERY_METHODS[strategy]):
            raise PermissionError('Unexpected query rounds or updater set')
        seen, positives = set(), 0
        for record, n in zip(rounds, lengths, strict=True):
            ids, pos = record['ids'], record['positives']
            if (len(ids) != n or any(type(i) is not int for i in ids)
                    or len(set(ids)) != n or seen.intersection(ids) or not set(ids) <= grant.allowed
                    or type(pos) is not int or not 0 <= pos <= n):
                raise PermissionError('Unauthorized or invalid active query record')
            positives += pos
            seen.update(ids)
        if type(row['queried_positives']) is not int or row['queried_positives'] != positives:
            raise PermissionError('Inconsistent active hit count')
        if strategy == 'random':
            random_ids[str(k)].update(seen)
    if set(meta['random_reference']) != set(random_ids):
        raise PermissionError('Incomplete uniform-query reference')
    for budget, ids in random_ids.items():
        row = meta['random_reference'][budget]
        hits = [meta['queries'][query_tag('random', int(budget), s)]['queried_positives'] for s in plan['query_seeds']]
        if (row['n'] != len(ids) or type(row['positives']) is not int
                or not max(hits) <= row['positives'] <= min(len(ids), sum(hits))):
            raise PermissionError('Inconsistent uniform-query reference')
    return {k: {v: row[v] for v in ('queried_positives', 'rounds')} for k, row in meta['queries'].items()}


def validate_unit(u, meta, f, assets, plan):
    a_ids, h_ids, grant = assets.rosters(u)
    expected = {tag(*v) for v in methods(plan)}
    if (meta['unit'] != vars(u) or set(meta['methods']) != expected or meta['n_a'] != len(a_ids)
            or not 0 < meta['source_prior'] < 1 or meta['source_prior'] != assets.source_prior(u)
            or set(meta['hyp']) != {str(i) for i in [0, *plan['div_seeds']]}):
        raise PermissionError('Invalid blind unit grid or source prior')
    if not np.array_equal(f['A_ids'], a_ids) or not np.array_equal(f['H_ids'], h_ids):
        raise PermissionError('Invalid frozen A or H roster order')
    sizes_a, sizes = assets.role_sizes(u, a_ids, h_ids)
    sizes_s = assets.source_train_sizes(u)
    expected_delta = float(np.median(sizes_a) - np.median(sizes_s))
    expected_up = bool(expected_delta > 0.)
    if (meta['groups'].get('delta_size') != expected_delta
            or meta['groups'].get('up_scale') is not expected_up):
        raise PermissionError('Invalid directional gate metadata')

    expected_q5 = q5(f['H_ids'], sizes) if u.dataset == 'mol' and u.case == 'H3' else []
    keys = {'A_ids', 'H_ids', 'H_sizes', 'Q5', 'score', 'logit', 'calls', 'ref_score', 'anchor_a'}
    if (set(f) != keys or any(not np.issubdtype(f[k].dtype, np.integer) for k in ('A_ids', 'H_ids', 'H_sizes', 'Q5'))
            or not np.array_equal(f['H_sizes'], sizes) or not np.array_equal(f['Q5'], expected_q5)):
        raise PermissionError('Invalid held size registration')
    a_size = dict(zip(a_ids, sizes_a, strict=True))
    if (set(meta['query_sizes']) != set(meta['queries']) or any(
            list(meta['query_sizes'][k]) != [a_size[i] for r in row['rounds'] for i in r['ids']]
            for k, row in validate_queries(meta, grant, plan).items())):
        raise PermissionError('Incorrect active query size coverage')

    anchor = assets.anchor(u)
    s10_old = assets.frozen_scores(u)
    s11a_old = assets.s11a_scores(u)
    shape = f['score'].shape
    if (len(shape) != 2 or not 0 < shape[0] <= len(expected) or shape[1] != len(h_ids)
            or f['logit'].shape != shape or f['calls'].shape != shape or f['calls'].dtype != np.bool_
            or f['ref_score'].shape != (shape[0], len(anchor.refs))
            or f['anchor_a'].shape != (len(a_ids), len(ANCHORS))
            or any(f[key].dtype != np.float64 or not np.isfinite(f[key]).all()
                   for key in ('score', 'logit', 'anchor_a', 'ref_score'))):
        raise PermissionError('Invalid frozen prediction arrays')

    fix, gine = tag('fixed_fusion', 0, 0, 'single'), tag('gine_raw', 0, 0, 'single')
    budget = int((anchor.h.gine > 0).sum())
    source_prior = meta['source_prior']
    method_to_strategy = {m: s for s, ms in QUERY_METHODS.items() for m in ms}
    slots = set()

    for name, k, seed, view in methods(plan):
        key = tag(name, k, seed, view)
        row = meta['methods'][key]
        slot = row['slot']
        fallback = False
        if k:
            prefix = method_to_strategy[name]
            fallback = meta['queries'][query_tag(prefix, k, seed)]['updates'][name]['fallback']
        is_official = view == 'single' and (key == fix or (fallback and name in OFFICIAL_FALLBACK_METHODS))
        rule = 'fusion' if view == 'wl' else 'official' if is_official else 'binary'
        tie = tag(name, k, seed, 'single') if view == 'wl' else gine if is_official else None
        has_logit = not (name == 'wl_raw' and view == 'single' and u.dataset == 'mol')
        if (type(slot) is not int or not 0 <= slot < shape[0] or row['has_logit'] is not has_logit
                or row['tie'] != tie or row['rule'] != rule):
            raise PermissionError('Invalid frozen method index or score rule')
        scores, logits, ref = f['score'][slot], f['logit'][slot], f['ref_score'][slot]
        cutoff = budget if u.dataset == 'mut' else float(np.quantile(ref, 1. - source_prior))
        if row['threshold'] != cutoff or type(row['threshold']) is not type(cutoff):
            raise PermissionError('Frozen method threshold differs from its A reference')

        if fallback and view == 'single':
            if name == 'ad_v2_reweight':
                base_a = s11a_old['plain_source_ridge|single__A'][anchor.refs]
                base_h = s11a_old['plain_source_ridge|single__H']
                if (not np.allclose(ref, base_a, atol=plan['parity'], rtol=0)
                        or not np.allclose(scores, base_h, atol=plan['parity'], rtol=0)
                        or not np.array_equal(scores, logits)):
                    raise PermissionError('Active reweight fallback differs from frozen plain_source_ridge')
            elif name in DIR_ANCHORED_METHODS:
                use_sw = expected_up or (name == 'v2_no_dir_anchor_dir_anchored')
                carrier = 'size_weighted_wl/1' if use_sw else 'plain_source_ridge'
                base_a = s11a_old[carrier + '|single__A'][anchor.refs]
                base_h = s11a_old[carrier + '|single__H']
                if (not np.allclose(ref, base_a, atol=plan['parity'], rtol=0)
                        or not np.allclose(scores, base_h, atol=plan['parity'], rtol=0)
                        or not np.array_equal(scores, logits)):
                    raise PermissionError('Directional anchored fallback differs from frozen source anchor')

        if rule == 'fusion':
            base_slot = meta['methods'][tie]['slot']
            base_ref = f['ref_score'][base_slot]
            wl_ref = anchor.a.wl[anchor.refs]
            if (not np.array_equal(ref, fusion(base_ref, wl_ref, base_ref, wl_ref))
                    or not np.array_equal(scores, fusion(f['score'][base_slot], anchor.h.wl, base_ref, wl_ref))):
                raise PermissionError('Frozen WL fusion differs from its paired method')
        if rule == 'official':
            calls = anchor.h.fixed_calls
            fixed_slot = meta['methods'][fix]['slot']
            if slot != fixed_slot:
                raise PermissionError('Official fallback differs from frozen fusion')
        elif rule == 'fusion' and u.dataset == 'mut':
            base_slot = meta['methods'][tie]['slot']
            cut = fusion_cut(ref, f['ref_score'][base_slot], anchor.a.ids[anchor.refs], anchor.a.gine[anchor.refs])
            calls = fusion_calls(scores, f['score'][base_slot], anchor.h.ids, cut)
            if not np.array_equal(logits, anchor.alpha * (scores - cut[0])):
                raise PermissionError('Frozen Mutagenicity fusion logits differ')
        else:
            calls = logits > 0 if u.dataset == 'mut' else logits >= 0
            if rule == 'fusion' and not np.array_equal(logits, anchor.alpha * scores + anchor.intercept):
                raise PermissionError('Frozen molhiv fusion logits differ')
        if not np.array_equal(calls, f['calls'][slot]):
            raise PermissionError('Frozen calls differ from their cutoff')
        slots.add(slot)

    if slots != set(range(shape[0])):
        raise PermissionError('Unused prediction slots')

    parity_keys = {
        'plain_source_ridge_s10a',
        'plain_source_ridge',
        'size_weighted_wl/1|S',
        'dir_source_anchor|S',
        'exposure_hazard|S',
    }
    if (set(meta['parity']) != {'A', 'H'}
            or any(set(row) != parity_keys for row in meta['parity'].values())
            or any(not np.isfinite(v) or v < 0 or v >= plan['parity']
                   for row in meta['parity'].values() for v in row.values())):
        raise PermissionError('Invalid source replay error')

    dir_carrier = 'size_weighted_wl/1' if expected_up else 'plain_source_ridge'
    anchor_specs = (
        ('gine_raw', anchor.a.gine, anchor.h.gine, anchor.h.gine),
        ('wl_raw', anchor.a.wl, anchor.h.wl, anchor.h.wl),
        ('fixed_fusion', anchor.a.rank, anchor.h.rank, anchor.h.fusion),
        ('plain_source_ridge', s11a_old['plain_source_ridge|single__A'],
         s11a_old['plain_source_ridge|single__H'], s11a_old['plain_source_ridge|single__H']),
        ('size_weighted_wl/1|S', s11a_old['size_weighted_wl/1|single__A'],
         s11a_old['size_weighted_wl/1|single__H'], s11a_old['size_weighted_wl/1|single__H']),
        ('dir_source_anchor|S', s11a_old[dir_carrier + '|single__A'],
         s11a_old[dir_carrier + '|single__H'], s11a_old[dir_carrier + '|single__H']),
        ('exposure_hazard|S', s10_old['exposure_partial_id|S|single__A'],
         s10_old['exposure_partial_id|S|single__H'], s10_old['exposure_partial_id|S|single__H_logit']),
    )
    for i, (name, exp_a, exp_h, exp_lh) in enumerate(anchor_specs):
        if name != ANCHORS[i]:
            raise AssertionError('Anchor spec order mismatch')
        slot = meta['methods'][tag(name, 0, 0, 'single')]['slot']
        if (not np.array_equal(f['anchor_a'][:, i], exp_a)
                or not np.array_equal(f['score'][slot], exp_h)
                or not np.array_equal(f['logit'][slot], exp_lh)
                or not np.array_equal(f['ref_score'][slot], exp_a[anchor.refs])):
            raise PermissionError(f'Frozen anchor prediction differs for {name}')

    return validate_queries(meta, grant, plan)


def validate_ledger(u, assets, plan, meta, registration, raw):
    a, _, grant = assets.rosters(u)
    grid = list(cohorts(plan))
    if len(registration) != len(grid):
        raise PermissionError('Incomplete query registration')
    a = np.asarray(a)
    allowed = np.array([i for i, gid in enumerate(a.tolist()) if gid in grant.allowed])
    ranked = order(a, entropy(assets.anchor(u).a.gine), allowed)
    by_key = {}
    for row, (strategy, k, seed) in zip(registration, grid, strict=True):
        if row['key'] != query_tag(strategy, k, seed) or row['rounds'] != [k]:
            raise PermissionError('Query registration differs from the plan')
        if strategy in ('random', 'entropy'):
            expected = (rng_for(plan, u.name, 'uniform', seed).permutation(allowed)
                        if strategy == 'random' else ranked)[:k]
            if a[expected].tolist() != row['first']:
                raise PermissionError('Frozen uniform or entropy proposal differs')
        by_key[row['key']] = row['first']
    ab_k = plan['ablation_budget']
    sim_key = query_tag('simatta_style', ab_k, 0)
    ab_sim_key = query_tag('v2_simatta_query', ab_k, 0)
    if ab_sim_key in by_key and by_key[ab_sim_key] != by_key[sim_key]:
        raise PermissionError('v2_simatta_query proposal differs from simatta_style seed 0')

    ledger = QueryLedger(grant, registration)
    for row in load_journal(BytesIO(raw)):
        ledger.commit(row)
    for key, rounds in ledger.audit().items():
        if rounds != meta['queries'][key]['rounds']:
            raise PermissionError('Query audit differs from exact broker receipts')
    for k in plan['budgets']:
        labels = {}
        for seed in plan['query_seeds']:
            row = ledger.entries[query_tag('random', k, seed), 0]
            for i, y in zip(row['ids'], row['labels'], strict=True):
                if i in labels and labels[i] != y:
                    raise PermissionError('The same A label changed across receipts')
                labels[i] = y
        if meta['random_reference'][str(k)] != dict(n=len(labels), positives=sum(labels.values())):
            raise PermissionError('Uniform reference differs from the active-label receipts')


def unit_snapshot(folder, u, assets, plan, prior=None):
    paths = (*blind_files(folder, u), *oracle_files(folder, u))
    blobs = []
    digests = {}
    for path in paths:
        raw = artifact(folder, path, private=path.suffix == '.jsonl')
        name = path.relative_to(folder).as_posix()
        digests[name] = digest(raw)
        if prior is not None and digests[name] != prior[name]:
            raise PermissionError(f'Changed blind artifact {name}')
        blobs.append(raw)
    meta = json.loads(blobs[0])
    with np.load(BytesIO(blobs[1]), allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise PermissionError('Duplicate frozen prediction keys')
        arrays = {key: archive[key] for key in archive.files}
    audit = validate_unit(u, meta, arrays, assets, plan)
    validate_ledger(u, assets, plan, meta, json.loads(blobs[2]), blobs[3])
    return meta, arrays, audit, digests


def blind_seal(folder, plan, assets, *, verify=False, snapshot=False):
    name = 'blind_manifest.json'
    if verify and not (folder / name).is_file():
        raise PermissionError('A complete S11B-v2 blind seal is required')
    try:
        log = folder / 'unit_tests.log'
        test_bytes = artifact(folder, log)
        test = json.loads(test_bytes)
        if (json.loads(artifact(folder, folder / 'configs/plan.json')) != plan or not test['count'] > 0
                or test != receipt(folder, test['count'], test['transcript'])
                or not test['transcript'].endswith(f'{test["count"]} passed\n')):
            raise PermissionError('Invalid test receipt or plan')
        code = code_hashes(folder)
        roster = units(plan)
        label_sha = assets.label_digests()
        prior = json.loads(artifact(folder, folder / name)) if verify else None
        if verify and (prior['code'] != code or prior['upstream'] != assets.pins
                       or prior['label_sha256'] != label_sha):
            raise PermissionError('Changed inputs since blind freeze')
        files, audits, parsed = {'unit_tests.log': digest(test_bytes)}, {}, {}
        for u in roster:
            meta, arrays, audit, unit_hashes = unit_snapshot(
                folder, u, assets, plan, prior['files'] if verify else None,
            )
            files.update(unit_hashes)
            audits[u.name] = audit
            if snapshot:
                parsed[u.name] = meta, arrays
        payload = dict(
            schema=1,
            code=code,
            upstream=assets.pins,
            files=files,
            query_audit=audits,
            label_sha256=label_sha,
            units=[vars(u) for u in roster],
            independent_test=False,
            diagnostic_only=True,
        )
        token = bind(folder, name, payload, verify)
        return (token, parsed) if snapshot else token
    except (OSError, ValueError, KeyError, TypeError, EOFError, IndexError, BadZipFile) as error:
        raise PermissionError(f'Invalid S11B-v2 blind seal: {error}') from error


def diagnostic_seal(folder, plan, token, *, verify=False, snapshot=False):
    names = ('REPORT.md', 'results_summary.json', 'results_aggregate.json')
    try:
        paths = [folder / name for name in names] + [p for u in units(plan) for p in scored_files(folder, u)]
        contents = {p.relative_to(folder).as_posix(): artifact(folder, p) for p in paths}
        code = bind(
            folder,
            'diagnostic_manifest.json',
            dict(schema=1, blind_sha256=token, files={k: digest(v) for k, v in contents.items()}),
            verify,
        )
        return (code, contents) if snapshot else code
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PermissionError(f'Invalid S11B-v2 diagnostic seal: {error}') from error
