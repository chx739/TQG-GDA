"""Rescore sealed snapshots, enforce historical AUC parity, and evaluate P3b."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from decimal import Decimal
import gzip
from io import BytesIO
from itertools import chain
import json
import math
import os
from zipfile import BadZipFile, ZipFile

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from s10_stats import PairAUC
from s11b_v2_io import query_tag, rng_for, tag
from s11b_v2_oracle import LabelFile
from s12_datasets import _read_raw_label_subset
from s12_io import DATASETS_DIR
from s13b_engine import ACTIVE, QUERIED, STABILITY, VIEWS, ZERO, zero_methods
from s13b_io import canonical_path, check_digest, check_private, digest, encode, file_hash, private_file, publish, read_bound
from s13b_registry import validate_graph_roster
from s13b_seal import assert_external_digest, preflight


def _track2_label_asset(registry, u):
    label_pins = registry.blind[2]['label_h_pins']
    if label_pins['mode'] == 'isolated':
        path, expected = registry.stage_asset('labels', f'{u.split_key}_H')
        return ('npz', path, expected, None)
    if label_pins['mode'] != 'deferred_raw':
        raise PermissionError('Unregistered evaluation label channel')
    info = label_pins['pins'][u.dataset]
    kind = registry.upstream[2]['datasets'][u.dataset]['kind']
    if kind == 'tu':
        return ('tu', DATASETS_DIR / u.dataset / f'{u.dataset}.zip', info['sha256'],
                f'{u.dataset}/{u.dataset}_graph_labels.txt')
    if kind == 'ogb':
        return ('ogb_zip', DATASETS_DIR / 'ogbg-molbbbp/bbbp.zip', info['sha256'], 'bbbp/raw/graph-label.csv.gz')
    if kind == 's6_molhiv':
        return ('ogb', DATASETS_DIR / 'ogbg-molhiv/hiv/raw/graph-label.csv.gz', info['sha256'], None)
    raise PermissionError(f'Unknown raw evaluation label format {kind}')


def _validate_isolated_h_header(raw, ids, name):
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        if len(archive.files) != 2 or set(archive.files) != {'ids', 'y'}:
            raise PermissionError(f'Unexpected isolated H asset members for {name}')
        roster = archive['ids']
        if roster.dtype.kind not in 'iu' or not np.array_equal(roster, ids):
            raise PermissionError(f'Isolated H asset differs from the sealed roster for {name}')
    with ZipFile(BytesIO(raw)) as archive, archive.open('y.npy') as stream:
        version = np.lib.format.read_magic(stream)
        readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        if version not in readers:
            raise PermissionError(f'Unregistered isolated H label array format for {name}')
        shape, _, dtype = readers[version](stream)
        if shape != roster.shape or dtype.kind not in 'biuf':
            raise PermissionError(f'Invalid isolated H label array header for {name}')
        byte_count = sum(len(chunk) for chunk in iter(lambda: stream.read(65536), b''))
        if byte_count != roster.size * dtype.itemsize:
            raise PermissionError(f'Invalid isolated H label array payload length for {name}')


def _validate_deferred_h_layout(kind, raw, member, n_graphs):
    """Validate the member and graph count without interpreting label values."""
    with ExitStack() as stack:
        stream = BytesIO(raw)
        if member is not None:
            archive = stack.enter_context(ZipFile(stream))
            if archive.namelist().count(member) != 1 or archive.getinfo(member).is_dir():
                raise PermissionError(f'Deferred H archive lacks its unique registered label member {member}')
            stream = stack.enter_context(archive.open(member))
        if kind in ('ogb', 'ogb_zip'):
            stream = stack.enter_context(gzip.GzipFile(fileobj=stream))
        first = stream.readline()
        is_header = kind in ('ogb', 'ogb_zip') and first.lstrip().split(b',', 1)[0].strip().lower() in (
            b'graph_label', b'label',
        )
        records = stream if is_header or not first else chain((first,), stream)
        if sum(1 for _ in records) != n_graphs:
            raise PermissionError('Deferred H label member length differs from its registered graph domain')


def _validate_fixed_h_structure(reader, dataset):
    if reader.spec.compressed:
        reader.stream.seek(0)
        with gzip.GzipFile(fileobj=reader.stream) as stream:
            # Gzip validates the complete member while seeking. Do not return
            # records outside the authorized offsets to the application.
            byte_count = stream.seek(0, os.SEEK_END)
        if byte_count != 2 * reader.spec.count:
            raise PermissionError(f'Track 1 compressed H channel has an invalid byte length for {dataset}')
    reader._check()


def _validate_fixed_h_values(reader, ids, dataset):
    allowed_bytes = (b'0\n', b'1\n')
    if reader.spec.compressed:
        reader.stream.seek(0)
        with gzip.GzipFile(fileobj=reader.stream) as stream:
            for gid in ids:
                stream.seek(2 * gid)
                if stream.read(2) not in allowed_bytes:
                    raise PermissionError(f'Track 1 H label channel has a malformed fixed-width record for {dataset}')
    else:
        fd = reader.stream.fileno()
        if any(os.pread(fd, 2, 2 * gid) not in allowed_bytes for gid in ids):
            raise PermissionError(f'Track 1 H label channel has a malformed fixed-width record for {dataset}')
    reader._check()


def _deferred_h_values(kind, raw, member, ids, n_graphs, classes):
    try:
        values = _read_raw_label_subset(kind, (raw, member) if member else raw, ids, n_graphs)
    except (ValueError, EOFError, OSError, BadZipFile):
        raise PermissionError('Malformed deferred H label in the registered roster') from None
    if not np.isin(values, classes).all():
        raise PermissionError('Deferred H label exceeds its registered class domain')
    return values


@contextmanager
def authenticated_h_sources(registry, snapshots):
    """Authenticate every H asset before the first evaluation label is decoded."""
    granted_ids, track2 = defaultdict(set), {}
    grants = {unit.name: tuple(snapshots[unit.name].roles.h.tolist()) for unit in registry.units}
    for unit in registry.units:
        if unit.track == 1:
            granted_ids[unit.native.dataset].update(grants[unit.name])
        else:
            validate_graph_roster(list(grants[unit.name]), registry.splits[unit.native.split_key]['n_graphs'],
                                  f'Track 2 H for {unit.name}')
            track2[unit.native.split_key] = _track2_label_asset(registry, unit.native)
    with ExitStack() as stack:
        fixed = {dataset: stack.enter_context(LabelFile(registry.a1.label_spec(dataset), ids))
                 for dataset, ids in granted_ids.items()}
        frozen = {}
        for kind, path, expected, _ in set(track2.values()):
            if kind == 'npz':
                with private_file(path, os.O_RDONLY) as stream:
                    before = check_private(path, stream)
                    raw = stream.read()
                    after = check_private(path, stream)
                    if (before.st_mtime_ns, before.st_ctime_ns) != (after.st_mtime_ns, after.st_ctime_ns):
                        raise PermissionError('Isolated H asset changed while authenticating')
                check_digest(digest(raw), expected, path)
            else:
                raw = read_bound(path, expected)
            frozen[(path, expected)] = raw
        for dataset, reader in fixed.items():
            _validate_fixed_h_structure(reader, dataset)
        isolated = {}
        deferred = defaultdict(set)
        for unit in registry.units:
            if unit.track != 2:
                continue
            kind, path, expected, member = track2[unit.native.split_key]
            if kind == 'npz':
                _validate_isolated_h_header(frozen[path, expected], grants[unit.name], unit.name)
                isolated[path, expected] = unit.name
            else:
                split = registry.splits[unit.native.split_key]
                key = kind, path, expected, member, split['n_graphs'], tuple(split['label_classes'])
                deferred[key].update(grants[unit.name])
        for kind, path, expected, member, n_graphs, _ in deferred:
            _validate_deferred_h_layout(kind, frozen[path, expected], member, n_graphs)

        for dataset, reader in fixed.items():
            _validate_fixed_h_values(reader, sorted(granted_ids[dataset]), dataset)
        for identity, name in isolated.items():
            with np.load(BytesIO(frozen[identity]), allow_pickle=False) as archive:
                if not np.isin(archive['y'], (0, 1)).all():
                    raise PermissionError(f'Nonbinary isolated H label for {name}')
        for (kind, path, expected, member, n_graphs, classes), allowed in deferred.items():
            _deferred_h_values(kind, frozen[path, expected], member, np.asarray(sorted(allowed)), n_graphs, classes)
        yield grants, fixed, {key: (kind, frozen[path, expected], member)
                              for key, (kind, path, expected, member) in track2.items()}


def evaluation_labels(registry, unit, roles, sources):
    u = unit.native
    grants, fixed, track2 = sources
    if tuple(roles.h.tolist()) != grants[unit.name]:
        raise PermissionError(f'H label request differs from the sealed roster for {unit.name}')
    if unit.track == 1:
        return fixed[u.dataset].read(roles.h.tolist())

    kind, raw, member = track2[u.split_key]
    if kind == 'npz':
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            return z['y']
    split = registry.splits[u.split_key]
    selected = _deferred_h_values(kind, raw, member, roles.h, split['n_graphs'], split['label_classes'])
    return (selected == split['positive_label']).astype(np.int64)


def collect_evaluation_labels(registry, snapshots):
    labels, decoded = {}, {}
    with authenticated_h_sources(registry, snapshots) as sources:
        for unit in registry.units:
            roles = snapshots[unit.name].roles
            channel = unit.native.dataset if unit.track == 1 else unit.native.split_key
            key = unit.track, channel, roles.h.tobytes()
            if key not in decoded:
                decoded[key] = evaluation_labels(registry, unit, roles, sources)
            labels[unit.name] = decoded[key]
    return labels


def auc(y, scores):
    if np.unique(y).size != 2:
        return None
    return float(roc_auc_score(y, scores))


def mean_required(values):
    values = list(values)
    if not values or any(v is None or not math.isfinite(v) for v in values):
        raise ValueError('Missing or nonfinite required score')
    # Use the recorded decimal values so repeated seed means preserve exact P3b boundaries.
    return float(sum(Decimal(str(float(v))) for v in values) / len(values))


def mean_optional(values):
    values = list(values)
    return mean_required(values) if values and all(v is not None for v in values) else None


def metric_row(y, score, size, tail):
    row = dict(auc=auc(y, score), ap=float(average_precision_score(y, score)),
               same_v_auc=PairAUC(y, size, score, 0).score()['auc'])
    if len(tail):
        row['q5_auc'] = auc(y[tail], score[tail])
        row['q5_ap'] = float(average_precision_score(y[tail], score[tail])) if row['q5_auc'] is not None else None
    return row


def enrichment(answers, plan):
    out = {}
    for k in plan['budgets']:
        reference = {}
        for seed in plan['query_seeds']:
            ids, y = answers[query_tag('random', k, seed)]
            reference.update(zip(ids, y, strict=True))
        reference_pos = sum(reference.values()) / len(reference)
        minority = int(reference_pos <= .5)
        frac = min(reference_pos, 1. - reference_pos)
        for strategy in ('random', 'simatta', 'ad_v2_query'):
            seeds = plan['query_seeds'] if strategy != 'ad_v2_query' else (0,)
            counts = [sum(label == minority for label in answers[query_tag(strategy, k, seed)][1])
                      for seed in seeds]
            out[f'{strategy}__K{k}'] = dict(random_unique_n=len(reference), random_estimated_minority=frac,
                                            minority_class=minority, counts=counts,
                                            enrichment=float(np.mean(counts)) / k / frac if frac else None)
    return out


def bootstrap_auc(y, scores, reps):
    _, n, win = PairAUC(y, np.zeros(len(y), dtype=np.int64), scores, 0).counts(reps)
    if np.any(n <= 0):
        raise ValueError('Single-class paired bootstrap draw')
    return win / n


def shared_graph_weights(rosters, truths, count, rng):
    """Project one shared graph draw stream onto each potentially overlapping H roster."""
    graph_ids = np.unique(np.concatenate(rosters))
    lookup = []
    for ids in rosters:
        index = np.full(len(graph_ids), -1, dtype=np.int64)
        index[np.searchsorted(graph_ids, ids)] = np.arange(len(ids))
        lookup.append(index)
    result = [[] for _ in rosters]
    for _ in range(100 * count):
        chunks = [[] for _ in rosters]
        remaining = [len(ids) for ids in rosters]
        while any(remaining):
            stream = rng.integers(0, len(graph_ids), size=len(graph_ids))
            for i, index in enumerate(lookup):
                if remaining[i]:
                    local = index[stream]
                    hits = local[local >= 0][:remaining[i]]
                    chunks[i].append(hits)
                    remaining[i] -= len(hits)
        draw = [np.bincount(np.concatenate(chunks[i]), minlength=len(ids)).astype(np.int32)
                for i, ids in enumerate(rosters)]
        if all(0 < weights @ y < len(y) for weights, y in zip(draw, truths, strict=True)):
            for out, weights in zip(result, draw, strict=True):
                out.append(weights)
            if len(result[0]) == count:
                return [np.stack(out) for out in result]
    raise ValueError('Too few jointly valid paired H resamples')


def registered_bootstrap(plan, units, snapshots, labels):
    by_dataset = defaultdict(list)
    for unit in units:
        by_dataset[unit.dataset].append(unit)
    result = {}
    for dataset, members in by_dataset.items():
        canonical, permutations, classes = {}, {}, {}
        for unit in members:
            ids = snapshots[unit.name].roles.h
            y = labels[unit.name]
            if y.shape != ids.shape or not np.isin(y, (0, 1)).all() or np.unique(y).size != 2:
                raise ValueError(f'Invalid or single-class evaluation labels on {unit.name}')
            for gid, label in zip(ids.tolist(), y.tolist(), strict=True):
                if classes.setdefault(gid, label) != label:
                    raise PermissionError(f'Evaluation label for shared graph {gid} differs in {dataset}')
            order = np.argsort(ids, kind='stable')
            key = tuple(ids[order].tolist())
            canonical[key] = ids[order], y[order]
            permutations[unit.name] = key, np.argsort(order)
        rosters, truths = zip(*canonical.values(), strict=True)
        rng = rng_for(plan, 'paired-global-H-bootstrap', dataset)
        by_key = dict(zip(canonical, shared_graph_weights(rosters, truths, plan['bootstrap'], rng), strict=True))
        for unit in members:
            key, reverse = permutations[unit.name]
            result[unit.name] = by_key[key][:, reverse]
    return result


def base_tags(method, budget, view, plan):
    seeds = plan['query_seeds'] if method in QUERIED else (0,)
    return [tag(method, budget, seed, view) for seed in seeds]


def unit_bootstrap(plan, unit, snapshot, y, metrics, weights):
    k = plan['gate_budget']
    slots = snapshot.metadata['methods']
    cache, draws, points = {}, {}, {}
    for view in VIEWS:
        for method in (*zero_methods(unit), *QUERIED, *ACTIVE):
            budget = 0 if method in zero_methods(unit) else k
            tags = base_tags(method, budget, view, plan)
            values = []
            for name in tags:
                slot = slots[name]
                if slot not in cache:
                    cache[slot] = bootstrap_auc(y, snapshot.scores[slot], weights)
                values.append(cache[slot])
            key = tag(method, budget, 0, view)
            draws[key] = np.mean(values, axis=0)
            points[key] = mean_required(metrics[t]['auc'] for t in tags)
    return points, draws


def summarize_pair(point, draws):
    return dict(delta=float(point), lo=float(np.quantile(draws, .025)), hi=float(np.quantile(draws, .975)))


def pairs(points, draws):
    for view in VIEWS:
        rows = [t for t in points if t.endswith(f'__{view}')]
        for name in rows:
            method = name.split('__')[0]
            if method not in (*ACTIVE, *QUERIED):
                continue
            for base in rows:
                if name != base:
                    yield f'{name}__vs__{base}', summarize_pair(points[name] - points[base], draws[name] - draws[base])


def score_unit(plan, unit, snapshot, y, historical, weights):
    roles = snapshot.roles
    if y.shape != roles.h.shape or not np.isin(y, (0, 1)).all() or np.unique(y).size != 2:
        raise ValueError(f'Invalid or single-class evaluation labels on {unit.name}')
    scores = snapshot.scores
    slots = snapshot.metadata['methods']
    by_slot = [metric_row(y, score, roles.h_sizes, roles.q5) for score in scores]
    metrics = {key: by_slot[slot] for key, slot in slots.items()}
    observed = {key: metrics[key]['auc'] for key in historical if key in metrics}
    reference = {key: auc(y, scores) if isinstance(scores, np.ndarray) else scores
                 for key, scores in historical.items()}
    point, draws = unit_bootstrap(plan, unit, snapshot, y, metrics, weights)
    row = dict(unit=unit.row(), metrics=metrics, bootstrap=dict(pairs(point, draws)), n_h=len(y),
               positives_h=int(y.sum()), enrichment=enrichment(snapshot.answers, plan),
               updates=snapshot.metadata['updates'], delta_size=snapshot.metadata['delta_size'],
               up_scale=snapshot.metadata['up_scale'], committee=snapshot.metadata['committee'])
    return row, point, draws, {k: abs(v - reference[k]) for k, v in observed.items()}, reference


def _score_task(args):
    return score_unit(*args)


def parity_keys(plan, unit):
    for view in VIEWS:
        for method in zero_methods(unit):
            yield tag(method, 0, 0, view)
        for budget in plan['budgets']:
            for method in ('ad_v2_dir_anchored', 'ad_v2_unified'):
                yield tag(method, budget, 0, view)
        for seed in plan['div_seeds']:
            yield tag('ad_v2_dir_anchored', plan['gate_budget'], seed, view)


def historical_records(registry, snapshots):
    """Open historical score tables only after full S13b blind preflight."""
    plan = registry.plan
    references, tracks = {}, {}
    for track, diag in registry.diagnostic.items():
        expected = diag['files']['results_aggregate.json'] if track == 1 else diag['results_aggregate_sha256']
        path = canonical_path(registry.paths[track], 'results_aggregate.json')
        tracks[track] = json.loads(read_bound(path, expected))
        if tracks[track]['blind_sha256'] != diag['blind_sha256']:
            raise PermissionError(f'Track {track} historical aggregate differs from the sealed lineage')
    old_scope_keys = {u.scope for u in registry.units if u.track == 1}
    old_units = {u.name for u in registry.units if u.track == 2}
    if set(tracks[1]['scopes']) != old_scope_keys or set(tracks[2]['units']) != old_units:
        raise PermissionError('Historical tables differ from the complete frozen scope/unit grid')
    checked_scopes = {}
    for unit in registry.units:
        keys = tuple(parity_keys(plan, unit))
        if unit.track == 2:
            table = tracks[2]['units'][unit.name]['metrics']
            references[unit.name] = {key: registered_auc(table[key]['auc']) for key in keys}
            continue
        primary = tuple(key for key in keys if key.split('__')[2] == 'R0')
        series = {key: _track1_scope_seed_keys(key, registry.upstream[1]['div_seeds']) for key in primary}
        if unit.scope not in checked_scopes:
            table = tracks[1]['scopes'][unit.scope]['all']['points']
            scope = {}
            for key, members in series.items():
                metric = table[_track1_tag(key)]['auc']
                if type(metric['n_seeds']) is not int or metric['n_seeds'] != len(members):
                    raise PermissionError(f'Historical Track 1 AUC seed count differs on {unit.scope}/{key}')
                scope[key] = (registered_auc(metric['primary']), registered_auc(metric['mean']), members)
            checked_scopes[unit.scope] = scope
        historical_keys = sorted(set(keys).union(*(set(members) for members in series.values())))
        files = registry.blind[1]['files']
        stem = f'results/{unit.name}'
        meta, pred = (read_bound(canonical_path(registry.paths[1], stem + suffix), files[stem + suffix])
                      for suffix in ('/blind_artifacts.json', '/blind_predictions.npz'))
        slots = json.loads(meta)['methods']
        with np.load(BytesIO(pred), allow_pickle=False) as z:
            if not np.array_equal(z['H_ids'], snapshots[unit.name].roles.h):
                raise PermissionError(f'Track 1 historical H roster differs for {unit.name}')
            scores = z['score']
        if scores.ndim != 2 or scores.shape[1] != len(snapshots[unit.name].roles.h) or not np.isfinite(scores).all():
            raise PermissionError(f'Track 1 historic score array is invalid for {unit.name}')
        if any(type(slots[_track1_tag(key)]['slot']) is not int
               or not 0 <= slots[_track1_tag(key)]['slot'] < len(scores) for key in historical_keys):
            raise PermissionError(f'Track 1 historic score slots are invalid for {unit.name}')
        references[unit.name] = {key: scores[slots[_track1_tag(key)]['slot']] for key in historical_keys}
    return checked_scopes, references


def registered_auc(value):
    if type(value) not in (int, float) or not 0. <= value <= 1.:
        raise PermissionError('Historical AUC is missing or outside its valid range')
    return float(value)


def _track1_tag(key):
    return 'gine_raw' + key[len('gnn_raw'):] if key.startswith('gnn_raw__') else key


def _track1_scope_seed_keys(key, div_seeds):
    method, budget, _, view = key.split('__')
    seeds = (0, *div_seeds) if method in ('ad_v2_dir_anchored', 'ad_v2_unified') else (0,)
    return tuple(f'{method}__{budget}__R{s}__{view}' for s in seeds)


def parity_audit(plan, units, rows, errors, historical_scopes, old_aucs):
    scopes = defaultdict(list)
    for unit in units:
        if unit.track == 1:
            scopes[unit.scope].append(unit)
    report = {}
    tol = plan['parity_auc_tolerance']
    for track in (1, 2):
        checks = {f'{u.name}/{key}': value for u in units if u.track == track
                  for key, value in errors[u.name].items()}
        if track == 1:
            for scope, members in scopes.items():
                for key, (expected, expected_mean, seed_keys) in historical_scopes[scope].items():
                    actual = mean_required(rows[u.name]['metrics'][key]['auc'] for u in members)
                    checks[f'{scope}/{key}'] = abs(actual - expected)
                    # S13b records only the preregistered seeds. Validate the
                    # rest of each historical scope mean from its frozen H vectors.
                    mean = mean_required(mean_required(
                        rows[u.name]['metrics'][seed_key]['auc'] if seed_key in rows[u.name]['metrics']
                        else old_aucs[u.name][seed_key] for u in members
                    ) for seed_key in seed_keys)
                    checks[f'{scope}/{key}/seed_mean'] = abs(mean - expected_mean)
        mean_required(checks.values())
        worst = max(checks, key=checks.__getitem__)
        report[str(track)] = dict(n_checks=len(checks), max_auc_error=checks[worst], worst=worst,
                                  passed=checks[worst] <= tol)
        if not report[str(track)]['passed']:
            raise PermissionError(f'Track {track} parity failed at {worst}: {checks[worst]:.9g} exceeds {tol}')
    return dict(passed=True, tolerance=tol, tracks=report)


def _scope_points(members, plan):
    rows = [r[0] for r in members]
    points = {}
    for view in VIEWS:
        for k in (0, *plan['budgets']):
            selected = set(rows[0]['metrics'])
            method_names = sorted({key.split('__')[0] for key in selected if key.endswith(f'__K{k}__R0__{view}')})
            for method in method_names:
                keys = base_tags(method, k, view, plan)
                by_key = [row['metrics'][name] for row in rows for name in keys]
                point = {metric: mean_optional(v.get(metric) for v in by_key)
                         for metric in ('auc', 'ap', 'same_v_auc', 'q5_auc', 'q5_ap')}
                point['auc'] = mean_required(v['auc'] for v in by_key)
                points[tag(method, k, 0, view)] = point
    return points


def _aggregate_points(members):
    keys = set.intersection(*(set(member) for member in members))
    return {name: {metric: mean_optional(r[name][metric] for r in members)
                   for metric in ('auc', 'ap', 'same_v_auc', 'q5_auc', 'q5_ap')} for name in sorted(keys)}


def _combine_bootstrap(members):
    point_docs, draw_docs = zip(*members, strict=True)
    keys = sorted(set.intersection(*(set(p) for p in point_docs)))
    return ({k: mean_required(p[k] for p in point_docs) for k in keys},
            {k: np.mean([d[k] for d in draw_docs], axis=0) for k in keys})


def _stability(plan, row):
    k = plan['gate_budget']
    return {
        tag(method, k, 0, view): dict(
            mean_auc=mean_required(vals), std_auc=float(np.std(vals)), by_seed=vals,
        )
        for method in STABILITY for view in VIEWS
        for vals in [[row['metrics'][tag(method, k, seed, view)]['auc'] for seed in (0, *plan['div_seeds'])]]
    }


def scope_axes(units):
    axes = defaultdict(set)
    for unit in units:
        for axis, value in (('track', unit.track), ('dataset', unit.dataset), ('backbone', unit.backbone),
                            ('direction', unit.direction), ('dataset_direction', f'{unit.dataset}/{unit.direction}')):
            axes[f'{axis}/{value}'].add(unit.scope)
    axes['all'] = {u.scope for u in units}
    axes['new_datasets'] = {u.scope for u in units if u.dataset in ('DD', 'NCI1', 'ogbg-molbbbp')}
    return axes


def aggregate(plan, units, outputs, parity, blind_sha):
    groups = defaultdict(list)
    for unit in units:
        groups[unit.scope].append(outputs[unit.name][:3])
    points = {scope: _scope_points(rows, plan) for scope, rows in groups.items()}
    boot = {scope: _combine_bootstrap([r[1:] for r in rows]) for scope, rows in groups.items()}
    summaries = {}
    for name, selection in sorted(scope_axes(units).items()):
        scopes = sorted(selection)
        summaries[name] = dict(scopes=scopes, points=_aggregate_points([points[s] for s in scopes]),
                               bootstrap=dict(pairs(*_combine_bootstrap([boot[s] for s in scopes]))))
    rows = {name: rec[0] for name, rec in outputs.items()}
    for row in rows.values():
        row['div_seed_stability'] = _stability(plan, row)
    return dict(schema=1, blind_sha256=blind_sha, units=rows, n_units=len(units), n_scopes=len(groups),
                scopes={key: dict(points=val, bootstrap=dict(pairs(*boot[key]))) for key, val in points.items()},
                axes=summaries, parity=parity, p3b=evaluate_p3b(plan, points, summaries, units))


def evaluate_p3b(plan, scopes, axes, units):
    k = plan['gate_budget']
    thresholds = plan['p3b']
    registered_axes = scope_axes(units)
    if (set(scopes) != registered_axes['all'] or set(axes) != set(registered_axes)
            or any(axes[name]['scopes'] != sorted(members) for name, members in registered_axes.items())):
        raise KeyError('P3b scope membership differs from the complete registered matrix')
    gate = {f'P3b-{n}': {} for n in range(1, 5)}
    main = 'ad_v4_unified'
    direction = 'ad_v4_dir_sym'
    anchor = 'dir_source_anchor|S'
    v2 = 'ad_v2_dir_anchored'

    def record(group, check, actual, limit, *, strict=False):
        value = mean_required([actual])
        gate[group][check] = dict(value=value, threshold=limit, strict=strict,
                                  passed=value > limit if strict else value >= limit)

    def value(table, method, view='single'):
        return mean_required([table[tag(method, 0 if method in (*ZERO, 'tent') else k, 0, view)]['auc']])

    def direction_delta(key, table, baseline, limit):
        difference = Decimal(str(value(table, direction))) - Decimal(str(value(table, baseline)))
        record('P3b-1', key, float(difference), limit)

    def compare_group(number, axis, baselines):
        table = axes[axis]['points']
        if not axes[axis]['scopes']:
            raise ValueError(f'Empty registered P3b group {axis}')
        for view in VIEWS:
            for baseline in baselines:
                record(number, f'{axis}/{view}/vs/{baseline}', value(table, main, view) - value(table, baseline, view),
                       0., strict=True)

    dd = scopes['DD/up/gin']
    hiv = scopes['molhiv/up/gcn']
    for table, scope in ((dd, 'DD/up/gin'), (hiv, 'molhiv/up/gcn')):
        direction_delta(f'{scope}/vs/{anchor}', table, anchor, thresholds['direction_noninferiority'])
    direction_delta(f'DD/up/gin/vs/{v2}', dd, v2, thresholds['dd_gain'])
    for scope, suffix in (('mol/full_gine/H3', 'full_h3'), ('molhiv/up/gin', 'hiv_gin')):
        record('P3b-1', scope, value(scopes[scope], direction), thresholds['direction_' + suffix])
        record('P3b-2', scope, value(scopes[scope], main), thresholds['unified_' + suffix])

    comparison = ('fixed_fusion', anchor, *QUERIED)
    compare_group('P3b-2', 'new_datasets', ('gnn_raw', 'tent', *comparison))
    compare_group('P3b-3', 'track/1', comparison)
    record('P3b-3', 'track/1/wl', value(axes['track/1']['points'], main, 'wl'), thresholds['track1_wl'])
    for axis in ('backbone/gcn', 'backbone/gin', 'backbone/gine', 'direction/up', 'direction/down'):
        compare_group('P3b-4', axis, ('gnn_raw', *comparison, 'ad_v2_unified'))
    compare_group('P3b-4', 'all', tuple(m for m in (*ZERO, *QUERIED, *ACTIVE) if m != main))
    return dict(passed=all(v['passed'] for checks in gate.values() for v in checks.values()),
                gates={key: dict(passed=all(v['passed'] for v in checks.values()), checks=checks)
                       for key, checks in gate.items()})


def _report(result):
    status = lambda passed: '通过' if passed else '未通过'
    lines = ['# S13b 评分台账', '', f"共 {result['n_units']} 单元，{result['n_scopes']} Scope。",
             '', '## 回放一致性', '', '| 轨道 | 检查数 | 最大 AUC 偏差 |',
             '| --- | ---: | ---: |']
    for key, track in result['parity']['tracks'].items():
        lines.append(f"| {key} | {track['n_checks']} | {track['max_auc_error']:.9g} |")
    lines.extend(['', '## P3b 门槛', '', '| 门槛 | 验收项 | 值 | 阈值 | 结果 |',
                  '| --- | --- | ---: | ---: | --- |'])
    for key, gate in result['p3b']['gates'].items():
        for check, v in gate['checks'].items():
            lines.append(f"| {key} | {check.replace('|', '&#124;')} | {v['value']:.6f} | "
                         f"{v['threshold']:.6f} | {status(v['passed'])} |")
    lines.extend(['', '完整逐单元指标、双视图、稳定性及配对区间见 [results_aggregate.json](results_aggregate.json)。', ''])
    return '\n'.join(lines).encode()


def score_stage(folder, registry, expected, jobs, *, verify=False):
    previous = assert_external_digest(folder, expected)
    _, snapshots = preflight(folder, registry, previous, jobs=jobs)
    diagnostic_path = canonical_path(folder, 'diagnostic_manifest.json')
    outputs = {key: canonical_path(folder, key) for key in ('results_aggregate.json', 'REPORT.md')}
    recorded = None
    if verify:
        recorded = json.loads(diagnostic_path.read_bytes())
        if (recorded['blind_sha256'] != expected or set(recorded['files']) != set(outputs)
                or recorded['units'] != len(registry.units)
                or any(file_hash(path) != recorded['files'][key] for key, path in outputs.items())):
            raise PermissionError('Diagnostic artifacts differ from their seal')
    elif diagnostic_path.exists():
        raise PermissionError('Score artifacts already sealed. Use verify to rescore.')

    historic_scopes, historical = historical_records(registry, snapshots)
    labels = collect_evaluation_labels(registry, snapshots)
    boot = registered_bootstrap(registry.plan, registry.units, snapshots, labels)
    args = [(registry.plan, u, snapshots[u.name], labels[u.name], historical[u.name], boot[u.name])
            for u in registry.units]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            scored = list(pool.map(_score_task, args))
    else:
        scored = [_score_task(task) for task in args]
    scores = {u.name: rec for u, rec in zip(registry.units, scored, strict=True)}
    rows = {name: rec[0] for name, rec in scores.items()}
    parity = parity_audit(registry.plan, registry.units, rows, {name: v[3] for name, v in scores.items()},
                          historic_scopes, {name: v[4] for name, v in scores.items()})
    result = aggregate(registry.plan, registry.units, scores, parity, expected)
    payload = {'results_aggregate.json': encode(result), 'REPORT.md': _report(result)}
    diag = dict(blind_sha256=expected, units=result['n_units'], p3b_passed=result['p3b']['passed'],
                parity_passed=parity['passed'], files={key: digest(raw) for key, raw in payload.items()})
    if verify:
        if diag != recorded or any(path.read_bytes() != payload[key] for key, path in outputs.items()):
            raise PermissionError('Independent rescoring differs from sealed score outputs')
    else:
        for key, path in outputs.items():
            publish(path, payload[key])
        publish(diagnostic_path, encode(diag))
    return dict(blind_sha256=expected, diagnostic_sha256=digest(encode(diag)), units=result['n_units'],
                rescored=verify, parity_passed=parity['passed'], p3b_passed=result['p3b']['passed'])
