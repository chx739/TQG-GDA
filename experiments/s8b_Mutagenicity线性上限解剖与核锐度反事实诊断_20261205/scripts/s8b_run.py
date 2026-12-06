"""Independent blind and diagnostic execution for S8b."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import fcntl
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from s8b_assets import EXP_B, FrozenS8, check_close, read_h_labels, units_b
from s8b_features import feature_paths, load_features
from s8b_measure import evaluate_blind
from s8b_oracle import diagnostic_oracle
from s8b_pairs import blind_sharpness, geometry_path
from s8b_probes import blind_alignment, blind_pooling, block_drift, frame, source_vectors, verify_anchors
from s8b_storage import blind_manifest, blind_path, final_manifest, register, scored_path
from common import TORCH_PYTHON, Unit, encode_json, load, publish, save, sha
from runner import run_workers


def run_tests(folder):
    with TemporaryDirectory(prefix='s8b-pytest-') as temp:
        cmd = [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
               '--basetemp', temp + '/fixtures', str(EXP_B / 'tests')]
        result = subprocess.run(cmd, cwd=temp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout.decode(), end='', flush=True)
    result.check_returncode()
    publish(folder / 'unit_tests.log', result.stdout)


def get_data(folder, frozen, unit):
    arrays = load_features(folder, unit.split, unit.seed)
    return frame(arrays, frozen.unit(unit))


def blind_unit(folder, frozen, unit, plan):
    data = get_data(folder, frozen, unit)
    source = frozen.source_truth(unit.split, data.roles['source'] + data.roles['calibration'])
    optimizer = frozen.plan['optimizer']
    errors = verify_anchors(data, source, frozen.plan, plan['tolerances']['s8_anchor'])
    geo = load(geometry_path(folder, unit.split, unit.case))
    source_y, _ = source_vectors(data, source)
    align = blind_alignment(data, plan['align'])
    frozen_fixed = data.s8['methods']['fixed_fusion']
    for key in ('score', 'natural', 'equal', 'order'):
        if not np.array_equal(frozen_fixed[key], align['gine_raw']['wl_fusion'][key]):
            raise ValueError(f'S8 fixed fusion parity failed for {key}')
    result = dict(unit=vars(unit), ids=data.ids, s8_sha256=plan['s8_sha256'],
                  anchors={**errors, **geo['anchors']}, block_drift=block_drift(data, plan['align']['std_min']),
                  alignment=align, pooling=blind_pooling(data, source, plan, optimizer),
                  sharpness=blind_sharpness(data, source_y, geo, unit, plan, optimizer))
    save(blind_path(folder, unit), result)
    print('BLIND', unit.name, flush=True)


def score_unit(folder, frozen, unit, labels, plan):
    path = blind_path(folder, unit)
    data = get_data(folder, frozen, unit)
    blind = load(path)
    if blind['ids'] != data.ids.tolist() or len(labels) != len(data.ids):
        raise ValueError('Scoring input differs from the sealed H roster')
    geo = load(geometry_path(folder, unit.split, unit.case))
    source = frozen.source_truth(unit.split, data.roles['source'] + data.roles['calibration'])
    y, y_cal = source_vectors(data, source)
    scored = evaluate_blind(data, blind, labels, y, y_cal)
    oracle = diagnostic_oracle(data, labels, y, geo, blind, plan, frozen.plan['optimizer'])
    save(scored_path(folder, unit), dict(unit=vars(unit), blind_sha256=sha(path), scored=scored,
                                        diagnostic_oracle=oracle))
    print('[DIAGNOSTIC-ORACLE]', unit.name, flush=True)


def audit_anchors(folder, frozen, plan):
    tol = plan['tolerances']
    for split in plan['splits']:
        for seed in plan['seeds']:
            _, path = feature_paths(folder, split, seed)
            feature_meta = load(path)
            arrays = load_features(folder, split, seed)
            historic = frozen.features(split, seed)
            ix = historic.indices(arrays['ids'])
            if ((feature_meta['split'], feature_meta['seed'], feature_meta['cases'], feature_meta['graphs']) !=
                    (split, seed, plan['cases'], len(ix)) or feature_meta['s8_sha256'] != plan['s8_sha256']):
                raise ValueError('Cached feature identity differs')
            expected_errors = {
                'gine_decomposition': check_close('head reconstruction', arrays['head_bias'] + arrays['terms'].sum(axis=1),
                                                  historic.gine[ix], tol['gine_decomposition']),
                'mean_max': check_close('mean-max pooling', arrays['mean_max'], historic.last_layer_128[ix],
                                        tol['mean_max']),
            }
            if expected_errors != feature_meta['errors']:
                raise ValueError('Cached feature error receipt differs')
            for field, saved in (('full', historic.full_prehead_256), ('gine', historic.gine), ('wl', historic.wl)):
                if not np.array_equal(arrays[field], saved[ix]):
                    raise ValueError(f'Frozen feature parity failed for {field}')
        for case in plan['cases']:
            geo = load(geometry_path(folder, split, case))
            saved = frozen.geometry(split, case)
            for key, value in (('source_ids', saved['source_ids']), ('target_ids', saved['target_ids']),
                               ('pairs', saved['source_pairs']), ('n_target_pairs', len(saved['target_pairs']))):
                if geo[key] != value:
                    raise ValueError(f'Geometry anchor differs for {key}')
            expected_tau = saved['diagnostics']['tau2']
            tau_error = check_close('tau2', geo['tau2'], expected_tau, tol['s8_anchor']) if expected_tau is not None else 0.
            if expected_tau is None and geo['tau2'] is not None:
                raise ValueError('Geometry degeneracy differs')
            weights = geo['scan']['gamma_1']
            expected_mass = saved['diagnostics']['qbar']
            geom_errors = dict(tau2=tau_error,
                qbar=check_close('qbar', weights['qbar'], expected_mass, tol['s8_anchor']),
                weights=check_close('gamma_1 weights', weights['raw_mass'], saved['weights'], tol['s8_anchor']))
            if expected_mass != geo['s8_mass'] or geom_errors != geo['anchors']:
                raise ValueError('Geometry anchor receipt differs')
    for unit in units_b(plan):
        item = load(blind_path(folder, unit))
        data = get_data(folder, frozen, unit)
        if item['ids'] != data.ids.tolist():
            raise ValueError('Blind evaluation roster differs')
        source = frozen.source_truth(unit.split, data.roles['source'] + data.roles['calibration'])
        errors = verify_anchors(data, source, frozen.plan, tol['s8_anchor'])
        geo = load(geometry_path(folder, unit.split, unit.case))
        if item['anchors'] != {**errors, **geo['anchors']}:
            raise ValueError(f'S8 source optimizer receipt differs for {unit.name}')
        for key in ('score', 'natural', 'equal', 'order'):
            if item['alignment']['gine_raw']['wl_fusion'][key] != data.s8['methods']['fixed_fusion'][key]:
                raise ValueError('S8 raw fixed-fusion anchor changed')


def bundle_outputs(folder, plan, blind_digest, diagnostic_digest):
    from s8b_report import aggregate, render

    rows = []
    for unit in units_b(plan):
        blind = load(blind_path(folder, unit))
        result = load(scored_path(folder, unit))
        rows.append(dict(unit=vars(unit), blind=blind, scored=result['scored'],
                         diagnostic_oracle=result['diagnostic_oracle']))
    headline = dict(schema=1, independent_test=False, diagnostic_only=True, s8_sha256=plan['s8_sha256'],
                    blind_sha256=blind_digest, diagnostic_sha256=diagnostic_digest)
    summary = dict(**headline, units=rows)
    overview = dict(**headline, **aggregate(rows))
    return {
        'results_summary.json': encode_json(summary),
        'results_aggregate.json': encode_json(overview),
        'REPORT.md': render(overview, plan).encode('utf-8'),
    }


def verify(folder, frozen, plan):
    blind_digest = blind_manifest(folder, plan, verify=True)
    diagnostic_digest = final_manifest(folder, plan, blind_digest, verify=True)
    audit_anchors(folder, frozen, plan)
    for name, expected in bundle_outputs(folder, plan, blind_digest, diagnostic_digest).items():
        if (folder / name).read_bytes() != expected:
            raise ValueError(f'Nonreproducible result: {name}')
    return dict(units=len(units_b(plan)), s8=plan['s8_sha256'], blind_sha256=blind_digest,
                diagnostic_sha256=diagnostic_digest)


def prepare(folder, plan, jobs):
    configs = [(split, seed) for split in plan['splits'] for seed in plan['seeds']]
    run_workers([[TORCH_PYTHON, '-B', '-u', str(EXP_B / 'scripts/s8b_features.py'),
                  '--split', split, '--seed', str(seed), '--output', str(folder)]
                 for split, seed in configs], jobs)
    run_workers([[TORCH_PYTHON, '-B', '-u', str(EXP_B / 'scripts/s8b_pairs.py'),
                  '--split', split, '--case', case, '--output', str(folder)]
                 for split in plan['splits'] for case in plan['cases']], jobs)
    run_workers([[sys.executable, '-B', '-u', __file__, 'blind-unit',
                  '--split', u.split, '--case', u.case, '--seed', str(u.seed), '--output', str(folder)]
                 for u in units_b(plan)], jobs)


def run(folder, frozen, plan, jobs):
    register(folder, plan)
    if not (folder / 'unit_tests.log').exists():
        run_tests(folder)
    if not (folder / 'results/blind_manifest.json').exists():
        prepare(folder, plan, jobs)
        digest = blind_manifest(folder, plan)
    else:
        digest = blind_manifest(folder, plan, verify=True)
    print('BLIND FREEZE', digest, flush=True)
    if not (folder / 'results/diagnostic_manifest.json').exists():
        truths = read_h_labels(frozen, digest, folder, plan)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            pending = [pool.submit(score_unit, folder, frozen, unit, truths[unit.split, unit.case], plan)
                       for unit in units_b(plan)]
            for job in pending:
                job.result()
        diagnostic_digest = final_manifest(folder, plan, digest)
    else:
        diagnostic_digest = final_manifest(folder, plan, digest, verify=True)
    for name, value in bundle_outputs(folder, plan, digest, diagnostic_digest).items():
        publish(folder / name, value)
    subprocess.run([sys.executable, '-B', '-u', __file__, 'verify', '--output', str(folder)], check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('all', 'verify', 'blind-unit'))
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--split')
    parser.add_argument('--case')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output', type=Path, default=EXP_B)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    plan = load(EXP_B / 'configs/plan.json')
    frozen = FrozenS8.open(plan)
    folder = args.output.resolve()
    if args.phase == 'verify':
        print('INDEPENDENT VERIFY', verify(folder, frozen, plan), flush=True)
    elif args.phase == 'blind-unit':
        unit = Unit('B', args.split, args.case, args.seed)
        if unit not in units_b(plan):
            parser.error('Unknown blind unit')
        blind_unit(folder, frozen, unit, plan)
    else:
        (folder / 'results').mkdir(parents=True, exist_ok=True)
        with (folder / 'results/run.lock').open('a') as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(folder, frozen, plan, args.jobs)


if __name__ == '__main__':
    main()
