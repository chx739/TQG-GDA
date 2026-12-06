"""Run audited active queries per source_key group, seal blind predictions, score, and verify."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from io import BytesIO
import fcntl
import json
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from s11b_v2_preflight import PLAN_SHA, check_code, verified_bytes

if __name__ == '__main__':
    check_code()

import numpy as np

from s11b_v2_io import (
    EXP,
    PLAN,
    blind_files,
    encode,
    groups,
    oracle_files,
    publish,
    save,
    save_npz,
    scored_files,
    units,
)
from s11b_v2_assets import Assets
from s11b_v2_blind import blind_unit
from s11b_v2_eval import score
from s11b_v2_hypotheses import prepare_source
from s11b_v2_report import render, summarize
from s11b_v2_seal import blind_seal, diagnostic_seal, safe_path, unit_snapshot
from s10_seal import receipt


def test_receipt(folder):
    with TemporaryDirectory(prefix='s11b-v2-unit-tests-') as scratch:
        result = subprocess.run(
            [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
             '--basetemp', scratch + '/fixtures', str(folder / 'tests')],
            cwd=scratch,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    output = result.stdout.decode()
    print(output, end='', flush=True)
    result.check_returncode()
    found = re.search(r'(?m)^([1-9][0-9]*) passed in \S+s', output)
    if not found:
        raise RuntimeError('Pytest did not report a successful test count')
    stable = re.sub(r'(?m)^(\d+ passed) in \S+s\s*$', r'\1', output).rstrip() + '\n'
    save(folder / 'unit_tests.log', receipt(folder, int(found[1]), stable))


def parallel(fn, rows, jobs):
    if jobs == 1:
        for row in rows:
            yield fn(*row)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            jobs_in_order = [pool.submit(fn, *row) for row in rows]
            for result in jobs_in_order:
                yield result.result()


def blind_group(folder, assets, plan, key, group_units):
    todo = []
    for u in group_units:
        jp, npz = blind_files(folder, u)
        for path in (jp, npz, *oracle_files(folder, u)):
            safe_path(folder, path)
        if jp.is_file() and npz.is_file():
            unit_snapshot(folder, u, assets, plan)
        else:
            todo.append((u, jp, npz))
    if not todo:
        return
    src_cache = prepare_source(assets, todo[0][0], plan)
    for u, jp, npz in todo:
        meta, arrays = blind_unit(assets, u, plan, folder=folder, source_cache=src_cache)
        save(jp, meta)
        save_npz(npz, arrays)
        print('BLIND', u.name, key, meta['eligible'], len(meta['queries']), flush=True)


def score_one(plan, u, labels, payload):
    summary, draws = score(u, labels, *payload, plan)
    return u, summary, draws


def score_tasks(plan, truth, snapshot):
    return [(u, truth[u.dataset, u.backbone, u.case], snapshot[u.name]) for u in units(plan)]


def output_files(plan, snapshot, per_unit, draws, token):
    meta = {name: row[0] for name, row in snapshot.items()}
    summary, aggregate = summarize(plan, meta, per_unit, draws, token)
    return {
        'results_summary.json': encode(summary),
        'results_aggregate.json': encode(aggregate),
        'REPORT.md': render(aggregate).encode('utf-8'),
    }


def score_batch(folder, plan, truth, snapshot, token, jobs, frozen=None):
    per_unit, draws = {}, {}
    for u, summary, paired in parallel(partial(score_one, plan), score_tasks(plan, truth, snapshot), jobs):
        jp, npz = scored_files(folder, u)
        if frozen is None:
            save(jp, summary)
            save_npz(npz, paired)
        else:
            if encode(summary) != frozen[jp.relative_to(folder).as_posix()]:
                raise PermissionError(f'Independent score differs for {u.name}')
            with np.load(BytesIO(frozen[npz.relative_to(folder).as_posix()]), allow_pickle=False) as restored:
                if set(restored.files) != set(paired) or not all(
                        np.array_equal(restored[key], v, equal_nan=True) for key, v in paired.items()):
                    raise PermissionError(f'Independent bootstrap differs for {u.name}')
        per_unit[u.name], draws[u.name] = summary, paired
    for path, body in output_files(plan, snapshot, per_unit, draws, token).items():
        if frozen is None:
            publish(folder / path, body)
        elif frozen[path] != body:
            raise PermissionError(f'Independent rendering differs for {path}')


def verify(folder, assets, plan, jobs, expected=None):
    if expected is None:
        raise PermissionError('Independent rescoring requires the original --blind-sha256')
    token = blind_seal(folder, plan, assets, verify=True)
    if token != expected:
        raise PermissionError('Blind digest differs from the recorded token')
    diagnostic, frozen = diagnostic_seal(folder, plan, token, verify=True, snapshot=True)
    truth, snapshot = assets.evaluation_labels(folder, plan, token)
    score_batch(folder, plan, truth, snapshot, token, jobs, frozen=frozen)
    return dict(blind_sha256=token, diagnostic_sha256=diagnostic, units=len(units(plan)), rescored=True)


def run(folder, assets, plan, jobs, expected=None):
    exists = (folder / 'blind_manifest.json').is_file()
    complete = (folder / 'diagnostic_manifest.json').is_file()
    if (complete or expected is not None) and not exists:
        raise PermissionError('Missing original S11B-v2 blind manifest')
    if exists and expected is None:
        raise PermissionError('Resume requires --blind-sha256 from the original BLIND FREEZE output')
    if not exists:
        test_receipt(folder)
        grouped = sorted(groups(plan).items(), key=lambda kv: (not kv[0].startswith('mol-'), kv[0]))
        for _ in parallel(partial(blind_group, folder, assets, plan), grouped, jobs):
            pass
        token = blind_seal(folder, plan, assets)
    else:
        token = blind_seal(folder, plan, assets, verify=True)
        if expected is not None and token != expected:
            raise PermissionError('Blind digest differs from the recorded token')
    print('BLIND FREEZE', token, flush=True)
    if not complete:
        truth, snapshot = assets.evaluation_labels(folder, plan, token)
        score_batch(folder, plan, truth, snapshot, token, jobs)
        diagnostic_seal(folder, plan, token)
    subprocess.run(['bash', str(folder / 'run.sh'), 'verify', '--jobs', str(jobs), '--blind-sha256', token], check=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('all', 'verify'))
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--blind-sha256')
    a = p.parse_args()
    if a.jobs < 1 or (a.blind_sha256 is not None and not re.fullmatch('[0-9a-f]{64}', a.blind_sha256)):
        p.error('Expected a positive job count and a lowercase SHA-256 token')
    plan = json.loads(verified_bytes(PLAN, PLAN_SHA))
    assets = Assets.open(plan)
    if a.stage == 'verify':
        print('INDEPENDENT VERIFY', verify(EXP, assets, plan, a.jobs, a.blind_sha256), flush=True)
        return
    run_lock = EXP / 'results/run.lock'
    safe_path(EXP, run_lock)
    run_lock.parent.mkdir(exist_ok=True)
    with run_lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(EXP, assets, plan, a.jobs, a.blind_sha256)


if __name__ == '__main__':
    main()
