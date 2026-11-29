"""Run two full-domain protocols with one matched source pair per setting, domain and seed."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
from itertools import product
from pathlib import Path
import subprocess
import sys
from time import monotonic, strftime

from cela.artifacts import digest, read_json
from . import full_protocol


def source_unit(run, config, setting, source, seed, workers):
    from . import full_run
    plan = full_protocol.check(run, config)
    if (run / 'FROZEN.json').exists():
        raise ValueError('Sealed predictions cannot be regenerated in place')
    if setting not in plan['settings'] or source not in plan['domains'] or seed not in plan['seeds']:
        raise ValueError('Source unit outside the registered matrix')
    full_run.train_source(run, config, setting, source, seed, workers)
    for target in plan['domains']:
        if target != source:
            print(f'DIRECTION {setting} {source}->{target} seed={seed}', flush=True)
            full_run.run_direction(run, config, setting, source, target, seed, workers)


def run_units(run, config, plan, jobs, workers):
    # A child owns one source and its three target directions. Each child may fork
    # graph workers. Separate interpreters isolate NumPy/PyTorch and source labels.
    def launch(unit):
        setting, source, seed = unit
        name = f'{setting}-s{source}-seed{seed}'
        log_path = run / 'logs' / f'{name}.log'
        args = [sys.executable, '-u', '-m', __spec__.name, '--phase', 'unit',
                '--config', str(config), '--run', str(run), '--workers', str(workers),
                '--setting', setting, '--source', str(source), '--seed', str(seed)]
        start = monotonic()
        with log_path.open('a') as log:
            print(f'BEGIN {strftime("%Y-%m-%d %H:%M:%S %z")}', file=log, flush=True)
            result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT)
            print(f'END exit={result.returncode} elapsed_s={monotonic()-start:.1f}', file=log, flush=True)
        if result.returncode:
            raise RuntimeError(f'Source unit {name} exited {result.returncode}. See {log_path}')
        return name

    units = iter(product(plan['settings'], plan['domains'], plan['seeds']))
    total = len(plan['settings']) * len(plan['domains']) * len(plan['seeds'])
    done = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(launch, unit) for _, unit in zip(range(jobs), units)}
        while pending:
            completed, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                name = future.result()
                done += 1
                print(f'SOURCE {done}/{total} {name}', flush=True)
            pending.update(pool.submit(launch, unit) for _, unit in zip(completed, units))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['all', 'prepare', 'unit', 'verify'], default='all')
    parser.add_argument('--run', type=Path, default=full_protocol.FORMAL_RUN)
    parser.add_argument('--config', type=Path, default=full_protocol.DEFAULT_CONFIG)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--setting')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--source', type=int)
    args = parser.parse_args()
    if min(args.jobs, args.workers) < 1:
        parser.error('jobs and workers must be positive')
    run, config = args.run.resolve(), args.config.resolve()
    if args.phase == 'unit':
        source_unit(run, config, args.setting, args.source, args.seed, args.workers)
        return
    from . import full_inputs, full_score
    run.mkdir(parents=True, exist_ok=True)
    with (run / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == 'verify':
            full_protocol.check(run, config)
        else:
            full_protocol.register(run, config)
        (run / 'logs').mkdir(exist_ok=True)
        plan = read_json(config)
        if args.phase == 'prepare' or (args.phase == 'all' and not (run / 'FROZEN.json').exists()):
            full_inputs.prepare(run, config)
        if args.phase == 'prepare':
            return
        if args.phase == 'all':
            if not (run / 'FROZEN.json').exists():
                run_units(run, config, plan, args.jobs, args.workers)
            freeze = full_score.execute('freeze', run, config)
            print(f'FREEZE {freeze}', flush=True)
            # Only the scoring interpreter receives the sealed target-label grant.
            subprocess.run([sys.executable, '-u', '-m', full_score.__name__, '--phase', 'score',
                            '--config', str(config), '--run', str(run), '--freeze-sha256', freeze], check=True)
        sealed = digest(run / 'FROZEN.json')
        print('VERIFY', full_score.execute('verify', run, config, sealed), flush=True)
        print('REPORT', full_score.execute('report', run, config, sealed), flush=True)


if __name__ == '__main__':
    main()
