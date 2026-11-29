"""Run the Mutagenicity fixed A/H protocol and release H scoring after the global freeze."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
from itertools import product
from pathlib import Path
import subprocess
import sys
import time

from cela.artifacts import digest
from . import fixed_protocol


def source_unit(run, config, setting, source, seed, workers):
    from . import fixed_run
    plan = fixed_protocol.check(run, config)
    if (run / 'FROZEN.json').exists():
        raise ValueError('Cannot train or redeploy after the prediction freeze')
    if setting not in plan['settings'] or source not in plan['domains'] or seed not in plan['seeds']:
        raise ValueError('Unregistered source unit')
    fixed_run.train_source(run, config, setting, source, seed, workers)
    for target in plan['domains']:
        if target != source:
            print(f'DIRECTION {setting} {source}->{target} seed={seed}', flush=True)
            fixed_run.run_direction(run, config, setting, source, target, seed, workers)


def launch_unit(run, config, setting, source, seed, workers):
    name = f'{setting}-s{source}-seed{seed}'
    log_path = run / 'logs' / f'{name}.log'
    command = [sys.executable, '-u', '-m', __spec__.name, '--phase', 'unit', '--config', str(config),
               '--run', str(run), '--workers', str(workers), '--setting', setting,
               '--source', str(source), '--seed', str(seed)]
    start = time.monotonic()
    with log_path.open('a') as log:
        print(f'BEGIN {time.strftime("%Y-%m-%d %H:%M:%S %z")}', file=log, flush=True)
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        print(f'END exit={result.returncode} elapsed_s={time.monotonic()-start:.1f}', file=log, flush=True)
    if result.returncode:
        raise RuntimeError(f'{name} exited {result.returncode}. See {log_path}')
    return name


def run_units(run, config, plan, jobs, workers):
    units = iter(product(plan['settings'], plan['domains'], plan['seeds']))
    total = len(plan['settings']) * len(plan['domains']) * len(plan['seeds'])
    done = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(launch_unit, run, config, *unit, workers) for _, unit in zip(range(jobs), units)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for task in finished:
                name = task.result()
                done += 1
                print(f'SOURCE {done}/{total} {name}', flush=True)
            pending.update(pool.submit(launch_unit, run, config, *unit, workers) for _, unit in zip(finished, units))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['prepare', 'unit', 'all', 'verify'], default='all')
    parser.add_argument('--config', type=Path, default=fixed_protocol.DEFAULT_CONFIG)
    parser.add_argument('--run', type=Path, default=fixed_protocol.FORMAL_RUN)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--setting')
    parser.add_argument('--source', type=int)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    if min(args.jobs, args.workers) < 1:
        parser.error('jobs and workers must be positive')
    config, run = args.config.resolve(), args.run.resolve()
    if args.phase == 'unit':
        source_unit(run, config, args.setting, args.source, args.seed, args.workers)
        return
    from . import fixed_inputs, fixed_score
    run.mkdir(parents=True, exist_ok=True)
    with (run / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase != 'verify':
            fixed_protocol.register(run, config)
        plan = fixed_protocol.check(run, config)
        (run / 'logs').mkdir(exist_ok=True)
        if args.phase == 'prepare' or (args.phase == 'all' and not (run / 'FROZEN.json').exists()):
            fixed_inputs.prepare(run, config)
        if args.phase == 'prepare':
            return
        if args.phase == 'all':
            if not (run / 'FROZEN.json').exists():
                run_units(run, config, plan, args.jobs, args.workers)
            sha = fixed_score.execute('freeze', run, config)
            print('FREEZE', sha, flush=True)
            subprocess.run([sys.executable, '-u', '-m', fixed_score.__name__, '--phase', 'score',
                            '--run', str(run), '--config', str(config), '--freeze-sha256', sha], check=True)
        sha = digest(run / 'FROZEN.json')
        for phase in ('verify', 'report'):
            print(phase.upper(), fixed_score.execute(phase, run, config, sha), flush=True)


if __name__ == '__main__':
    main()
