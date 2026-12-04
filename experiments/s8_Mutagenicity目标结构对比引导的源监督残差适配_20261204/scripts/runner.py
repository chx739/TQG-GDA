"""Run the full preregistered experiment or independently verify a sealed run."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

from access import Archive
from analysis import save_scores, score
from common import EXP, TORCH_PYTHON, load, publish, units
from report import save_report
from seal import Seal, freeze, register, verify_seal
from verify import verify_s7_blind


def run_tests(path):
    with TemporaryDirectory(prefix='s8-pytest-') as temp:
        result = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                                 '--basetemp', temp + '/fixtures', str(EXP / 'tests')],
                                cwd=temp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout.decode(errors='replace'), end='', flush=True)
    result.check_returncode()
    publish(path, result.stdout)


def run_workers(commands, jobs):
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = [pool.submit(subprocess.run, cmd, check=True) for cmd in commands]
        try:
            for future in as_completed(pending):
                future.result()
        except BaseException:
            for future in pending:
                future.cancel()
            raise


def prepare(seal, jobs):
    plan, folder = seal.plan, str(seal.folder)
    requested = units(plan)
    models = sorted({(u.track, u.split, u.seed) for u in requested})
    groups = sorted({u.group for u in requested})
    scripts = EXP / 'scripts'
    run_workers([[TORCH_PYTHON, '-B', '-u', str(scripts / 'features.py'), '--output', folder,
                  '--track', track, '--split', split, '--seed', str(seed)]
                 for track, split, seed in models], jobs)
    for stage, python in (('geometry', TORCH_PYTHON), ('adapt', sys.executable)):
        run_workers([[python, '-B', '-u', str(scripts / 'adapt.py'), stage, '--output', folder,
                      '--track', track, '--split', split, '--case', case]
                     for track, split, case in groups], jobs)


def all_phases(seal, jobs):
    register(seal)
    if seal.manifest.exists():
        digest = verify_seal(seal)
    else:
        if not (seal.folder / 'unit_tests.log').exists():
            run_tests(seal.folder / 'unit_tests.log')
        prepare(seal, jobs)
        verify_s7_blind(seal)
        digest = freeze(seal)
    print('GLOBAL FREEZE', digest, flush=True)
    summary, aggregate = score(seal)
    save_scores(seal.folder, summary, aggregate)
    save_report(seal.folder, summary, aggregate)
    subprocess.run([sys.executable, '-B', '-u', str(EXP / 'scripts/verify.py')], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('all', 'verify'))
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.phase == 'verify':
        os.execv(sys.executable, [sys.executable, '-B', '-u', str(EXP / 'scripts/verify.py')])
    plan = load(EXP / 'configs/plan.json')
    seal = Seal(EXP, Archive.open(), plan)
    seal.run.mkdir(parents=True, exist_ok=True)
    with (seal.run / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        all_phases(seal, args.jobs)


if __name__ == '__main__':
    main()
