"""Independent CPU-only blind, score, and verify commands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.pycache_prefix = '/dev/null'

from s13b_io import EXP, SHA, canonical_path, code_manifest, install_frozen_imports, load_registered, stage_lock


_registry = None
_folder = None


def initialize_blind(registry, folder):
    global _registry, _folder
    _registry, _folder = registry, folder


def _blind_task(unit):
    from s13b_engine import blind_unit

    blind_unit(_registry, unit, _folder)
    print(f'BLIND UNIT {unit.track} {unit.name}', flush=True)


def blind_stage(folder, registry, jobs):
    from s13b_seal import freeze

    if canonical_path(folder, 'blind_manifest.json').exists():
        raise PermissionError('Blind artifacts are already sealed')
    code = code_manifest(folder)
    registry.open_features()
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs, initializer=initialize_blind, initargs=(registry, folder)) as pool:
            list(pool.map(_blind_task, registry.units))
    else:
        initialize_blind(registry, folder)
        for unit in registry.units:
            _blind_task(unit)
    if code_manifest(folder) != code:
        raise PermissionError('S13b code or config changed during blind execution')
    return freeze(folder, registry, jobs)


def main(argv=None, *, folder=EXP, registry_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    for stage in ('blind', 'score', 'verify'):
        command = sub.add_parser(stage)
        command.add_argument('--jobs', type=int, default=4)
        if stage != 'blind':
            command.add_argument('--blind-sha256', required=True)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('--jobs must be positive')

    plan = load_registered()
    folder = Path(folder).resolve()
    if args.stage != 'blind':
        import json
        from s13b_io import read_bound

        if not SHA.fullmatch(args.blind_sha256):
            raise PermissionError('Supply the original BLIND FREEZE SHA-256')
        path = canonical_path(folder, 'blind_manifest.json')
        frozen = json.loads(read_bound(path, args.blind_sha256))
        if frozen.get('code') != code_manifest(folder):
            raise PermissionError('S13b code or config changed since BLIND FREEZE')
    install_frozen_imports(plan)
    from s13b_registry import Registry

    with stage_lock(folder):
        registry = (registry_factory or Registry)(plan)
        if args.stage == 'blind':
            token = blind_stage(folder, registry, args.jobs)
            print('BLIND FREEZE', token, flush=True)
        else:
            from s13b_score import score_stage

            verify = args.stage == 'verify'
            result = score_stage(folder, registry, args.blind_sha256, args.jobs, verify=verify)
            print('INDEPENDENT VERIFY' if verify else 'SCORE', result, flush=True)


if __name__ == '__main__':
    main()
