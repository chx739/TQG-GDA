"""CLI runner for S12 (stage_a, blind, score, verify)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from s12_io import EXP, load_json, units, verify_registered_plan, verify_upstream_pins


def _run_blind_worker(args):
    from s12_engine import run_blind_unit
    u, plan, sa, exp_dir = args
    return run_blind_unit(u, plan, sa, exp_dir)


def run_blind_all(plan: dict, exp_dir: Path = EXP, *, jobs: int = 4, unit_filter: str | None = None):
    from s12_seal import blind_seal
    verify_upstream_pins(plan)
    if Path(exp_dir).resolve() == EXP.resolve():
        verify_registered_plan(exp_dir / 'configs/plan.json')
    if (exp_dir / 'blind_manifest.json').exists():
        raise PermissionError('Blind prediction assets are immutable after BLIND FREEZE')
    sa = load_json(exp_dir / 'results/assets/stage_a_manifest.json')
    target_units = [u for u in units(plan) if unit_filter is None or u.name == unit_filter]
    if unit_filter is not None and not target_units:
        raise ValueError(f'Unknown registered unit: {unit_filter}')
    tasks = [(u, plan, sa, exp_dir) for u in target_units]
    t0 = time.perf_counter()
    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            results = list(ex.map(_run_blind_worker, tasks))
    else:
        results = [_run_blind_worker(t) for t in tasks]
    elapsed = time.perf_counter() - t0
    print(f'[Stage B blind] Finished {len(results)} units in {elapsed:.2f}s', flush=True)
    if unit_filter is None:
        return blind_seal(plan, exp_dir)
    return None, None


def main():
    parser = argparse.ArgumentParser(description='S12 cross-dataset & cross-backbone runner')
    parser.add_argument('command', choices=['stage_a', 'blind', 'score', 'verify'])
    parser.add_argument('--plan', type=Path, default=EXP / 'configs/plan.json')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--gpu', type=str, default=None)
    parser.add_argument('--blind-sha256', type=str, default=None, help='BLIND FREEZE digest required by score and verify')
    parser.add_argument('--unit', type=str, default=None)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if args.command in ('score', 'verify') and not args.blind_sha256:
        parser.error(f'{args.command} requires --blind-sha256 <sha256>')

    plan_path = args.plan.resolve()
    try:
        verify_registered_plan(plan_path)
    except PermissionError as exc:
        parser.error(str(exc))
    plan = load_json(plan_path)
    verify_upstream_pins(plan)
    from s12_seal import blind_seal, score_all, verify_independent
    from s12_stage_a import run_stage_a
    exp_dir = plan_path.parents[1]

    if args.command == 'stage_a':
        if (exp_dir / 'blind_manifest.json').exists():
            parser.error('stage_a cannot run after BLIND FREEZE')
        run_stage_a(plan, exp_dir, gpu=args.gpu, force=args.force)
    elif args.command == 'blind':
        if (exp_dir / 'blind_manifest.json').exists():
            parser.error('blind cannot run after BLIND FREEZE')
        run_blind_all(plan, exp_dir, jobs=args.jobs, unit_filter=args.unit)
    elif args.command == 'score':
        _, blind_sha, diag_sha = score_all(plan, exp_dir, jobs=args.jobs, expected_blind_sha=args.blind_sha256)
        print(f'[Stage B score] blind_sha256={blind_sha} diagnostic_sha256={diag_sha}', flush=True)
    elif args.command == 'verify':
        verify_independent(plan, exp_dir, blind_sha256=args.blind_sha256, jobs=args.jobs)
if __name__ == '__main__':
    main()
