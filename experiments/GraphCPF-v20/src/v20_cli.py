"""GraphCPF V20 command-line interface."""
import json
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v20_config import PRIMARY, ROOT, SEEDS, RunConfig, code_sha256, need, require_v19_repo
from v20_pipeline import (
    gpu_cards,
    jobs,
    pred_path,
    preflight_unit_worker,
    preflight_unlabeled,
    prepare_graphs_worker,
    prepare_source_worker,
    probe20_worker,
    run_formal,
    seal_file,
    seal_worker,
    verify_data_worker,
    worker20,
)


def cmd_plan(cfg):
    spec = cfg.specification()
    print(f"GraphCPF V20 | {spec['status'].upper()} | K=0 | ACC | primary={PRIMARY}")
    print(' '.join(cfg.units), '| seeds', list(SEEDS), '| steps', cfg.cuts, '| profile', cfg.profile)
    print(f'code_sha256={code_sha256()}')
    print(json.dumps(spec['budget'], sort_keys=True))
    print('id        variant    paths       rank groups width amp    lr      ridge  cap   keep  layers')
    for k, row in cfg.grid.items():
        c = row['cfg']
        print(
            f"{k:9} {c['variant']:10} {','.join(row['modes']):11} "
            + ' '.join(f'{str(c[x]):6}' for x in ('r', 'groups', 'width', 'amp', 'lr', 'ridge', 'cap', 'keep', 'layers'))
        )
    print('Modes: plan | check | smoke | preflight | run | score | verify | all | status')
    print(f'REPO={cfg.repo} DATA={cfg.data} OUT={cfg.root}')
    print('SCOPE=molecules/all/<dataset>  SHIFT=both/edge/node  PROFILE=quick/main/full  GPU=0,1 WORKERS=1')


def cmd_check(cfg):
    require_v19_repo(cfg.repo)
    import torch
    import models
    import v19
    import sklearn
    snap = cfg.snapshot()
    print('V19 pins 13/13 OK | code_sha256', snap['code_sha256'])
    print('Packages', snap['packages'], 'device', cfg.device)
    if cfg.device == 'cuda':
        cards = gpu_cards(cfg)
        print('GPUs', cards)
        need(torch.cuda.is_available(), 'torch.cuda unavailable')
        import landlock
        print('Linux Landlock ABI', landlock.abi())
    r = subprocess.run(
        [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
         '-k', 'not test_full_synthetic_smoke', str(ROOT / 'tests/test_v20.py')],
        check=False,
    )
    need(r.returncode == 0, f'check unit tests failed (exit={r.returncode})')
    print('CHECK PASS', flush=True)


def cmd_smoke(cfg):
    require_v19_repo(cfg.repo)
    r = subprocess.run(
        [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
         str(ROOT / 'tests/test_v20.py')],
        check=False,
    )
    need(r.returncode == 0, f'smoke tests failed (exit={r.returncode})')
    print('SMOKE PASS', flush=True)


def cmd_status(cfg):
    for u in cfg.units:
        s_done = sum(
            pred_path(cfg, v, s, t, k).with_suffix('.sha256').is_file()
            for v, s, t in jobs(cfg, True) if v == u for k in SEEDS
        )
        b_done = sum(
            pred_path(cfg, v, s, t, k).with_suffix('.sha256').is_file()
            for v, s, t in jobs(cfg, False) if v == u for k in SEEDS
        )
        print(f'{u} source={s_done}/20 blind={b_done}/60')
    print('sealed', seal_file(cfg).is_file(),
          'scored', (cfg.root / 'score_receipt.json').is_file(),
          'verified', (cfg.root / 'verify_receipt.json').is_file())


def main():
    args = sys.argv[1:] or ['plan']
    action = args[0]
    cfg = RunConfig.from_env()

    if action == '__probe':
        probe20_worker(cfg, Path(args[1]), json.loads(args[2]))
        return
    if action == '__preflight_unit':
        preflight_unit_worker(cfg, args[1], args[2])
        return
    if action == '__verify_data':
        verify_data_worker(cfg)
        return
    if action == '__prep_graphs':
        prepare_graphs_worker(cfg, args[1])
        return
    if action == '__prep_source':
        prepare_source_worker(cfg, args[1], int(args[2]))
        return
    if action == '__worker':
        worker20(cfg, args[1], int(args[2]), int(args[3]), json.loads(args[4]))
        return
    if action == '__seal':
        seal_worker(cfg)
        return

    need(len(args) == 1, 'use environment variables for configuration')
    if action in ('plan', 'help', '--help', '-h'):
        cmd_plan(cfg)
    elif action == 'check':
        cmd_check(cfg)
    elif action == 'smoke':
        cmd_smoke(cfg)
    elif action == 'preflight':
        preflight_unlabeled(cfg)
    elif action == 'status':
        cmd_status(cfg)
    elif action in ('run', 'score', 'verify', 'all'):
        run_formal(cfg, action)
    else:
        need(False, f'unknown action: {action}')


if __name__ == '__main__':
    main()
