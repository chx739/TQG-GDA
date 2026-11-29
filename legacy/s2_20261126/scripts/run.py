"""Prepare, preflight and train the registered S2 sources."""
import argparse
import fcntl
from pathlib import Path
import subprocess

from . import inputs
from .source import preflight, train
from cela.artifacts import digest, read_json
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase', choices=('prepare','preflight','train'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--setting')
    ap.add_argument('--method', choices=('cela','full_graph'), default='cela')
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()
    if subprocess.check_output(['git','branch','--show-current'],text=True).strip() != 'cela-v3':
        ap.error('S2 runs on the cela-v3 branch')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run, plan = args.output.resolve(),read_json(args.config)
    if args.phase == 'prepare':
        inputs.prepare(run/'inputs',plan)
        return
    receipt = read_json(run/'inputs/inputs.json')
    if args.setting not in plan['datasets'] or args.workers<1:
        ap.error('provide a registered setting and a positive worker count')
    cfg = inputs.task_config(run/'inputs',plan,args.setting,1,receipt)
    home = run/args.setting
    home.mkdir(parents=True,exist_ok=True)
    if args.phase == 'preflight':
        preflight(cfg,home/'preflight.json')
    else:
        parent = home/args.method
        parent.mkdir(parents=True,exist_ok=True)
        with (parent/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (parent/'source.pt').exists():
                raise FileExistsError(parent/'source.pt')
            here = Path(__file__).parent
            code = [here/name for name in ('run.py','inputs.py','source.py')]
            code += sorted(Path('cela').glob('*.py'))
            identity = dict(plan=digest(args.config),input=digest(run/'inputs/inputs.json'),
                            code={str(p.name):digest(p) for p in code},setting=args.setting,method=args.method)
            train(cfg,parent,args.method,plan['baseline'],args.workers,identity)


if __name__ == '__main__':
    main()
