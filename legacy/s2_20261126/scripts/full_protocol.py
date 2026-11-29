"""Register the full S2 matrix before preparing inputs or training."""
import fcntl
import platform
from pathlib import Path

import numpy
import scipy
import torch
import torch_geometric

from cela.artifacts import digest, read_json, write_json

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
DEFAULT_CONFIG = EXPERIMENT / 'configs/full.json'
FORMAL_RUN = EXPERIMENT / 'results/full-domain-001'


def validate_plan(plan):
    if plan['protocol'] != 'cela-s2-full-v1' or plan['version'] != 1 or plan['folds'] != 3:
        raise ValueError('Unsupported full S2 protocol')
    if plan['domains'] != [0, 1, 2, 3] or not plan['settings']:
        raise ValueError('Four declared original domains are required')
    seeds = plan['seeds']
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds):
        raise ValueError('Each source seed must occur exactly once')
    if plan['profile'] == 'formal':
        if plan != read_json(DEFAULT_CONFIG):
            raise ValueError('Formal S2 requires the registered full configuration')
    elif plan['profile'] != 'smoke':
        raise ValueError('Unknown run profile')


def protocol_record(config):
    plan = read_json(config)
    validate_plan(plan)
    scripts = EXPERIMENT / 'scripts'
    core = ('__init__', 'adaptation', 'artifacts', 'data', 'metrics', 'model', 'pipeline', 'structure', 'warmup')
    shared = ('source', 'deploy', 'inputs', 'run', 'score', 'native_diagnostics',
              'warm_protocol', 'warm_run', 'warm_score')
    files = sorted([REPO / 'cela' / f'{name}.py' for name in core] +
                   [scripts / f'{name}.py' for name in shared] + list(scripts.glob('full_*.py')) +
                   [scripts / 'run-full.sh'])
    return dict(protocol=plan['protocol'], profile=plan['profile'], config_sha256=digest(config),
                code={str(p.relative_to(REPO)): digest(p) for p in files},
                runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                             pyg=torch_geometric.__version__, numpy=numpy.__version__, scipy=scipy.__version__))


def register(run, config):
    run = Path(run).resolve()
    registration = protocol_record(config)
    if run == FORMAL_RUN and registration['profile'] != 'formal':
        raise ValueError('Smoke must use a separate output directory')
    run.mkdir(parents=True, exist_ok=True)
    with (run / 'protocol.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = run / 'protocol.json'
        if path.exists():
            if read_json(path) != registration:
                raise ValueError('Run configuration, code or runtime changed; choose a new run')
        else:
            if {p.name for p in run.iterdir()} - {'protocol.lock', 'launch.lock', 'logs'}:
                raise ValueError('Unregistered files in output directory')
            write_json(path, registration)
    return registration


def check(run, config):
    registration = read_json(Path(run) / 'protocol.json')
    if registration != protocol_record(config):
        raise ValueError('Input protocol differs from the current environment')
    return read_json(config)
