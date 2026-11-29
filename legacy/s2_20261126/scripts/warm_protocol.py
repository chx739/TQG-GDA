"""Register a native S2 run, rebuild the approved roles and authenticate stage inputs."""
import argparse
import fcntl
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy
import scipy
import torch
import torch_geometric

from cela.artifacts import digest, read_json, write_json
from . import inputs


PROTOCOL = 'cela-native-gin-warmup-v1'
STRICT = 'cela-native-gin-strict-v2'
INPUTS_SHA256 = '1bbac54bc5bc7f0315c233fd1951000e95e19e3be9e11e928c6d2f16e5a100cc'
EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]


def protocol_record(config, plan):
    strict = plan['protocol'] == STRICT
    if (plan['protocol'] not in (PROTOCOL, STRICT) or plan['executor'] != 'TSBA-experiment'
            or plan['inputs_sha256'] != INPUTS_SHA256
            or plan['seed'] != plan['cela']['seed']):
        raise ValueError('Invalid native CELA experiment registration')
    cfg = plan['cela']
    if strict:
        counts = (plan.get('gin_ce_epochs'), cfg.get('epochs'), cfg.get('bootstrap_samples'),
                  plan.get('bootstrap_samples'))
        if (cfg.get('backbone') != 'pyg_gin' or cfg.get('warmup_epochs') != 0
                or not cfg.get('calibrate_prior', True)
                or any(type(n) is not int or n < 1 for n in counts)
                or plan['gin_ce_epochs'] != cfg['epochs']):
            raise ValueError('Strict S2 requires independent budget-matched source fits and A/H bootstraps')
    elif cfg['warmup_epochs'] < 1:
        raise ValueError('Warm-start registration requires positive warmup_epochs')
    core = ('__init__.py', 'model.py', 'warmup.py', 'pipeline.py', 'structure.py', 'adaptation.py',
            'data.py', 'metrics.py', 'artifacts.py')
    stages = ('warm_protocol.py','warm_run.py','warm_score.py','run-warmup.sh','native_diagnostics.py',
              'inputs.py','source.py','deploy.py','score.py')
    if strict:
        stages += ('run-strict.sh',)
    files = [REPO/'cela'/f for f in core] + [EXPERIMENT/'scripts'/f for f in stages]
    return dict(protocol=plan['protocol'], executor=plan['executor'], config_sha256=digest(config),
                code={str(p.relative_to(REPO)): digest(p) for p in files},
                runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                             pyg=torch_geometric.__version__, numpy=numpy.__version__, scipy=scipy.__version__))


def current(run, config):
    plan = read_json(config)
    if read_json(run/'protocol.json') != protocol_record(config, plan):
        raise ValueError('Native run code, configuration or runtime changed')
    if digest(run/'inputs/inputs.json') != INPUTS_SHA256:
        raise ValueError('Input receipt differs from S2 registration')
    return plan


def prepare(run, config):
    plan = read_json(config)
    registration = protocol_record(config, plan)
    run.mkdir(parents=True, exist_ok=True)
    with (run/'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = run/'protocol.json'
        if record.exists():
            if read_json(record) != registration:
                raise ValueError('A different protocol already occupies this run')
        else:
            if any(p.name not in {'logs', 'launch.lock', 'prepare.lock'} for p in run.iterdir()):
                raise ValueError('Existing run artifacts have no registration')
            write_json(record, registration)
        if not (run/'inputs').exists():
            if (run/'FROZEN.json').exists():
                raise ValueError('A frozen run lost its input files')
            with TemporaryDirectory(dir=run) as tmp:
                staged = Path(tmp)/'inputs'
                inputs.prepare(staged, plan)
                if digest(staged/'inputs.json') != INPUTS_SHA256:
                    raise ValueError('The recreated cohort differs from the registered cohort')
                staged.rename(run/'inputs')
        current(run, config)


def task_config(run, plan, setting, target, *, source_labels=False):
    receipt = run/'inputs/inputs.json'
    if digest(receipt) != plan['inputs_sha256']:
        raise ValueError('Prepared task inputs changed')
    prepared = read_json(receipt)
    extra = {'gin_ce_epochs': plan['gin_ce_epochs']} if plan['protocol'] == STRICT else {}
    if source_labels:
        return inputs.task_config(run/'inputs', plan, setting, target, prepared) | extra
    info = prepared[setting]
    direction = info['directions'][str(target)]
    root = run/'inputs'/setting
    manifest = root/f'M{target}.json'
    if (digest(manifest) != direction['manifest_sha256']
            or digest(root/f'M{target}-index.json') != direction['index_sha256']):
        raise ValueError('Target graph manifest or input index changed')
    return dict(settings=plan['cela'], data=dict(dataset=plan['datasets'][setting]['dataset'],
                                                 raw_dir=info['raw_dir'], manifest=str(manifest))) | extra


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    prepare(args.run.resolve(), args.config.resolve())
