"""Register the Mutagenicity-only S2 fixed A/H experiment."""
import fcntl
from pathlib import Path
import platform
from uuid import UUID, uuid4

import numpy
import scipy
import torch
import torch_geometric

from cela.artifacts import digest, read_json, write_json

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
DEFAULT_CONFIG = EXPERIMENT / 'configs/fixed-ah.json'
FORMAL_RUN = EXPERIMENT / 'results/fixed-ah-001'
PROTOCOL = 'cela-s2-fixed-ah-v1'
SETTINGS = {'mutagenicity_node': 'node', 'mutagenicity_edge': 'idx'}


def validate_plan(plan):
    if (plan['version'] != 1 or plan['protocol'] != PROTOCOL or plan['target_split'] != 'cela-v3-s2-ah-v1'
            or plan['source_split'] != 'cela-v3-s2-source-v1' or set(plan) & {
                'folds', 'fold_salt', 'reuse_source_run', 'reuse_source_sha256'}
            or plan['domains'] != [0, 1, 2, 3]):
        raise ValueError('Expected independently generated CELA source roles and a single fixed A/H split')
    if not all(0 < plan[k] < 1 for k in ('source_train_fraction', 'target_holdout_fraction')):
        raise ValueError('Split fractions must lie strictly between zero and one')
    if set(plan['datasets']) != {'Mutagenicity'} or set(plan['settings']) != set(SETTINGS):
        raise ValueError('Fixed S2 runs only the two Mutagenicity settings')
    for setting, split in SETTINGS.items():
        if plan['settings'][setting] != dict(dataset='Mutagenicity', split=split, typed=True):
            raise ValueError('Invalid dataset or edge schema for fixed S2')
    seeds = plan['seeds']
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds):
        raise ValueError('Expected distinct integer seeds')
    if plan['profile'] == 'formal':
        if plan != read_json(DEFAULT_CONFIG) or seeds != list(range(3405, 3410)):
            raise ValueError('Formal S2 requires the registered five-seed configuration')
        strict = dict(hidden=64, blocks=4, source_orders=1, adapt_orders=4, inference_orders=8,
                      epochs=100, batch_size=16, learning_rate=.001, joint_weight=1, ridge=.01,
                      max_iter=100, tolerance=1e-6, calibrate_prior=True, bootstrap_samples=200,
                      backbone='pyg_gin', warmup_epochs=0)
        if plan['cela'] != strict or plan['gin_ce_epochs'] != 100 or plan['score_bootstrap_samples'] != 2000:
            raise ValueError('Formal S2 requires the strict registered training and evaluation budgets')
    elif plan['profile'] != 'smoke':
        raise ValueError('Unknown fixed S2 profile')


def protocol_record(config):
    plan = read_json(config)
    validate_plan(plan)
    scripts = EXPERIMENT / 'scripts'
    core = ('__init__', 'adaptation', 'artifacts', 'data', 'metrics', 'model', 'pipeline', 'structure', 'warmup')
    helpers = ('source', 'deploy', 'inputs', 'run', 'score', 'native_diagnostics', 'warm_protocol',
               'warm_run', 'warm_score', 'full_inputs', 'full_run', 'full_workers', 'full_score',
               'full_score_tables', 'full_score_verify', 'full_protocol')
    files = [*(REPO / 'cela' / f'{name}.py' for name in core), *(scripts / f'{name}.py' for name in helpers),
             *scripts.glob('fixed_*.py'), scripts / 'run-fixed.sh']
    code = {str(p.relative_to(REPO)): digest(p) for p in files}
    return dict(protocol=PROTOCOL, profile=plan['profile'], config_sha256=digest(config),
                code=code, runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                                        pyg=torch_geometric.__version__, numpy=numpy.__version__, scipy=scipy.__version__))


def _read_registration(path, expected):
    record = read_json(path)
    if not isinstance(record, dict) or not isinstance(record.get('run_id'), str):
        raise ValueError('Missing fixed A/H run ID')
    try:
        run_id = UUID(record['run_id'])
    except ValueError as exc:
        raise ValueError('Invalid fixed A/H run ID') from exc
    if run_id.version != 4 or record != expected | dict(run_id=str(run_id)):
        raise ValueError('Run differs from the registered fixed A/H protocol')
    return record


def register(run, config):
    run = Path(run).resolve()
    registration = protocol_record(config)
    if run == EXPERIMENT / 'results/full-domain-001' or (run == FORMAL_RUN and registration['profile'] != 'formal'):
        raise ValueError('Output directory belongs to a different protocol')
    run.mkdir(parents=True, exist_ok=True)
    with (run / 'protocol.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = run / 'protocol.json'
        if path.exists():
            return _read_registration(path, registration)
        if {p.name for p in run.iterdir()} - {'launch.lock', 'protocol.lock', 'logs'}:
            raise ValueError('Unexpected files in unregistered output directory')
        # Checkpoints bind the protocol file digest. This ID follows the run
        # when it is moved and distinguishes separate runs of the same plan.
        registration['run_id'] = str(uuid4())
        write_json(path, registration)
    return registration


def check(run, config):
    _read_registration(Path(run) / 'protocol.json', protocol_record(config))
    return read_json(config)
