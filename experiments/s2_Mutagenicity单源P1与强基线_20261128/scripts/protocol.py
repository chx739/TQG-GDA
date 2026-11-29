"""Register the approved P1 matrix, its inputs, code, software and checkpoint lineage."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import platform
import re
import subprocess
from uuid import UUID, uuid4

import numpy as np
import torch
import scipy
import torch_geometric
from cela.artifacts import digest, read_json, write_json
from legacy.s2_20261126.scripts.warm_run import publish

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
PLAN = EXPERIMENT / 'configs/plan.json'
DATA = EXPERIMENT / 'configs/data.json'
FORMAL = EXPERIMENT / 'results/p1-001'
APPROVED_SHA = 'f0e07b9868a0f5120c5214b00a1f1758a9d193ec1932f316ebb7bcf638512ddd'
BASELINES = ('gine_sum', 'gine_meanmax', 'wl_svm')
WL_PYTHON = '/home/hxchen/anaconda3/bin/python'
CORE = ('__init__', 'adaptation', 'artifacts', 'data', 'metrics', 'model', 'pipeline', 'structure', 'warmup')
HELPERS = ('full_inputs', 'fixed_inputs', 'full_run', 'full_workers', 'fixed_run', 'full_protocol',
           'fixed_protocol', 'warm_protocol', 'warm_run', 'warm_score', 'source', 'run', 'inputs', 'deploy',
           'score', 'native_diagnostics', 'full_score_tables', 'fixed_score_tables', 'full_score_verify',
           'full_score')

@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield stream

def runtime_config(data_file=DATA, smoke=False):
    if digest(DATA) != 'ae4dd420bdb163a0a97b29ca16c3040e860a39399985674e44d7f9d472f1dcfd':
        raise ValueError('Official data registry differs from the verified TU inputs')
    if digest(PLAN) != APPROVED_SHA:
        raise ValueError('Scientific plan differs from approved S2')
    plan = read_json(PLAN)
    spec = read_json(data_file)
    if smoke:
        # A generated toy fixture must never point to the real TU archive.
        directory = Path(data_file).resolve().parent
        if (Path(spec['datasets']['Mutagenicity']['raw_dir']).resolve() != directory/'Mutagenicity/raw'
                or spec['datasets']['Mutagenicity']['raw_sha256'] == read_json(DATA)['datasets']['Mutagenicity']['raw_sha256']):
            raise ValueError('Smoke requires a distinct synthetic TU dataset')
    elif Path(data_file).resolve() != DATA.resolve():
        raise ValueError('Formal run requires the registered data configuration')
    settings = {k: dict(dataset=plan['dataset'], split=Path(v).name.split('_')[0], typed=True)
                for k,v in plan['domain_files'].items()}
    source, target, c = plan['source_split'], plan['target_split'], plan['cela']
    opts = {k:c[k] for k in ('hidden','blocks','source_orders','adapt_orders','inference_orders',
                             'epochs','batch_size','learning_rate','joint_weight','ridge','max_iter',
                             'tolerance','warmup_epochs','calibrate_prior')}
    opts.update(backbone='pyg_gin_layernorm', bootstrap_samples=plan['evaluation']['a_graph_bootstrap'])
    probe = plan['probe']
    if smoke:
        opts.update(epochs=2, batch_size=8, bootstrap_samples=3)
        probe = probe | dict(bootstrap=probe['bootstrap'] | dict(samples=24))
    return dict(protocol=plan['protocol'], profile='smoke' if smoke else 'formal',
                plan_sha256=digest(PLAN), data_sha256=digest(data_file), settings=settings,
                domains=[0,1,2,3], source=plan['source_domain'], targets=plan['target_domains'],
                seeds=plan['seeds'][:1] if smoke else plan['seeds'], methods=plan['methods'],
                primary_contrasts=plan['primary_contrasts'], datasets=spec['datasets'],
                index_dir=str((Path(data_file).parent/spec['index_dir']).resolve()),
                index_sha256=spec['index_sha256'], source_split=source['salt'], target_split=target['salt'],
                source_train_fraction=source['train_fraction'], target_holdout_fraction=target['holdout_fraction'],
                gin_ce_epochs=opts['epochs'], cela=opts, probe=probe, wl_svm=plan['wl_svm'],
                score_bootstrap_samples=24 if smoke else plan['evaluation']['h_paired_bootstrap'])

def software():
    sklearn = subprocess.check_output([WL_PYTHON, '-I', '-c',
        "import sklearn,numpy,scipy;from sklearn.svm import SVC;print(sklearn.__version__,numpy.__version__,scipy.__version__)"],
        text=True).strip()
    return dict(python=platform.python_version(), torch=str(torch.__version__), pyg=torch_geometric.__version__,
                scipy=scipy.__version__, numpy=np.__version__, wl_python=WL_PYTHON, wl_versions=sklearn)

def code_hashes():
    files = [*(REPO/'cela'/f'{name}.py' for name in CORE),
             *(REPO/'legacy/s2_20261126/scripts'/f'{name}.py' for name in HELPERS),
             *(EXPERIMENT/'scripts').glob('*.py'), EXPERIMENT/'run.sh']
    return {str(p.relative_to(REPO)):digest(p) for p in files}

def registration(run, data_file=DATA, smoke=False, *, create=False):
    run = Path(run).resolve()
    config = run/'config.json'
    p = runtime_config(data_file, smoke)
    if smoke and run.is_relative_to(EXPERIMENT/'results'):
        raise ValueError('Synthetic artifacts belong outside formal results')
    if not smoke and run != FORMAL.resolve() and run.is_relative_to(EXPERIMENT/'results'):
        raise ValueError('Unknown formal results path')
    path = run/'protocol.json'
    if create:
        if not path.exists():
            # A killed atomic writer can leave a NamedTemporaryFile before its hard link.
            for entry in run.iterdir():
                if entry.name in {'launch.lock', 'config.json', 'logs'}:
                    continue
                if re.fullmatch(r'\.cela-[a-z0-9_]{8}', entry.name) and entry.is_file() and not entry.is_symlink():
                    continue
                raise ValueError('Nonempty unregistered run')
        publish(config, p)
    if read_json(config) != p:
        raise ValueError('Frozen runtime configuration differs')
    expected = dict(config_sha256=digest(config), code=code_hashes(), runtime=software())
    if create and not path.exists():
        write_json(path, dict(expected, run_id=str(uuid4())))
    record = read_json(path)
    if UUID(record['run_id']).version != 4 or record != expected | dict(run_id=record['run_id']):
        raise ValueError('Run registration or code changed')
    return p
