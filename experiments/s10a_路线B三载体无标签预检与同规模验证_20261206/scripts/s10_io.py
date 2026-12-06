"""Registered paths and versioned input bindings."""
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
S9 = EXP.with_name('s9_CELAv4前置生杀门槛检验_20261206')
sys.path.insert(0, str(S9 / 'scripts'))
from s9_io import ROOT, S8, S8B, S8C, TORCH_PYTHON, check, encode, load, model_units, publish, save, save_npz, seed_for, sha, units

PLAN = EXP / 'configs/plan.json'
S8B_MANIFEST = S8B / 'results/blind_manifest.json'
BASELINES = ('gine_raw', 'wl_raw', 'fixed_fusion')


def blind_files(folder, unit):
    return tuple(folder / 'results/blind' / f'{unit.name}.{suffix}' for suffix in ('json', 'npz'))


def node_file(folder, unit):
    return folder / 'results/node' / f'{unit.name}.npz'


def eval_file(folder, unit):
    return folder / 'results/scored' / f'{unit.name}.json'


def rng_for(plan, *keys):
    import numpy as np
    return np.random.default_rng(seed_for(plan['salt'], *keys))


def read_arrays(path, keys=None):
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in (keys if keys is not None else z.files)}
