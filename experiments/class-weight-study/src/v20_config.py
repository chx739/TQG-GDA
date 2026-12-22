"""Frozen class-weight study configuration and storage helpers."""
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import io
import itertools
import json
import os
import platform
import re
import sys
import tempfile
from importlib.util import find_spec
import importlib.metadata as md

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
sys.path.insert(0, str(SRC))
PLAN = json.loads((ROOT / 'configs/plan.json').read_bytes())
ADAPTERS = {
    ds: json.loads((ROOT / 'datasets' / ds / 'plan.json').read_bytes())
    for ds in PLAN['datasets']
}
PRIMARY = PLAN['primary_key']
SEEDS = tuple(PLAN['seeds'])
FOLDS = int(PLAN['folds'])
EPOCH_SELECTION = PLAN['epoch_selection']
CANDIDATE_EPOCHS = tuple(EPOCH_SELECTION['candidates'])
INNER_FOLDS = int(EPOCH_SELECTION['folds'])
CURVE_EPOCHS = tuple(PLAN['source_curve_epochs'])
BASE_CE_STEPS = int(PLAN['base_ce_steps'])
CLIP = float(PLAN['clip'])
ECE_BINS = int(PLAN['ece_bins'])
V19_PINS = dict(PLAN['v19_pins'])
DIRS = tuple(itertools.permutations(range(4), 2))
CORE_CURVE_TAGS = ('d00',)
ARM = os.environ.get('ARM', 'A')


def need(cond, msg):
    if not cond:
        raise RuntimeError(msg)


need(ARM in ('A', 'B', 'C', 'D', 'E'), f'invalid ARM: {ARM}')
BAL_NEURAL, BAL_HEAD, BAL_CAL = PLAN['arms'][ARM]
need(all(type(x) is bool for x in (BAL_NEURAL, BAL_HEAD, BAL_CAL)), 'invalid arm flags')


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def normalized_digest(path):
    return sha(path.read_bytes().replace(b'\r\n', b'\n').rstrip())


def readj(path):
    return json.loads(path.read_bytes())


def atomic(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    need(not path.is_symlink(), f'symlink {path}')
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, prefix='.partial-') as tmp:
        tmp.write(blob)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def same(path, blob):
    if path.exists():
        need(path.read_bytes() == blob, f'existing file differs: {path}; use a fresh RUN_ID')
    else:
        atomic(path, blob)


def csv20(rows):
    need(len(rows) > 0, 'empty csv rows')
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({
            k: format(float(v), '.10f') if isinstance(v, (float, np.floating)) else v
            for k, v in row.items()
        })
    return buf.getvalue().encode()


def put_np(path, **vals):
    need(all(not np.asarray(x).dtype.hasobject for x in vals.values()), 'object arrays are forbidden')
    buf = io.BytesIO()
    np.savez(buf, **vals)
    raw = buf.getvalue()
    atomic(path, raw)
    atomic(path.with_suffix('.sha256'), (sha(raw) + '\n').encode())


def completed(path):
    h = path.with_suffix('.sha256')
    if not h.is_file():
        return False
    need(path.is_file() and digest(path) == h.read_text().strip(), f'damaged file {path}')
    return True


def get_np(path):
    need(completed(path), f'incomplete {path}')
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def grid20(profile):
    need(profile == 'study', f'invalid PROFILE: {profile}')
    return {'d00': dict(cfg=dict(PLAN['defaults']), modes=['SS', 'M', 'TT'])}


def cuts20(profile):
    need(profile == 'study', f'invalid PROFILE: {profile}')
    return list(PLAN['cuts'])


def methods(grid, cuts):
    keys = ['anchor', 'source_ce'] + [f'ce_plus_{c}' for c in cuts]
    for tag, row in grid.items():
        if row['cfg']['variant'] == 'free_lora':
            keys.extend(f'{tag}_SS_SS_{c}' for c in cuts)
            continue
        for mode in row['modes']:
            deploys = ['TT'] if mode == 'TT' else ['TT', 'SS']
            for d in deploys:
                keys.extend(f'{tag}_{mode}_{d}_{c}' for c in cuts)
    return keys


def ablation_keys_at(step=16):
    return [
        'anchor',
        'source_ce',
        f'ce_plus_{step}',
        f'd00_SS_SS_{step}',
        f'd00_SS_TT_{step}',
        f'd00_M_TT_{step}',
        f'd00_TT_TT_{step}',
        f'd00_M_SS_{step}',
    ]


def resolve_units(scope, shift):
    scope_l = scope.lower().strip()
    shift_l = shift.lower().strip()
    need(shift_l in ('both', 'edge', 'node'), f'invalid SHIFT: {shift}')
    if scope_l == 'all':
        ds_list = list(PLAN['datasets'])
    elif scope_l == 'molecules':
        ds_list = list(PLAN['molecules_datasets'])
    else:
        wanted = {x.strip().lower() for x in scope_l.split(',') if x.strip()}
        ds_list = [d for d in PLAN['datasets'] if d.lower() in wanted]
        need(len(ds_list) == len(wanted) and len(ds_list) > 0, f'invalid SCOPE: {scope}')
    shifts = ('edge', 'node') if shift_l == 'both' else (shift_l,)
    return tuple(f'{d}_{h}' for d in ds_list for h in shifts)


def require_v19_repo(repo):
    v19 = Path(repo).resolve() / 'experiments' / 'GraphCPF-v19'
    for rel, expected in V19_PINS.items():
        p = v19 / rel
        need(p.is_file() and normalized_digest(p) == expected,
             f'V19 read-only pin mismatch: {p}')
    paths = [str(SRC), str(v19 / 'src')]
    sys.path[:] = paths + [p for p in sys.path if p not in paths]
    # Resolve without executing torch before the GPU worker enters Landlock.
    for rel in ['src/models.py', *V19_PINS]:
        if not rel.endswith('.py'):
            continue
        name = Path(rel).stem
        expected = (ROOT if name == 'models' else v19) / rel
        spec = find_spec(name)
        need(spec and spec.origin and Path(spec.origin).resolve() == expected,
             f'unexpected module resolution for {name}, expected {expected}')
        if name in sys.modules:
            need(Path(sys.modules[name].__file__).resolve() == expected, f'wrong loaded {name}')
    return v19


def tracked_code_files():
    files = [
        ROOT / 'run_study.sh',
        ROOT / 'configs/plan.json',
        ROOT / 'docs/DESIGN.md',
    ]
    for ds in PLAN['datasets']:
        files.append(ROOT / 'datasets' / ds / 'plan.json')
    files.extend(sorted((ROOT / 'src').glob('*.py')))
    files.extend(sorted((ROOT / 'tests').glob('*.py')))
    return files


def code_manifest():
    return {str(p.relative_to(ROOT)).replace('\\', '/'): digest(p) for p in tracked_code_files()}


def code_sha256():
    return sha(encode(code_manifest()))


def data_index_manifest(repo, data, units):
    v19 = require_v19_repo(repo)
    import data as vd
    from types import SimpleNamespace as NS
    spec = NS(repo=Path(repo).resolve(), data=Path(data).resolve())
    out = {}
    for u in units:
        files = vd.paths(spec, u)
        for k, p in sorted(files.items(), key=lambda kv: str(kv[0])):
            out[f'{u}/{k}/{p.name}'] = digest(p)
    return out


@dataclass(frozen=True)
class RunConfig:
    repo: Path
    data: Path
    out: Path
    run_id: str
    profile: str
    scope: str
    shift: str
    device: str
    units: tuple[str, ...]

    @classmethod
    def from_env(cls):
        env = os.environ
        repo = Path(env.get('REPO', ROOT.parents[1])).resolve()
        data = Path(env.get('DATA', '/root/autodl-tmp/datasets')).resolve()
        out = Path(env.get('OUT', '/root/autodl-tmp/class-weight-study')).resolve()
        profile = env.get('PROFILE', 'study')
        scope = env.get('SCOPE', PLAN['default_scope']).lower()
        shift = env.get('SHIFT', 'both').lower()
        device = env.get('DEVICE', 'cuda').lower()
        run_id = env.get('RUN_ID', f'study_{ARM}')
        need(profile == 'study', f'invalid PROFILE: {profile}')
        need(device in ('cpu', 'cuda'), f'invalid DEVICE: {device}')
        need(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]*', run_id), 'RUN_ID must be a simple directory name')
        units = resolve_units(scope, shift)
        return cls(repo, data, out, run_id, profile, scope, shift, device, units)

    @property
    def arm(self):
        return ARM

    @property
    def root(self):
        return self.out / self.run_id

    @property
    def grid(self):
        return grid20(self.profile)

    @property
    def cuts(self):
        return cuts20(self.profile)

    @property
    def keys(self):
        return methods(self.grid, self.cuts)

    @property
    def candidates(self):
        return [k for k in self.keys if '_M_TT_' in k or '_TT_TT_' in k]

    def specification(self):
        grid = self.grid
        cuts = self.cuts
        keys = self.keys
        cand = self.candidates
        n = len(self.units) * len(SEEDS)
        base_fits = n * 4 * FOLDS
        inner_fits = base_fits * INNER_FOLDS
        ss_fits = base_fits * len(grid)
        target_fits = n * 12 * FOLDS * sum(
            0 if v['cfg']['variant'] == 'free_lora' else len(v['modes']) - 1
            for v in grid.values()
        )
        return dict(
            status=PLAN['status'],
            profile=self.profile,
            run_id=self.run_id,
            arm=ARM,
            balance=dict(neural=BAL_NEURAL, head=BAL_HEAD, calibration=BAL_CAL),
            primary_arm=PLAN['primary_arm'],
            gpu=PLAN['gpu'],
            primary=PRIMARY,
            units=list(self.units),
            directions=[list(d) for d in DIRS],
            seeds=list(SEEDS),
            folds=FOLDS,
            epoch_selection=EPOCH_SELECTION,
            trajectory_epochs=PLAN['trajectory_epochs'],
            source_curve_epochs=list(CURVE_EPOCHS),
            baseline='source_ce 16 steps',
            grid=grid,
            steps=cuts,
            methods=keys,
            ablations_step16=ablation_keys_at(16),
            device=self.device,
            budget=dict(
                configs=len(grid),
                candidates=len(cand),
                reported_methods=len(keys),
                paired_cells=n * 12,
                source_packs=n * 4,
                calibrations=n * 4,
                outer_lr_fits=base_fits,
                outer_svc_fits=base_fits,
                base_fits=base_fits,
                base_epoch_bounds=[base_fits * e for e in (CANDIDATE_EPOCHS[0], CANDIDATE_EPOCHS[-1])],
                inner_fits=inner_fits,
                inner_epochs=inner_fits * CANDIDATE_EPOCHS[-1],
                inner_lr_fits=inner_fits * len(CANDIDATE_EPOCHS),
                source_gine_fits=base_fits + inner_fits,
                ss_fits=ss_fits,
                target_fits=target_fits,
            ),
        )

    def snapshot(self):
        pkgs = {}
        for name in ('torch', 'numpy', 'scipy', 'scikit-learn'):
            try:
                pkgs[name] = md.version(name)
            except md.PackageNotFoundError:
                pkgs[name] = 'missing'
        return dict(
            code_sha256=code_sha256(),
            code_files=code_manifest(),
            v19_pins=V19_PINS,
            plan=self.specification(),
            python=platform.python_version(),
            executable=sys.executable,
            packages=pkgs,
            repo=str(self.repo),
            data=str(self.data),
            deps=os.environ.get('DEPS', ''),
        )
