"""GraphCPF V20 frozen configuration, grid, ablations, V19 pins, and storage helpers."""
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
import importlib.metadata as md

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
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
CORE_CURVE_TAGS = ('d00', 'a_lora', 'a_nogrp', 'a_static', 'a_ind', 'a_sign')


def need(cond, msg):
    if not cond:
        raise RuntimeError(msg)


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
    """Build V20 config grid: primary d00 + all 5 design §3.8 falsification ablations + hyperparam sweep."""
    need(profile in ('quick', 'main', 'full'), f'invalid PROFILE: {profile}')
    base = dict(PLAN['defaults'])
    lora_w = int(base.pop('lora_width'))
    g = {}

    def add(key, routes='M', **kwargs):
        cfg = dict(base, **kwargs)
        modes = ['SS'] if routes == 'SS' else ['SS'] + [m for m in routes.split(',') if m]
        g[key] = dict(cfg=cfg, modes=modes)

    # Primary method (design §3.1-3.7): d00_M_TT_16
    add('d00', 'M,TT')

    # Five mandatory falsification ablations from design §3.8 (always run in quick/main/full)
    add('a_lora', 'SS', variant='free_lora', width=lora_w)       # pure-source free LoRA (4,224 params/layer)
    add('a_nogrp', 'M,TT', groups=1)                             # no receiver-state grouping (K=1)
    add('a_static', 'M', variant='static')                       # static final message M^B instead of trajectory
    add('a_ind', 'M', variant='ind')                             # phase-mean J_ind eliminating within-phase covariance
    add('a_sign', 'M', variant='sign')                           # random sign flip R_l C_T on non-P channels

    # Quick hyperparameter perturbations
    add('d01', 'M', amp=0.05, lr=0.0015)                         # conservative response
    add('d02', 'M,TT', amp=0.20, lr=0.003)                       # larger feature movement

    if profile != 'quick':
        add('d03', 'M', lr=0.001)                                # slower optimizer
        add('d04', 'M', lr=0.006)                                # faster optimizer
        add('d05', 'M', ridge=0.03, cap=3.0)                     # allow stronger completion
        add('d06', 'M', ridge=0.4, cap=1.0)                      # limit noisy directions
        add('d07', 'M,TT', r=16, amp=0.15, lr=0.002)             # more task channels
        add('d08', 'M', r=4, groups=1)                           # compact low-data setting
        add('d09', 'M,TT', amp=0.20, keep=0.25)                  # source logit preservation
        add('d10', 'M', layers='2', amp=0.15)                    # layer 2 only (propagated)
        add('d11', 'M', layers='3', amp=0.15)                    # layer 3 only (no downstream layer)

    if profile == 'full':
        # Note: groups=1 with M,TT is already covered by a_nogrp (avoids duplicate compute)
        add('d13', 'M,TT', groups=8, ridge=0.3)
        add('d14', 'M,TT', r=4)
        add('d15', 'M,TT', r=16)
        add('d16', 'M,TT', width=32, r=16, lr=0.0015, amp=0.20, keep=0.1)
        add('d17', 'M,TT', amp=0.30, lr=0.0015, keep=0.5)
        add('d18', 'M,TT', amp=0.25, lr=0.005, cap=1.0, ridge=0.3, keep=0.25)
        add('d19', 'M,TT', amp=0.10, lr=0.003, keep=0.25)
        add('d20', 'M,TT', amp=0.05)
        add('d21', 'M,TT', amp=0.20, lr=0.001, groups=1, cap=2.0)
        add('d22', 'M,TT', amp=0.15, lr=0.003, r=12, ridge=0.03, cap=3.0, keep=0.1)
        add('d23', 'M,TT', amp=0.25, lr=0.0015, r=12, groups=8, ridge=0.3, keep=0.25)

    return g


def cuts20(profile):
    need(profile in PLAN['cuts'], f'invalid PROFILE: {profile}')
    return list(PLAN['cuts'][profile])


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
        f'a_lora_SS_SS_{step}',
        f'a_nogrp_M_TT_{step}',
        f'a_static_M_TT_{step}',
        f'a_ind_M_TT_{step}',
        f'a_sign_M_TT_{step}',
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
    src_str = str(v19 / 'src')
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    return v19


def tracked_code_files():
    files = [
        ROOT / 'run_graphcpf_v20.sh',
        ROOT / 'configs/plan.json',
        ROOT / 'docs/GraphCPF_V20_Portable_Task_Operators_CN.md',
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
        out = Path(env.get('OUT', '/root/autodl-tmp/graphcpf-v20')).resolve()
        profile = env.get('PROFILE', 'main').lower()
        scope = env.get('SCOPE', PLAN['default_scope']).lower()
        shift = env.get('SHIFT', 'both').lower()
        device = env.get('DEVICE', 'cuda').lower()
        run_id = env.get('RUN_ID', f'v20_{profile}')
        need(profile in ('quick', 'main', 'full'), f'invalid PROFILE: {profile}')
        need(device in ('cpu', 'cuda'), f'invalid DEVICE: {device}')
        need(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]*', run_id), 'RUN_ID must be a simple directory name')
        units = resolve_units(scope, shift)
        return cls(repo, data, out, run_id, profile, scope, shift, device, units)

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
            primary=PRIMARY,
            units=list(self.units),
            directions=[list(d) for d in DIRS],
            seeds=list(SEEDS),
            folds=FOLDS,
            epoch_selection=EPOCH_SELECTION,
            trajectory_epochs=PLAN['trajectory_epochs'],
            source_curve_epochs=list(CURVE_EPOCHS),
            B='V19/source_ce 16 steps',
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
