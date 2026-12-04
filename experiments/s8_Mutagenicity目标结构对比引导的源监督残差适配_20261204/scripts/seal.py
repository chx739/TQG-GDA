"""Register the blind workflow and require complete immutable outputs before label access."""
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path

import numpy as np

from access import check_asset_receipt
from adapt import geometry_key, group_path, roles_for, unit_path
from common import ROOT, S7, encode_json, load, save, sha, suite_methods, units
from features import model_paths


@dataclass(frozen=True)
class Seal:
    folder: Path
    archive: object
    plan: dict

    @property
    def run(self):
        return self.folder / 'results/run-001'

    @property
    def manifest(self):
        return self.folder / 'manifest_frozen.json'

    @property
    def registration(self):
        return self.run / 'registration.json'


def code_hashes(folder):
    paths = [folder / name for name in ('run.sh', 'README.md', 'EXPERIMENT_DESIGN.md', '.gitignore')]
    for directory, pattern in (('configs', '*.json'), ('scripts', '*.py'), ('tests', '*.py')):
        paths.extend((folder / directory).rglob(pattern))
    return {p.relative_to(folder).as_posix(): member_digest(p) for p in sorted(paths)}


def member_digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Missing regular seal member {path}')
    return sha(path)


def registration_payload(seal):
    if seal.plan != load(seal.folder / 'configs/plan.json') or seal.plan['independent_test'] is not False:
        raise ValueError('Wrong registered experiment plan')
    seal.archive.verify_matrix(seal.plan)
    external = seal.archive.pins().copy()
    ranking = S7 / 'scripts/ranking.py'
    external[ranking.relative_to(ROOT).as_posix()] = seal.archive.s7_member(ranking)
    check_asset_receipt(external)
    matrix = [dict(unit=asdict(unit), suites=suite_methods(seal.plan, unit)) for unit in units(seal.plan)]
    return dict(schema=1, independent_test=False, code=code_hashes(seal.folder),
                inputs=external, matrix=matrix)


def register(seal):
    save(seal.registration, registration_payload(seal))


def merge_receipt(merged, receipt):
    for name, value in receipt.items():
        if merged.setdefault(name, value) != value:
            raise ValueError(f'Inconsistent authenticated input at {name}')


def _validate_geometry(item, unit, key, variant, plan, roles):
    seeds = plan['seeds'] if key == unit.group else [unit.seed]
    if (item['key'], item['variant'], item['seeds']) != (list(key), variant, seeds):
        raise ValueError('Geometry registration differs')
    data = item['geometry']
    if (data['source_ids'], data['target_ids']) != (roles['source'], roles['target']):
        raise ValueError('Geometry roster differs')
    diag = data['diagnostics']
    for role in ('source', 'target'):
        pairs = data[f'{role}_pairs']
        if (len(pairs) != diag[f'n_{role}_pairs'] or len(pairs) > plan['geometry']['max_pairs']
                or len({tuple(pair) for pair in pairs}) != len(pairs)
                or any(not 0 <= i < j < len(roles[role]) for i, j in pairs)):
            raise ValueError('Invalid geometry pair set')
    for key, n, mass in (('weights', len(data['source_pairs']), diag['qbar']),
                         ('graph_weights', len(data['source_ids']), 2 * diag['qbar'])):
        weight = np.asarray(data[key], dtype=np.float64)
        if (weight.shape != (n,) or not np.isfinite(weight).all() or np.any(weight < 0)
                or abs(weight.sum() - mass) >= 1e-12):
            raise ValueError('Invalid blinded geometry weight')
    q = np.asarray(data['q'], dtype=np.float64)
    if (q.shape != (len(data['target_pairs']),) or not np.isfinite(q).all()
            or np.any((q < 0) | (q > 1)) or not 0 <= diag['qbar'] <= 1
            or abs((q.mean() if len(q) else 0.) - diag['qbar']) >= 1e-12):
        raise ValueError('Invalid blinded support attenuation')


def _validate_predictions(suite, methods, budget, n):
    if set(suite['methods']) != set(methods):
        raise ValueError('Missing or extraneous registered method')
    fit_methods = set(methods) - {'gine', 'wl', 'fixed_fusion'}
    if set(suite['fits']) != fit_methods:
        raise ValueError('Residual optimizer state is missing')
    for pred in suite['methods'].values():
        if set(pred) != {'score', 'logit', 'natural', 'order', 'equal'}:
            raise ValueError('Unexpected blind prediction schema')
        if any(np.asarray(values).shape != (n,) or not np.isfinite(values).all()
               for values in pred.values()):
            raise ValueError('Malformed blind prediction vector')
        order = pred['order']
        if (any(type(i) is not int for i in order) or sorted(order) != list(range(n))
                or any(value not in (0, 1) for value in pred['natural'])
                or set(np.flatnonzero(pred['equal'])) != set(order[:budget])
                or any(value not in (0, 1) for value in pred['equal'])):
            raise ValueError('Malformed blind prediction actions')


def build(seal):
    """Reconstruct all manifest members from the registered final matrix."""
    registration = registration_payload(seal)
    if not seal.registration.is_file() or load(seal.registration) != registration:
        raise PermissionError('An unchanged preregistration is required')
    inputs = registration['inputs'].copy()
    members = {seal.folder / name: digest for name, digest in registration['code'].items()}
    for path in (seal.registration, seal.folder / 'unit_tests.log'):
        members[path] = member_digest(path)
    if not (seal.folder / 'unit_tests.log').stat().st_size:
        raise ValueError('The preregistered test log is empty')
    geometries = {}
    features = {}
    for unit in units(seal.plan):
        path = unit_path(seal.folder, unit)
        members[path] = member_digest(path)
        item = load(path)
        expected = seal.archive.expected(unit.split, unit.case, 'H')
        if item['unit'] != asdict(unit) or item['ids'] != expected:
            raise ValueError('Blind unit identity or H roster differs')
        model_key = unit.track, unit.split, unit.seed
        if model_key not in features:
            _, model = seal.archive.s7_model(*model_key)
            files = model_paths(seal.folder, unit.split, unit.seed, unit.track)
            for file in files:
                members[file] = member_digest(file)
            receipt = load(files[1])
            if ((receipt['track'], receipt['split'], receipt['seed']) != model_key
                    or receipt['cases'] != seal.plan['splits'][unit.split]
                    or not receipt['natural_actions_equal'] or not receipt['head_forward_equal']
                    or any(not 0 <= e < 5e-5 for e in receipt['max_abs_error'].values())):
                raise ValueError('Unverified frozen feature replay')
            merge_receipt(inputs, receipt['assets'])
            features[model_key] = model['roles'], tuple(members[file] for file in files)

        model_roles, feature_hashes = features[model_key]
        roles = asdict(roles_for(seal.archive, unit, model_roles))
        if item['roles'] != roles or (item['feature_sha256'], item['feature_receipt_sha256']) != feature_hashes:
            raise ValueError('Blind unit input roster or digest differs')
        merge_receipt(inputs, item['assets'])
        suite_plan = suite_methods(seal.plan, unit)
        if set(item['suites']) != set(suite_plan):
            raise ValueError('Missing or extraneous registered sensitivity suite')
        budget = sum(item['suites']['main']['methods']['gine']['natural'])
        for variant, methods in suite_plan.items():
            suite = item['suites'][variant]
            _validate_predictions(suite, methods, budget, len(expected))
            if variant.startswith('lambda_sweep/'):
                if float(variant.split('/')[1]) == seal.plan['lambda_default'] and any(
                        suite[key][m] != item['suites']['main'][key][m]
                        for key in ('methods', 'fits') for m in methods):
                    raise ValueError('Reference lambda must reproduce the main run')
                continue
            geometry_variant = 'B_unseen_source' if variant == 'B_unseen_source' else 'main'
            selected = suite.get('roles', roles)
            if (selected['evaluation'] != roles['evaluation'] or selected['target'] != roles['target']
                    or (set(selected['source']) | set(selected['calibration'])) -
                    seal.archive.allowed_source(unit.split)
                    or set(selected['source']).intersection(selected['calibration'])):
                raise ValueError('Sensitivity contains a prohibited role')
            key = geometry_key(unit, seal.plan)
            geo_path = group_path(seal.folder, key, geometry_variant)
            if geo_path not in geometries:
                members[geo_path] = member_digest(geo_path)
                geo = load(geo_path)
                _validate_geometry(geo, unit, key, geometry_variant, seal.plan, selected)
                merge_receipt(inputs, geo['assets'])
                geometries[geo_path] = selected['source'], selected['target']
            if geometries[geo_path] != (selected['source'], selected['target']):
                raise ValueError('Seed-specific structure roster differs')
            if 'source' not in suite:
                raise ValueError('Missing source fitting diagnostics')
            for role in ('source', 'calibration'):
                if suite['source'][f'n_{role}'] != len(selected[role]):
                    raise ValueError('Source fitting count differs from the registered roster')

    actual = {p for sub in ('features', 'geometry', 'units')
              for p in (seal.run / sub).rglob('*') if p.is_file() or p.is_symlink()}
    expected = {p for p in members if p.is_relative_to(seal.run)} - {seal.registration}
    if actual != expected:
        raise ValueError('Unexpected or incomplete blind artifacts')
    check_asset_receipt(inputs)
    return dict(schema=1, independent_test=False, units=len(units(seal.plan)), inputs=inputs,
                files={p.relative_to(seal.folder).as_posix(): value for p, value in sorted(members.items())})


def freeze(seal):
    save(seal.manifest, build(seal))
    return sha(seal.manifest)


def verify_seal(seal, expected=None):
    if seal.manifest.is_symlink() or not seal.manifest.is_file():
        raise PermissionError('No global S8 freeze')
    data = seal.manifest.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise PermissionError('S8 global freeze digest differs')
    try:
        if data != encode_json(build(seal)) or seal.manifest.read_bytes() != data:
            raise PermissionError('S8 global freeze differs from its registered members')
    except (KeyError, ValueError, OSError, TypeError) as exc:
        raise PermissionError(f'S8 freeze member verification failed: {exc}') from exc
    return digest
