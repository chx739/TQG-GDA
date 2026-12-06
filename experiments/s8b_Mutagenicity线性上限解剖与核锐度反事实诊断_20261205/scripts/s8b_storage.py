"""Immutable local receipts for the blind stage and diagnostic outputs."""
from s8b_assets import units_b
from s8b_features import feature_paths
from s8b_pairs import geometry_path, sharpness_specs
from common import encode_json, load, save, sha
from seal import code_hashes, member_digest


def blind_path(folder, unit):
    return folder / 'results/blind' / f'{unit.name}.json'


def scored_path(folder, unit):
    return folder / 'results/diagnostic_oracle' / f'{unit.name}.json'


def registration(folder, plan):
    if load(folder / 'configs/plan.json') != plan:
        raise ValueError('The S8b registered plan differs')
    return dict(schema=1, code=code_hashes(folder), s8_sha256=plan['s8_sha256'],
                units=[vars(unit) for unit in units_b(plan)], diagnostic_only=True, independent_test=False)


def register(folder, plan):
    save(folder / 'results/registration.json', registration(folder, plan))


def _bind(path, payload, verify):
    if verify:
        if path.is_symlink() or not path.is_file() or path.read_bytes() != encode_json(payload):
            raise PermissionError(f'Invalid receipt {path.name}')
    else:
        save(path, payload)
    return sha(path)


def _members(folder, expected, directories):
    actual = {p for name in directories for p in (folder / 'results' / name).rglob('*')
              if p.is_file() or p.is_symlink()}
    if actual != expected:
        raise ValueError(f'Incomplete or extraneous outputs for {directories}')
    return {p.relative_to(folder).as_posix(): member_digest(p) for p in sorted(expected)}


def blind_manifest(folder, plan, *, verify=False):
    reg = folder / 'results/registration.json'
    log = folder / 'unit_tests.log'
    path = folder / 'results/blind_manifest.json'
    if verify and not path.is_file():
        raise PermissionError('The complete S8b blind manifest is required')
    if load(reg) != registration(folder, plan) or not log.stat().st_size:
        raise ValueError('Missing or changed S8b registration or test log')
    expected = set()
    for unit in units_b(plan):
        expected.update(feature_paths(folder, unit.split, unit.seed))
        expected.update((blind_path(folder, unit), geometry_path(folder, unit.split, unit.case)))
        item = load(blind_path(folder, unit))
        if item['unit'] != vars(unit) or item['s8_sha256'] != plan['s8_sha256']:
            raise ValueError('Blind unit anchor differs')
        if set(item['pooling']) != set(plan['pooling']) or set(item['sharpness']) != {
                name for name, _, _ in sharpness_specs(plan)}:
            raise ValueError('Incomplete blind prediction grid')
        for kernel in item['sharpness'].values():
            if set(kernel) != set(plan['pair']['mass']) or any(
                    set(row['methods']) != set(plan['pair']['controls']) for row in kernel.values()):
                raise ValueError('Blind sharpness grid differs')
    files = _members(folder, expected, ('features', 'geometry', 'blind'))
    files.update({p.relative_to(folder).as_posix(): member_digest(p) for p in (reg, log)})
    return _bind(path, dict(schema=1, s8_sha256=plan['s8_sha256'], files=files), verify)


def final_manifest(folder, plan, blind_digest, *, verify=False):
    expected = {scored_path(folder, u) for u in units_b(plan)}
    files = _members(folder, expected, ('diagnostic_oracle',))
    for unit in units_b(plan):
        scored = load(scored_path(folder, unit))
        if (scored['unit'] != vars(unit) or scored['blind_sha256'] != sha(blind_path(folder, unit))
                or scored['diagnostic_oracle']['label'] != '[DIAGNOSTIC-ORACLE]'):
            raise ValueError('Diagnostic result is disconnected from its blind input')
    path = folder / 'results/diagnostic_manifest.json'
    return _bind(path, dict(schema=1, blind_sha256=blind_digest, files=files), verify)
