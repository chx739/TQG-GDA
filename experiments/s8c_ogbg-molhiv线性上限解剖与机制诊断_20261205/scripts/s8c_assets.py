"""Authenticated S6 input inventory, with an explicit post-freeze label gate."""
from dataclasses import dataclass
import gzip
import hashlib
import os
from pathlib import Path

import numpy as np

from s8c_io import BACKBONES, ROOT, ROLES, S6, SCORED, check, load, sha

A = S6 / 'results/a-3405-native'
B = S6 / 'results/b-3405-native'
A_SHA = '835231362fa926ba5b63fbee3d56d00eded8196863e42f2c1590ce804700f873'
B_SHA = 'cfc2c3e024ab202d8ba030ea7845a844332986919a40263f50cfc58ceec29bf5'
SCRIPT_PINS = {
    'b_gine.py': '824a65877fe6e926fe540669773591b0ad9e7c01792cf471eba01b1d8bbbf2a6',
    'b_score.py': '00bb1d81a374b368c21c394ba550a9dca53a0e282a670a576b0514a5b85db45b',
}
INPUT_NAMES = ('audit.json', 'data/graphs.npz', 'data/roles.json', 'data/source_labels.json')
METHOD = dict(full_gine='gine', strict_gine='gine_same', wl='wl')


@dataclass(frozen=True)
class Assets:
    graph_path: Path
    roles: dict
    source: dict
    checkpoints: dict
    predictions: dict
    raw_label_path: Path
    raw_label_sha: str
    digest_map: dict
    graph_count: int

    @classmethod
    def open(cls, plan):
        if plan['s6'] != {'a': A_SHA, 'b': B_SHA} or plan['seed'] != 3405:
            raise ValueError('Unexpected S6 registration')
        files = {}

        def member(path, digest):
            check(path, digest)
            files[str(path.relative_to(ROOT))] = digest
            return path

        a = load(member(A/'FROZEN.json', A_SHA))
        b = load(member(B/'FROZEN.json', B_SHA))['files']
        if b['phase_a_freeze'] != A_SHA or plan['independent_test'] is not False or not plan['diagnostic_only']:
            raise ValueError('S6 continuation or development protocol differs')
        registration = load(member(A/'registration.json', a['registration_sha256']))
        config_a = S6 / 'configs/phase_a.json'
        config = load(member(config_a, registration['files'][str(config_a.relative_to(ROOT))]))
        config_b = load(member(S6/'configs/phase_b.json', b['phase_b_plan']))
        for name in ('neural.py', 'wl.py', 'phase_a.py'):
            p = S6/'scripts'/name
            member(p, registration['files'][str(p.relative_to(ROOT))])
        for name, digest in SCRIPT_PINS.items():
            member(S6/'scripts'/name, digest)
        inputs = load(member(A/'INPUTS.json', a['inputs_sha256']))
        if set(inputs) != set(INPUT_NAMES):
            raise ValueError('S6 inputs have an unexpected schema')
        for name in INPUT_NAMES:
            member(A/name, inputs[name])
        audit = load(A/'audit.json')
        n = audit['graphs']
        if n != plan['graph_count'] or n != 41127 or config != registration['plan']:
            raise ValueError('Unexpected S6 graph domain identity')
        if config_b['stage_a_freeze_sha256'] != A_SHA or config_b['seed'] != plan['seed']:
            raise ValueError('S6 phase B lineage differs')
        graph_path = A/'data/graphs.npz'
        roles = load(A/'data/roles.json')
        validate_rosters(roles, plan['role_counts'], n)
        expected = dict(train=config_b['source_train'], val=config_b['source_val'], **config_b['target_counts'])
        if expected != plan['role_counts'] or plan['backbones'] != list(BACKBONES) or plan['targets'] != ['H0','H3']:
            raise ValueError('S8c coverage differs from S6')
        source = load(A/'data/source_labels.json')
        if set(source) != {str(i) for i in roles['train'] + roles['val']} or any(
                type(v) is not int or v not in (0, 1) for v in source.values()):
            raise PermissionError('Invalid source label grant')
        source = {role: np.asarray([source[str(i)] for i in roles[role]], dtype=np.int8) for role in ('train','val')}
        checkpoints = dict(
            full_gine=member(A/'models/gine/selected.pt', a['neural_checkpoints']['gine']),
            strict_gine=member(B/'models/gine_same_exact/selected.pt', b['strict_gine_checkpoint']))
        paths = dict(full_gine=A/'models/gine/predictions.json',
                     strict_gine=B/'models/gine_same_exact/predictions.json', wl=A/'models/wl/predictions.json')
        predictions = {}
        for name, path in paths.items():
            key = METHOD[name]
            if key in a['predictions'] and a['predictions'][key] != b[key]:
                raise ValueError('S6 A/B prediction digest disagrees')
            obj = load(member(path, b[key]))
            if obj['model'] != key or set(obj['scores']) != set(SCORED):
                raise ValueError('Unexpected S6 prediction grant')
            for role in SCORED:
                row = obj['scores'][role]
                if set(row) != {'ids','score'} or row['ids'] != roles[role] or (
                        np.asarray(row['score']).shape != (len(roles[role]),) or not np.isfinite(row['score']).all()):
                    raise ValueError('S6 prediction roster or schema differs')
            predictions[name] = obj
        if (predictions['wl']['selected_params'] != plan['wl'] or
                predictions['strict_gine']['checkpoint_sha256'] != b['strict_gine_checkpoint']):
            raise ValueError('S6 predictor parameters differ')
        return cls(graph_path, roles, source, checkpoints, predictions, Path(config['raw_dir'])/'graph-label.csv.gz',
                   config['raw_label_sha256'], files, n)


def validate_rosters(roles, counts, n):
    if set(roles) != set(ROLES) or {k: len(v) for k, v in roles.items()} != counts:
        raise ValueError('Missing or incorrect S6 role sizes')
    ids = [i for role in ROLES for i in roles[role]]
    if len(set(ids)) != len(ids) or any(type(i) is not int or not 0 <= i < n for i in ids):
        raise ValueError('S6 roles overlap or contain an invalid graph ID')


def read_target_labels(folder, plan, assets, token):
    # Verify phase 1 before resolving or opening any gzip descriptor.
    from s8c_seal import blind_seal

    if not isinstance(token, str) or blind_seal(folder, plan, assets, verify=True) != token:
        raise PermissionError('Missing authenticated blind freeze')
    roles = assets.roles
    allow = set(roles['H0_H'] + roles['H3_H'])
    if len(allow) != len(roles['H0_H']) + len(roles['H3_H']) or allow.intersection(
            roles['train'] + roles['val'] + roles['H0_A'] + roles['H3_A']):
        raise PermissionError('Invalid held-out label grant')
    with os.fdopen(os.open(assets.raw_label_path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as compressed:
        before = os.fstat(compressed.fileno())
        if hashlib.file_digest(compressed, 'sha256').hexdigest() != assets.raw_label_sha:
            raise PermissionError('Raw OGB label checksum differs')
        compressed.seek(0)
        y = {}
        count = 0
        with gzip.GzipFile(fileobj=compressed) as stream:
            for gid, record in enumerate(stream):
                count += 1
                if gid in allow:
                    value = record.strip()
                    if value not in (b'0', b'1'):
                        raise ValueError('Malformed held-out label')
                    y[gid] = value[0] - 48
        after = os.fstat(compressed.fileno())
        if (count != assets.graph_count or set(y) != allow or
                (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) !=
                (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)):
            raise PermissionError('Label archive changed or the roster is incomplete')
    return {role: np.asarray([y[gid] for gid in roles[role]], dtype=np.int8) for role in ('H0_H','H3_H')}
