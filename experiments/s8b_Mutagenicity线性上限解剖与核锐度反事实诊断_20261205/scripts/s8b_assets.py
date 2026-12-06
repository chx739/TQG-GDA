"""Authenticated S8-only inputs and the separated S8b label gateway."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

EXP_B = Path(__file__).resolve().parents[1]
S8 = EXP_B.parent / 's8_Mutagenicity目标结构对比引导的源监督残差适配_20261204'
S8_SHA = '6e743d44e62cb0c3d73e21658d2bb81d5f26cc1b3912e31a5d6cf7a1de34e4a7'
sys.path.insert(1, str(S8 / 'scripts'))

from access import Archive, _records, check_asset_receipt, read_source
from adapt import group_path, roles_for, unit_path
from common import Unit, checked, load, sha
from features import FeatureRows, model_paths


def units_b(plan):
    return [Unit(plan['track'], split, case, seed) for split in plan['splits']
            for case in plan['cases'] for seed in plan['seeds']]


@dataclass(frozen=True)
class FrozenS8:
    archive: Archive
    manifest: dict
    plan: dict

    @classmethod
    def open(cls, plan):
        if plan['s8_sha256'] != S8_SHA or plan['independent_test'] is not False or not plan['diagnostic_only']:
            raise ValueError('S8b plan differs from the registered development protocol')
        manifest = checked(S8 / 'manifest_frozen.json', S8_SHA)
        archive = Archive.open()
        if manifest['units'] != 70 or any(manifest['inputs'].get(k) != v for k, v in archive.pins().items()):
            raise ValueError('S8 freeze disagrees with the upstream label-free asset pins')
        if any(Path(name).name.endswith('_graph_labels.txt') for name in manifest['inputs']):
            raise PermissionError('The raw graph-label archive cannot be read as a blind input')
        check_asset_receipt(manifest['inputs'])
        s8_plan = checked(S8 / 'configs/plan.json', manifest['files']['configs/plan.json'])
        for name, digest in manifest['files'].items():
            if name.startswith('scripts/') and sha(S8 / name) != digest:
                raise ValueError(f'Frozen S8 dependency changed at {name}')
        planned = {(u.track, u.split, u.case, u.seed) for u in units_b(plan)}
        expected = {('B', split, case, seed) for split in ('node', 'edge')
                    for case in ('P0', 'P2', 'P3') for seed in range(3405, 3410)}
        if planned != expected or len(planned) != len(units_b(plan)):
            raise ValueError('S8b requires all 30 frozen Track B units')
        return cls(archive, manifest, s8_plan)

    def member(self, path):
        return self.manifest['files'][path.relative_to(S8).as_posix()]

    def unit(self, unit):
        path = unit_path(S8, unit)
        item = checked(path, self.member(path))
        features, receipt = model_paths(S8, unit.split, unit.seed, unit.track)
        if (item['feature_sha256'], item['feature_receipt_sha256']) != (self.member(features), self.member(receipt)):
            raise ValueError('S8 unit feature dependencies differ from the manifest')
        _, model = self.archive.s7_model(unit.track, unit.split, unit.seed)
        roles = roles_for(self.archive, unit, model['roles'])
        if (item['roles'] != vars(roles) or item['ids'] != roles.evaluation
                or item['unit'] != vars(unit)):
            raise ValueError('S8 unit roles or identity differ')
        return item

    def features(self, split, seed):
        path, receipt_path = model_paths(S8, split, seed, 'B')
        receipt = checked(receipt_path, self.member(receipt_path))
        if (receipt['track'], receipt['split'], receipt['seed']) != ('B', split, seed):
            raise ValueError('S8 feature receipt identity differs')
        if sha(path) != self.member(path):
            raise ValueError('S8 frozen features changed')
        return FeatureRows.load(path)

    def geometry(self, split, case):
        path = group_path(S8, ('B', split, case), 'main')
        item = checked(path, self.member(path))
        if (item['key'], item['variant'], item['seeds']) != (['B', split, case], 'main', self.plan['seeds']):
            raise ValueError('S8 geometry identity differs')
        return item['geometry']

    def source_truth(self, split, ids):
        return read_source(self.archive, split, ids)


def read_h_labels(frozen, expected_blind, folder, plan):
    """Open only the frozen H byte ranges and only after verifying every blind output."""
    from s8b_storage import blind_manifest

    if blind_manifest(folder, plan, verify=True) != expected_blind:
        raise PermissionError('The complete S8b blind manifest is required')
    if sha(S8 / 'manifest_frozen.json') != S8_SHA:
        raise PermissionError('The S8 manifest changed')
    result = {}
    for split in plan['splits']:
        for case in plan['cases']:
            ids = frozen.archive.expected(split, case, 'H')
            unit = Unit('B', split, case, plan['seeds'][0])
            if frozen.unit(unit)['ids'] != list(ids):
                raise PermissionError('S8b evaluation roster differs from the S8 freeze')
            labels = _records(list(ids), set(ids), frozen.archive.raw_label_meta())
            result[split, case] = np.array([labels[gid] for gid in ids], dtype=np.int8)
    return result


def check_close(name, actual, expected, tolerance):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f'Invalid S8 anchor shape/values for {name}')
    error = float(np.max(np.abs(a - b), initial=0.))
    if error >= tolerance:
        raise ValueError(f'S8 anchor {name} differs by {error:g} (limit {tolerance:g})')
    return error
