"""Map the registered experiment grid to frozen upstream units and roles."""
from dataclasses import dataclass, replace
from io import BytesIO
import json
import re
from types import SimpleNamespace

import numpy as np

from s11b_v2_assets import Assets
from s11b_v2_io import S8C, S10A, S11A, query_tag, source_key, units as track1_units
from s11b_v2_oracle import Grant
from s8b_assets import FrozenS8
from s12_io import S6_DATA, units as track2_units
from s13_io import ROOT, canonical_path, check_digest, file_hash, read_bound, verify_pins


@dataclass(frozen=True)
class Unit:
    track: int
    native: object

    @property
    def name(self):
        return self.native.name

    @property
    def scope(self):
        u = self.native
        return f'{u.dataset}/{u.backbone}/{u.case}' if self.track == 1 else u.scope

    @property
    def dataset(self):
        return {'mut': 'Mutagenicity', 'mol': 'ogbg-molhiv', 'molhiv': 'ogbg-molhiv',
                'molbbbp': 'ogbg-molbbbp'}.get(self.native.dataset, self.native.dataset)

    @property
    def backbone(self):
        return 'gine' if self.track == 1 else self.native.backbone

    @property
    def direction(self):
        if self.track == 1:
            return 'up' if self.native.case in ('P0', 'H3') else 'down'
        return self.native.direction

    def row(self):
        return dict(track=self.track, unit=self.name, scope=self.scope, dataset=self.dataset,
                    backbone=self.backbone, direction=self.direction, seed=self.native.seed)


@dataclass(frozen=True)
class Roles:
    a: np.ndarray
    h: np.ndarray
    a_sizes: np.ndarray
    h_sizes: np.ndarray
    q5: np.ndarray
    grant: Grant


@dataclass(frozen=True)
class PredictionReference:
    ids: np.ndarray
    wl_a: np.ndarray
    wl_h: np.ndarray
    gine_a: np.ndarray | None
    alpha: float
    intercept: float
    rho: float
    delta_size: float
    zero: dict


def validate_graph_roster(ids, count, role):
    if (type(count) is not int or not ids or len(set(ids)) != len(ids)
            or any(type(i) is not int or not 0 <= i < count for i in ids)):
        raise PermissionError(f'Invalid registered {role} graph ID roster')


def _frozen_json_field(raw, field):
    """Read one top-level field from the canonical frozen JSON without decoding labels."""
    key = re.compile(rb'(?m)^  "' + field.encode('ascii') + rb'": ')
    matches = list(key.finditer(raw))
    if len(matches) != 1:
        raise PermissionError(f'Frozen JSON role {field} is missing or ambiguous')
    return json.JSONDecoder().raw_decode(raw[matches[0].end():].decode())[0]


@dataclass(frozen=True)
class SourceOnlyS8(FrozenS8):
    """Serve the same S7 targets from source-only files rather than shared raw labels."""

    source_by_split: dict

    def source_truth(self, split, ids):
        values = self.source_by_split[split]
        if len(set(ids)) != len(ids) or not set(ids) <= values.keys():
            raise PermissionError('S7 source-label request exceeds its frozen role')
        return {gid: values[gid] for gid in ids}


def source_only_s8(frozen, upstream_plan):
    source = {}
    for split in upstream_plan['mutagenicity']['splits']:
        values = {}
        for seed in upstream_plan['mutagenicity']['seeds']:
            file, model = frozen.archive.s7_model('B', split, seed)
            train = canonical_path(file.parent, 'B-models/train-labels.json')
            expected = frozen.archive.s7_member(train)
            if expected != model['receipt']['files_sha256'][train.relative_to(ROOT).as_posix()]:
                raise PermissionError('S7 source-label file differs from its model receipt')
            raw = json.loads(read_bound(train, expected))
            for name, data in (('train', raw), ('cal', model['cal_labels'])):
                ids = model['roles'][name]
                if (set(data) != {str(i) for i in ids} or len(set(ids)) != len(ids)
                        or set(ids) & frozen.archive.held or
                        any(type(y) is not int or y not in (0, 1) for y in data.values())):
                    raise PermissionError(f'Invalid S7 source-only {name} labels for {split}/{seed}')
                for gid in ids:
                    y = data[str(gid)]
                    if values.setdefault(gid, y) != y:
                        raise PermissionError(f'Inconsistent S7 source labels for {split}/{gid}')
        source[split] = values
    return SourceOnlyS8(frozen.archive, frozen.manifest, frozen.plan, source)


class Registry:
    def __init__(self, plan, *, oracle_only=False):
        self.plan = plan
        verify_pins(plan)
        self.paths = {int(k): canonical_path(ROOT, v) for k, v in plan['tracks'].items()}
        self.upstream = {i: self.bound(folder / 'configs/plan.json') for i, folder in self.paths.items()}
        self.blind = {i: self.bound(folder / 'blind_manifest.json') for i, folder in self.paths.items()}
        self.diagnostic = {i: self.bound(folder / 'diagnostic_manifest.json') for i, folder in self.paths.items()}
        self.assets_dir = self.paths[2] / 'results/assets'
        stage = self.assets_dir / 'stage_a_manifest.json'
        self.stage_a = self.bound(stage)
        check_digest(self.blind[2]['stage_a_manifest_sha256'], plan['pins'][str(stage.relative_to(ROOT))], stage)
        for track, folder in self.paths.items():
            check_digest(self.diagnostic[track]['blind_sha256'],
                         plan['pins'][str((folder / 'blind_manifest.json').relative_to(ROOT))], folder)
        self.units = tuple([Unit(1, u) for u in track1_units(self.upstream[1])]
                           + [Unit(2, u) for u in track2_units(self.upstream[2])])
        self.splits = {}
        self.a1 = None
        self.sizes = {}
        self._mut_roles = None
        self._mol_roles = None
        self._validate_inventory(oracle_only=oracle_only)

    def bound(self, path):
        return json.loads(read_bound(path, self.plan['pins'][path.relative_to(ROOT).as_posix()]))

    def stage_asset(self, section, key):
        row = self.stage_a[section][key]
        return canonical_path(self.assets_dir, row['path']), row['sha256']

    def active_channel(self, unit, roles):
        from s13_engine import cohorts, native_query_key
        from s13_oracle import npz_channel, receipt_channel

        if unit.track == 1:
            rel = f'results/{unit.name}/oracle_receipts.jsonl'
            path = canonical_path(self.paths[1], rel)
            names = {query_tag(strategy, k, seed): native_query_key(unit, strategy, k, seed)
                     for strategy, k, seed in cohorts(self.plan)}
            return receipt_channel(path, self.blind[1]['files'][rel], names)
        path, expected = self.stage_asset('labels', f'{unit.native.split_key}_A')
        return npz_channel(path, expected, roles.a)

    def track2_history(self, unit):
        rel = f'results/blind/{unit.name}.json'
        return json.loads(read_bound(canonical_path(self.paths[2], rel), self.blind[2]['blind_files'][rel]))

    def _s6_role_ids(self):
        if self._mol_roles is None:
            s8c = self.bound(S8C / 'blind_manifest.json')
            path = S6_DATA / 'roles.json'
            self._mol_roles = json.loads(read_bound(path, s8c['assets'][path.relative_to(ROOT).as_posix()]))
        return self._mol_roles

    def _mut_registered_roles(self):
        if self._mut_roles is None:
            from access import Archive, S7_RUN

            archive = Archive.open()
            source_ids = set()
            plan = self.upstream[1]['mutagenicity']
            for split in plan['splits']:
                for seed in plan['seeds']:
                    path = S7_RUN / 'models' / split / str(seed) / 'B.json'
                    raw = read_bound(path, archive.s7_member(path))
                    roles = _frozen_json_field(raw, 'roles')
                    source_ids.update(i for name in ('train', 'val', 'cal') for i in roles[name])
            self._mut_roles = archive, frozenset(source_ids)
        return self._mut_roles

    def active_grant(self, unit):
        """Reconstruct the global A/H/S grant from frozen role metadata alone."""
        u = unit.native
        if unit.track == 1:
            if u.dataset == 'mut':
                archive, source = self._mut_registered_roles()
                a = archive.expected(u.backbone, u.case, 'A')
                held = archive.held
            else:
                roles = self._s6_role_ids()
                a = roles[f'{u.case}_A']
                held = frozenset(roles['H0_H'] + roles['H3_H'])
                source = frozenset(roles['train'] + roles['val'])
        else:
            a = self.splits[u.split_key]['a_ids']
            keys = {w.native.split_key for w in self.units if w.track == 2 and w.dataset == unit.dataset}
            splits = [self.splits[key] for key in keys]
            held = frozenset(i for split in splits for role in ('h_ids', 'veto_h_ids', 'global_h_ids')
                             for i in split[role])
            source = frozenset(i for split in splits for role in ('train_ids', 'cal_ids', 'val_ids')
                               for i in split[role])
            if u.dataset == 'molhiv':
                roles = self._s6_role_ids()
                held |= frozenset(roles['H0_H'] + roles['H3_H'])
                source |= frozenset(roles['train'] + roles['val'])
        grant = Grant(frozenset(a), held, source)
        if len(grant.a) != len(a) or (unit.track == 2 and grant.allowed != grant.a):
            raise PermissionError(f'Invalid frozen A-only grant on {unit.name}')
        return SimpleNamespace(a=np.asarray(a, dtype=np.int64), grant=grant)

    def oracle_registration(self, name):
        from s13_engine import cohorts, native_query_key, query_replay

        unit = next((u for u in self.units if u.name == name), None)
        if unit is None:
            raise PermissionError('Oracle unit is outside the frozen S13 grid')
        roles = self.active_grant(unit)
        frozen = query_replay(self, unit)
        registration = [
            dict(key=query_tag(strategy, k, seed), rounds=[k], first=frozen[native_query_key(unit, strategy, k, seed)])
            for strategy, k, seed in cohorts(self.plan)
        ]
        return self.active_channel(unit, roles), roles.grant, registration

    def _validate_inventory(self, *, oracle_only):
        expected_controls = {
            'ad_v3_unified_v2dir': dict(direction='ad_v2_dir_anchored', oof_selection='frozen_v2'),
            'ad_v3_unified_v2dir_nested_oof': dict(direction='ad_v2_dir_anchored', oof_selection='nested'),
        }
        if self.plan['fusion_controls'] != expected_controls:
            raise PermissionError('S13 fusion ablation registration differs')
        if len({u.name for u in self.units}) != len(self.units):
            raise PermissionError('Duplicate registered unit')
        for tr in (1, 2):
            rows = [u for u in self.units if u.track == tr]
            a = [vars(u.native) for u in rows]
            if tr == 2:
                a = [dict(row, name=u.name) for row, u in zip(a, rows, strict=True)]
            if (len(rows) != self.plan['units'][str(tr)]
                    or len({u.scope for u in rows}) != self.plan['scopes'][str(tr)]
                    or self.blind[tr]['units'] != a):
                raise PermissionError(f'Track {tr} does not match the frozen unit matrix')
            upstream = self.upstream[tr]
            for k in ('budgets', 'query_seeds', 'div_seeds'):
                frozen = upstream[k]
                if k == 'budgets':
                    frozen = [budget for budget in frozen if budget in self.plan[k]]
                if frozen != self.plan[k]:
                    raise PermissionError(f'Different frozen grid for Track {tr}: {k}')
        for folder in (S10A, S11A):
            doc = self.bound(folder / 'blind_manifest.json')
            if self.blind[1]['units'] != doc['units']:
                raise PermissionError(f'Track 1 unit matrix disagrees with {folder.name}')
        t2 = [u.native for u in self.units if u.track == 2]
        keys = {u.split_key for u in t2}
        inventory = dict(datasets={u.dataset for u in t2}, splits=keys, wl=keys, units={u.name for u in t2})
        for section, names in inventory.items():
            if set(self.stage_a[section]) != names:
                raise PermissionError(f'Missing or extra Stage-A {section} keys')
        if {f'{k}_A' for k in keys} != set(self.blind[2]['label_a_pins']):
            raise PermissionError('Frozen Stage-A A label roster differs')
        expected_h = self.blind[2]['label_h_pins']
        if expected_h['mode'] == 'isolated':
            if set(expected_h['pins']) != {f'{k}_H' for k in keys}:
                raise PermissionError('Frozen Stage-A H label roster differs')
            label_keys = set(self.blind[2]['label_a_pins']) | set(expected_h['pins'])
        elif expected_h['mode'] == 'deferred_raw':
            label_keys = set(self.blind[2]['label_a_pins'])
            if set(expected_h['pins']) != inventory['datasets']:
                raise PermissionError('Unregistered deferred evaluation label dataset')
            for dataset, label in expected_h['pins'].items():
                if self.upstream[2]['dataset_pins'][label['pin_key']] != label['sha256']:
                    raise PermissionError(f'Deferred evaluation label pin differs for {dataset}')
        else:
            raise PermissionError('Unknown frozen evaluation label mode')
        if set(self.stage_a['labels']) != label_keys:
            raise PermissionError('Unregistered Stage-A label asset')
        for k in label_keys:
            path, expected = self.stage_asset('labels', k)
            pinned = self.blind[2]['label_a_pins'][k] if k.endswith('_A') else expected_h['pins'][k]
            if path != self.assets_dir / 'labels' / (k + '.npz') or pinned != {
                    'path': path.relative_to(self.paths[2]).as_posix(), 'sha256': expected}:
                raise PermissionError('Unexpected frozen label path or digest')
        for k in keys:
            if oracle_only:
                path, expected = self.stage_asset('splits', k)
                raw = read_bound(path, expected)
                fields = ('a_ids', 'h_ids', 'veto_h_ids', 'global_h_ids', 'train_ids', 'val_ids', 'cal_ids')
                self.splits[k] = {field: _frozen_json_field(raw, field) for field in fields}
            else:
                self.splits[k] = self.read_stage('splits', k)

    def read_stage(self, section, key):
        path, expected = self.stage_asset(section, key)
        return json.loads(read_bound(path, expected))

    def open_features(self):
        """Authenticate upstream assets without opening the target label channels."""
        self.a1 = Assets.open(self.upstream[1])
        s10 = self.a1.base
        s9 = s10.base
        mut = source_only_s8(s9.mut, self.upstream[1])
        self.a1 = replace(self.a1, base=replace(s10, base=replace(s9, mut=mut)))
        label_pins = self.a1.label_digests()
        if label_pins != self.blind[1]['label_sha256']:
            raise PermissionError('Track 1 label registration differs from the upstream freeze')
        for name, expected in self.a1.pins.items():
            if self.blind[1]['upstream'].get(name) != expected:
                raise PermissionError(f'Track 1 feature registration differs for {name}')
        for section in ('datasets', 'wl', 'units'):
            for key in self.stage_a[section]:
                path, expected = self.stage_asset(section, key)
                check_digest(file_hash(path), expected, path)
        for key in self.stage_a['datasets']:
            path, expected = self.stage_asset('datasets', key)
            with np.load(BytesIO(read_bound(path, expected)), allow_pickle=False) as z:
                self.sizes[key] = z['sizes']
        row = self.stage_a['dataset_manifest']
        path = canonical_path(self.assets_dir, row['path'])
        check_digest(file_hash(path), row['sha256'], path)

    def prediction_reference(self, unit, roles):
        u = unit.native
        if unit.track == 1:
            anchor = self.a1.anchor(u)
            rel = f'results/source/{source_key(u)}.json'
            model = json.loads(read_bound(canonical_path(S11A, rel), self.a1.s11a_doc['files'][rel]))
            if (model['key'] != source_key(u) or model['train_ids'] != list(anchor.train)
                    or model['cal_ids'] != list(anchor.cal)
                    or self.a1.s11a_plan['rho'] != self.a1.upstream_plan['laplacian']['rho']):
                raise PermissionError('S11A source fit differs from the frozen direction anchor')
            refs = anchor.refs
            delta = float(np.median(roles.a_sizes) - np.median(self.a1.source_train_sizes(u)))
            source = self.a1.s11a_scores(u)
            if not (np.array_equal(source['A_ids'], roles.a) and np.array_equal(source['H_ids'], roles.h)):
                raise PermissionError('Frozen S11A directional reference rosters differ')
            zero = dict(
                gnn_raw=(anchor.a.gine[refs], anchor.h.gine, anchor.h.gine),
                wl_raw=(anchor.a.wl[refs], anchor.h.wl, anchor.h.wl),
                fixed_fusion=(anchor.a.rank[refs], anchor.h.rank, anchor.h.fusion),
            )
            for name in ('plain_source_ridge', 'size_weighted_wl/1'):
                a = source[f'{name}|single__A'][refs]
                h = source[f'{name}|single__H']
                zero[name if name == 'plain_source_ridge' else name + '|S'] = a, h, h
            direction = 'size_weighted_wl/1|S' if delta > 0. else 'plain_source_ridge'
            zero['dir_source_anchor|S'] = zero[direction]
            return PredictionReference(
                anchor.a.ids[refs], anchor.a.wl[refs], anchor.h.wl, anchor.a.gine[refs],
                anchor.alpha, anchor.intercept, model['rho'], delta, zero,
            )
        from s12_engine import prepare_unit
        from s13_engine import zero_margins

        # S12's frozen source/readout fit needs no target labels. Recompute its
        # A scores because the historical blind pack only retained H scores.
        data = prepare_unit(u, self.upstream[2], self.stage_a, self.assets_dir)
        if not (np.array_equal(data.a.ids, roles.a) and np.array_equal(data.h.ids, roles.h)):
            raise PermissionError('Frozen S12 directional reference rosters differ')
        if data.rho != self.track2_history(unit)['rho']:
            raise PermissionError('Frozen S12 source ridge differs from its archived selection')
        zero = {name: (p.a, p.h, p.lh) for name, p in zero_margins(unit, data).items()}
        return PredictionReference(
            roles.a, data.wl_a, data.wl_h, None, data.alpha, data.intercept, data.rho, data.delta_size, zero,
        )

    def roles(self, unit):
        from s10_stats import q5

        u = unit.native
        if unit.track == 1:
            a, h, grant = self.a1.rosters(u)
            count = self.a1.label_spec(u.dataset).count
            validate_graph_roster(a, count, 'Track 1 A')
            validate_graph_roster(h, count, 'Track 1 H')
            a_sizes, sizes = self.a1.role_sizes(u, a, h)
            has_tail = u.dataset == 'mol' and u.case == 'H3'
        else:
            split = self.splits[u.split_key]
            a, h = split['a_ids'], split['h_ids']
            count = split['n_graphs']
            if len(self.sizes[u.dataset]) != count:
                raise PermissionError(f'Track 2 graph count differs on {unit.name}')
            validate_graph_roster(a, count, 'Track 2 A')
            validate_graph_roster(h, count, 'Track 2 H')
            a_sizes, sizes = self.sizes[u.dataset][a], self.sizes[u.dataset][h]
            grant = self.active_grant(unit).grant
            has_tail = u.dataset == 'molhiv'
        if len(set(a)) != len(a) or len(set(h)) != len(h) or set(a) & set(h) or not set(h) <= grant.held:
            raise PermissionError(f'Invalid frozen roles for {unit.name}')
        a, h, sizes = (np.asarray(v, dtype=np.int64) for v in (a, h, sizes))
        return Roles(a, h, a_sizes, sizes, q5(h, sizes) if has_tail else np.empty(0, dtype=np.int64), grant)
