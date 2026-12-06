from copy import deepcopy
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import s8b_assets
import s8b_pairs
from s8b_assets import EXP_B, read_h_labels
from s8b_features import head_blocks, pool_nodes, save_features
from s8b_pairs import geometry_path, prepare_geometry
from s8b_run import blind_unit, bundle_outputs, score_unit, verify
from s8b_storage import blind_manifest, blind_path, final_manifest, register, scored_path
from access import _identity
from adapt import Roles, fit_bundle
from common import EXP, Unit, encode_json, load, publish, save, sha
from features import FeatureRows
from residual import ranking
from wl_geometry import build_geometry


def jsonable(value):
    return json.loads(encode_json(value))


def fake_features(ids):
    rng = np.random.default_rng(37)
    layer = [rng.normal(size=(4 + gid % 5, 64)) for gid in ids]
    pools = [pool_nodes(u) for u in layer]
    hidden = {k: np.stack([p[k] for p in pools]) for k in pools[0]}
    full = np.column_stack((rng.normal(size=(len(ids), 128)), hidden['mean_max']))
    terms, delta, bias = head_blocks(full, rng.normal(size=(2, 256)), rng.normal(size=2))
    return dict(ids=np.asarray(ids), full=full, terms=terms, head_delta=delta,
                head_bias=np.asarray(bias), gine=bias + terms.sum(axis=1), wl=rng.normal(size=len(ids)),
                sizes=np.asarray([[len(u), len(u) - 1] for u in layer]), **hidden)


def toy_graph(gid):
    atom = np.asarray([gid % 5, (gid // 2) % 5, (gid // 3) % 5])
    return atom, np.array([[0, 1], [1, 2]]), np.array([gid % 3, (gid // 2) % 3]), None


class ToyFrozen:
    def __init__(self, home, archive, s8_plan, unit_item, geo, features):
        self.home = home
        self.archive = archive
        self.plan = s8_plan
        self.item = unit_item
        self.geo = geo
        self.values = features

    def unit(self, unit):
        assert self.item['unit'] == vars(unit)
        return self.item

    def features(self, split, seed):
        return self.values

    def geometry(self, split, case):
        return self.geo

    def source_truth(self, split, ids):
        roles = self.item['roles']
        assert set(ids) == set(roles['source'] + roles['calibration'])
        return {gid: gid % 2 for gid in ids}


def fixture(tmp_path, monkeypatch):
    s8b_plan = deepcopy(load(EXP_B / 'configs/plan.json'))
    s8b_plan.update(splits=['node'], cases=['P0'], seeds=[3405])
    s8_plan = deepcopy(load(EXP / 'configs/plan.json'))
    s8_plan['geometry'].update(neighbors=3, max_pairs=120, block_size=12)
    unit = Unit('B', 'node', 'P0', 3405)
    roles = Roles(list(range(20)), list(range(20, 32)), list(range(32, 48)),
                  list(range(48, 68)), [])
    ids = roles.source + roles.calibration + roles.target + roles.evaluation
    raw = {gid: toy_graph(gid) for gid in roles.source + roles.target}
    monkeypatch.setattr(s8b_pairs, 'geometry_graphs', lambda *args: raw)
    arrays = fake_features(ids)
    f = FeatureRows(arrays['ids'], arrays['gine'], arrays['wl'], arrays['full'])
    s8_geom = build_geometry(roles.source, roles.target, raw, unit.group, s8_plan['geometry'])
    ref_ix = roles.target[::2]
    ref = ranking.fit_reference(ref_ix, f.gine[ref_ix], f.wl[ref_ix])
    labels = {gid: gid % 2 for gid in roles.source + roles.calibration}
    methods = s8_plan['primary_methods'] + s8_plan['mechanism_methods']
    pred, fits, diagnostics = fit_bundle(f, roles, labels, s8_geom, ref, 'last_layer_128',
                                        unit, s8_plan, [(m, 1.) for m in methods])
    main = dict(source=diagnostics, methods={m: p for (m, _), p in pred.items()},
                fits={m: p for (m, _), p in fits.items()})
    s8_root = tmp_path / 'synthetic_s8'
    save(s8_root / 'manifest_frozen.json', {'toy': True})
    digest = sha(s8_root / 'manifest_frozen.json')
    monkeypatch.setattr(s8b_assets, 'S8', s8_root)
    monkeypatch.setattr(s8b_assets, 'S8_SHA', digest)
    s8b_plan['s8_sha256'] = digest
    save(tmp_path / 'configs/plan.json', s8b_plan)
    for name in ('run.sh', 'README.md', 'EXPERIMENT_DESIGN.md', '.gitignore', 'unit_tests.log'):
        (tmp_path / name).write_text('synthetic input\n')
    labelfile = tmp_path / 'toy_graph_labels.txt'
    labelfile.write_bytes(b'0\n1\n' * (len(ids) // 2))
    archive = SimpleNamespace(pins=lambda: {}, expected=lambda split, case, role: roles.evaluation,
                              raw_label_meta=lambda: dict(path=str(labelfile), graph_count=len(ids),
                                                          record_bytes=2, identity=_identity(labelfile.stat())))
    frozen = ToyFrozen(s8_root, archive, s8_plan,
                       jsonable(dict(unit=vars(unit), roles=vars(roles), ids=roles.evaluation,
                                     suites={'main': main})),
                       jsonable(vars(s8_geom)), f)
    receipt = dict(split=unit.split, seed=unit.seed, cases=[unit.case], graphs=len(ids),
                   errors=dict(gine_decomposition=0., mean_max=0.),
                   mean_max_float64_accumulation_gap=0., s8_sha256=digest)
    save_features(tmp_path, unit.split, unit.seed, arrays, receipt)
    return frozen, s8b_plan, unit


def test_all_modules_blind_gate_report_and_verify(tmp_path, monkeypatch):
    frozen, plan, unit = fixture(tmp_path, monkeypatch)
    with pytest.raises(PermissionError, match='blind manifest'):
        read_h_labels(frozen, 'unsealed', tmp_path, plan)
    register(tmp_path, plan)
    geometry = prepare_geometry(frozen, unit.split, unit.case, plan)
    save(geometry_path(tmp_path, unit.split, unit.case), geometry)
    blind_unit(tmp_path, frozen, unit, plan)
    digest = blind_manifest(tmp_path, plan)
    labels = read_h_labels(frozen, digest, tmp_path, plan)
    y = labels[unit.split, unit.case]
    assert y.tolist() == [gid % 2 for gid in frozen.item['ids']]
    score_unit(tmp_path, frozen, unit, y, plan)
    final = final_manifest(tmp_path, plan, digest)
    for name, payload in bundle_outputs(tmp_path, plan, digest, final).items():
        publish(tmp_path / name, payload)
    assert verify(tmp_path, frozen, plan)['units'] == 1
    save(tmp_path / 'independent_fixture.json', dict(s8_plan=frozen.plan, item=frozen.item, geo=frozen.geo))
    environment = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(EXP_B / 'scripts'), str(EXP_B / 'tests')))}
    command = [sys.executable, '-B', '-c',
               'import sys; from pathlib import Path; from test_workflow import ToyFrozen; '
               'from s8b_run import load_features, verify; from common import load; from features import FeatureRows; '
               'p=Path(sys.argv[1]); snapshot=load(p / "independent_fixture.json"); '
               'f=load_features(p, "node", 3405); fields=("ids", "gine", "wl", "full"); '
               's8=ToyFrozen(None, None, snapshot["s8_plan"], snapshot["item"], snapshot["geo"], '
               'FeatureRows(*(f[k] for k in fields))); '
               'assert verify(p, s8, load(p / "configs/plan.json"))["units"] == 1', str(tmp_path)]
    subprocess.run(command, cwd=tmp_path, env=environment, check=True)

    report = (tmp_path / 'REPORT.md').read_text()
    for title in ('模块 1A', '模块 1B', '模块 1C', '模块 2A', '模块 2B', '模块 3A', '模块 3B',
                  '模块 4', '[DIAGNOSTIC-ORACLE]', '面向 S9'):
        assert title in report
    for before in ('模块 1C', '模块 2A', '模块 3A'):
        assert report.index(before) < report.index('## [DIAGNOSTIC-ORACLE]')
    artifact = load(scored_path(tmp_path, unit))
    oracle = artifact['diagnostic_oracle']
    assert oracle['label'] == '[DIAGNOSTIC-ORACLE]'
    assert len(oracle['subspaces']['cv']) == 11
    assert all(len(values) == 3 for values in oracle['subspaces']['cv'].values())
    assert len(oracle['pooling']) == 8
    assert set(oracle['pairs']['reweighted']) == {'w_oracle_matched', 'w_oracle_strong', 'w_oracle_cv'}
    folds = oracle['cv_test_ids']
    assert len(folds) == 5
    assert sorted(gid for ids in folds for gid in ids) == frozen.item['ids']
    assert len(oracle['pairs']['reweighted']['w_oracle_cv']['folds']) == 5
    assert all(fold['metrics']['n'] == fold['test_n'] for fold in oracle['pairs']['reweighted']['w_oracle_cv']['folds'])
    assert 'positive_rate' not in artifact['scored']['domains']['A']
    assert artifact['scored']['domains']['H']['positive_rate'] == .5
    assert all(name in artifact['scored']['sharpness'] for name in ('gamma_1', 'hard_top8', 'hard_top1'))

    path = blind_path(tmp_path, unit)
    original = path.read_bytes()
    path.write_bytes(original + b'\n')
    with pytest.raises(PermissionError, match='Invalid receipt'):
        read_h_labels(frozen, digest, tmp_path, plan)
    path.write_bytes(original)
    report_file = tmp_path / 'REPORT.md'
    report_file.write_text(report + 'tampered\n')
    with pytest.raises(ValueError, match='Nonreproducible result'):
        verify(tmp_path, frozen, plan)
