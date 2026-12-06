"""All artifacts and labels in this test are generated inside pytest's scratch directory."""
from copy import deepcopy
import gzip
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import s8c_run
from s8c_assets import read_target_labels, validate_rosters
from s8c_extract import blocks, feature_path
from s8c_io import EXP, ROLES, SCORED, load,publish,save,save_npz,sha
from s8c_run import blind_stage,evaluate,outputs,verify
from s8c_probes import blind_model, feature_roles, wl_roles
from s8c_seal import diagnostic_seal, test_receipt as checked_test_evidence, validate_blind


def make_fixture(folder, monkeypatch):
    plan = deepcopy(load(EXP/'configs/plan.json'))
    plan['rho'] = [.001,.01,.1]
    plan['role_counts'] = {r: 30 if r in ('train','val') else 16 for r in ROLES}
    plan['graph_count'] = sum(plan['role_counts'].values())
    ids = np.arange(plan['graph_count'])
    y = ids % 2
    roles = {}
    start = 0
    for role, n in plan['role_counts'].items():
        roles[role] = ids[start:start+n].tolist()
        start += n
    validate_rosters(roles,plan['role_counts'],len(ids))
    rng = np.random.default_rng(709)
    latent = y*1.8 + rng.normal(0,.8,len(ids))
    gene = np.zeros((len(ids),512))
    gene[:, [0,128,256,384]] = np.column_stack((latent, latent*.6+.03, latent+.01, latent+1))
    w = np.zeros(512)
    w[[0,128,256,384]] = [.2, .2,.4,.3]
    bias = -.7
    terms,gine = blocks(gene,w,bias)
    wl = latent + rng.normal(0,.4,len(y))
    score_map = {}
    for name, scores in (('full_gine',gine),('strict_gine',gine),('wl',wl)):
        score_map[name] = {'scores':{r:{'score':scores[roles[r]].tolist()} for r in SCORED}}
    prior = {r:y[roles[r]].astype(np.int8) for r in ('train','val')}
    raw = folder/'graph-label.csv.gz'
    with gzip.open(raw,'wb') as stream:
        stream.write(b''.join(f'{v}\n'.encode() for v in y))
    assets = SimpleNamespace(roles=roles, source=prior, predictions=score_map, raw_label_path=raw,
        raw_label_sha=sha(raw), digest_map={}, graph_count=len(ids))
    wl_arrays = {}
    stats = {}
    for role,r_ids in roles.items():
        n = len(r_ids)
        sizes = np.column_stack((5+np.asarray(r_ids)%10, 4+np.asarray(r_ids)%10))
        wl_arrays[f'{role}__score'] = wl[r_ids]
        wl_arrays[f'{role}__sizes'] = sizes
        wl_arrays[f'{role}__ids'] = np.asarray(r_ids)
        errors = dict(head=0.,mean_max=0.)
        if role in SCORED:
            errors['replay'] = 0.
        stats[role] = dict(n=int(sizes[:,0].sum()),node_mean=(gene[r_ids,256:384].mean(0)),
                           covariance_trace=1.,errors=errors)
        row = gene[r_ids,256:384]
        pools = dict(mean=row,max=gene[r_ids,384:],sum=row*sizes[:,0,None],
                     logsumexp=row+np.log(sizes[:,0,None]),q90=row+.1,std=np.abs(row)*.1)
        for model in plan['backbones']:
            save_npz(feature_path(folder,model,role),dict(ids=np.asarray(r_ids),score=gine[r_ids],full=gene[r_ids],
                     native_score=gine[r_ids],terms=terms[r_ids],w=w,bias=np.asarray(bias),**pools))
    for model in plan['backbones']:
        save(feature_path(folder,model),dict(model=model,roles=stats))
    save_npz(folder/'results/wl.npz',wl_arrays)
    ood = dict(unseen_token_fraction=.1,unseen_l2_energy_fraction_mean=.2,unseen_l2_energy_fraction_median=.2,
               seen_unique_colors_per_graph=3.,unseen_unique_colors_per_graph=1.)
    save(folder/'results/wl_receipt.json',dict(errors=dict.fromkeys(SCORED,0.),
        support={r:{str(h):ood for h in range(4)} for r in ROLES}))
    cross = folder/'fake_s8b'
    b = dict(anchors={'fixed_fusion':{'auc':.6}},oracle={'subspaces':{'full_128_nobias':{'.1':{'auc':.65}}},
          'oracle_weights':{'w_oracle_cv':{'vs_source_residual':{'auc':.01}}}},
          alignment={'gine_center':{'wl_fusion':{'auc':.62}}},
          pooling={'mean':{'scores':{'wl_fusion':{'auc':.63}}}})
    save(cross/'results_aggregate.json',dict(pooled=b))
    monkeypatch.setattr(s8c_run,'S8B',cross)
    plan['s8b_aggregate_sha256'] = sha(cross/'results_aggregate.json')
    save(folder/'configs/plan.json',plan)
    for name in ('README.md','EXPERIMENT_DESIGN.md','run.sh','.gitignore'):
        (folder/name).write_text('synthetic fixture\n')
    save(folder/'unit_tests.log',checked_test_evidence(folder,7))
    return assets,plan


def test_full_synthetic_gate_diagnostic_and_verify(tmp_path,monkeypatch):
    assets,plan = make_fixture(tmp_path,monkeypatch)
    archive_opens = []
    system_open = os.open
    def spy(path, *args, **kwargs):
        if str(path) == str(assets.raw_label_path):
            archive_opens.append(path)
        return system_open(path, *args, **kwargs)
    monkeypatch.setattr(os,'open',spy)
    with pytest.raises(PermissionError):
        read_target_labels(tmp_path,plan,assets,'test')
    # The blind operation must succeed while the raw label path does not exist.
    raw = assets.raw_label_path
    hidden = raw.with_suffix('.hidden')
    raw.rename(hidden)
    seal = blind_stage(tmp_path,assets,plan)
    hidden.rename(raw)
    blinded = tmp_path/'results/blind_artifacts.json'
    contents = blinded.read_bytes()
    blinded.write_bytes(contents+b'\n')
    with pytest.raises(PermissionError):
        read_target_labels(tmp_path,plan,assets,seal)
    blinded.write_bytes(contents)
    assert archive_opens == []
    feature_receipt = feature_path(tmp_path,'full_gine')
    original = feature_receipt.read_bytes()
    altered = load(feature_receipt)
    altered['roles']['H0_H']['errors']['head'] = 1.
    from s8c_io import encode
    feature_receipt.write_bytes(encode(altered))
    with pytest.raises(PermissionError, match='replay evidence'):
        validate_blind(tmp_path,assets,plan)
    feature_receipt.write_bytes(original)
    granted = read_target_labels(tmp_path,plan,assets,seal)
    assert set(granted) == {'H0_H','H3_H'}
    assert len(archive_opens) == 1
    evaluate(tmp_path,assets,plan,granted)
    for name,value in outputs(tmp_path,plan,seal).items():
        publish(tmp_path/name,value)
    diagnostic_seal(tmp_path,plan,seal)
    assert verify(tmp_path,assets,plan)['units'] == 4
    assert len(archive_opens) == 1
    save(tmp_path/'verify_fixture.json', dict(roles=assets.roles, source=assets.source, predictions=assets.predictions,
                                             digest_map=assets.digest_map,raw_label_sha=assets.raw_label_sha))
    environment = {**os.environ,'PYTHONPATH':str(EXP/'scripts')}
    command = [sys.executable,'-B','-c',
               'import sys; from pathlib import Path; from types import SimpleNamespace; import numpy as np; '
               'from s8c_io import load; import s8c_run; p=Path(sys.argv[1]); s8c_run.S8B=p/"fake_s8b"; '
               'a=load(p/"verify_fixture.json"); a["source"]={k:np.array(v) for k,v in a["source"].items()}; '
               'assert s8c_run.verify(p,SimpleNamespace(**a),load(p/"configs/plan.json"))["units"] == 4',
               str(tmp_path)]
    subprocess.run(command,cwd=tmp_path,env=environment,check=True)
    result = load(tmp_path/'results_summary.json')
    for model in result['models'].values():
        for role,item in model['oracle'].items():
            assert len(item['subspaces']) == 14 and len(item['pooling']) == 8
            assert sorted(gid for group in item['test_ids'] for gid in group) == assets.roles[role]
            assert item['label'] == '[DIAGNOSTIC-ORACLE]'
    report = (tmp_path/'REPORT.md').read_text()
    safe,oracle = report.split('## [DIAGNOSTIC-ORACLE]',1)
    assert '模块 2A' in safe and '模块 1B' in oracle and 'S8b Mutagenicity' in oracle
    (tmp_path/'REPORT.md').write_text(report+'\n')
    with pytest.raises(PermissionError):
        verify(tmp_path,assets,plan)


def test_blind_model_fit_and_reference_invariant_to_held_features(tmp_path, monkeypatch):
    assets,plan = make_fixture(tmp_path,monkeypatch)
    data = feature_roles(tmp_path,'full_gine')
    wl = wl_roles(tmp_path)
    moments = load(feature_path(tmp_path,'full_gine'))['roles']
    def fit():
        return blind_model('full_gine',data,wl,moments,assets.source['train'],assets.source['val'],plan)
    original, predictions = fit()
    for role in ('H0_H','H3_H'):
        for name in ('full','terms','mean','max','sum','logsumexp','q90','std','score'):
            data[role][name] = data[role][name]*20+10
        wl[role]['score'] = wl[role]['score']-50
    modified, changed = fit()
    from s8c_io import encode
    assert encode(original) == encode(modified)
    for key,value in predictions.items():
        if key.endswith('__reference'):
            np.testing.assert_array_equal(value,changed[key])
