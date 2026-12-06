from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from s10_blind import blind_unit
import s10_assets
from s10_eval import score_unit
from s10_io import EXP,PLAN,blind_files,encode,eval_file,load,node_file,publish,save,save_npz,units
from s10_run import outputs,verify
import s10_run
from s10_seal import blind_manifest,diagnostic_manifest,receipt
from s10_fixture import FakeAssets


def test_dual_dataset_blind_and_independent_verify(tmp_path,monkeypatch):
    plan=deepcopy(load(PLAN))
    plan['mutagenicity']=dict(splits=['node'],cases=['P3'],seeds=[3405])
    plan['molhiv']=dict(backbones=['full_gine'],cases=['H3'])
    plan['laplacian'].update(k=4,rho=[.01],**{'lambda':[1.]})
    plan['bridge'].update(permutations=5,bootstrap=6)
    plan['node']['rho']=[.01]
    plan.update(pairs=90,bootstrap=8)
    save(tmp_path/'configs/plan.json',plan)
    for path in ('README.md','EXPERIMENT_DESIGN.md','.gitignore','run.sh'):
        (tmp_path/path).write_text('synthetic fixture\n')
    save(tmp_path/'unit_tests.log',receipt(tmp_path,1,'1 passed\n'))
    assets=FakeAssets(tmp_path,plan)
    mut,mol = units(plan)
    read_calls = []
    label_arch = SimpleNamespace(expected=lambda split,case,role:assets.anchor(mut).h.ids.tolist(),
                                 raw_label_meta=lambda:'fixture-metadata')
    assets.base = SimpleNamespace(mut=SimpleNamespace(archive=label_arch),mol='fixture-mol')
    assets.verify_inputs = lambda: None

    def mut_read(ids,allowed,meta):
        assert set(ids)==allowed and meta=='fixture-metadata'
        assert (tmp_path/'labels.grant').is_file()
        read_calls.append('mut')
        return dict(zip(ids,assets.y(mut),strict=True))

    def mol_read(arc):
        assert arc=='fixture-mol' and (tmp_path/'labels.grant').is_file()
        read_calls.append('mol')
        return {'H3_H':assets.y(mol)}

    monkeypatch.setattr(s10_assets,'_records',mut_read)
    monkeypatch.setattr(s10_assets,'_read_mol_labels',mol_read)
    read = lambda token: s10_assets.Assets.read_labels(assets,tmp_path,plan,token)
    with pytest.raises(PermissionError):
        read('invalid')
    objects = {}
    for u in units(plan):
        d=assets.data(u)
        n=assets.node(u,d)
        g=assets.geometry(d)
        info,arr=blind_unit(u,d,g,n,plan)
        h=d.roles[-1]
        # Changes propagate to blind H predictions only. Hold A diagnostics
        # and carrier fitting fixed even when all H pooling coordinates change.
        perturbed=replace(d,roles=(*d.roles[:-1],replace(h,mean=h.mean+5.,maximum=h.maximum-.2,
                           q90=-h.q90,mean_max=h.mean_max*3,counts=h.counts[:,::-1])))
        changed,shift=blind_unit(u,perturbed,g,n,plan)
        assert encode(changed['carrier'])==encode(info['carrier'])
        for family,views in info['notes'].items():
            for name,v in views.items():
                assert encode({k:s for k,s in v.items() if k!='h_spearman'})==encode(
                    {k:s for k,s in changed['notes'][family][name].items() if k!='h_spearman'})
        assert any(not np.array_equal(arr[k],shift[k]) for k in arr if k.endswith('__H'))
        for k in arr:
            if k.endswith('__A'):
                assert np.array_equal(arr[k],shift[k])
        jp,npz=blind_files(tmp_path,u)
        save(jp,info)
        save_npz(npz,arr)
        save_npz(node_file(tmp_path,u),n)
        objects[u.name]=(info,arr)
    token=blind_manifest(tmp_path,plan,assets)
    assert not read_calls
    (tmp_path/'labels.grant').touch()
    path=blind_files(tmp_path,units(plan)[0])[0]
    original=path.read_bytes()
    path.write_bytes(original+b'\n')
    with pytest.raises(PermissionError):
        read(token)
    assert not read_calls
    path.write_bytes(original)
    # Rewriting both the artifact and its local manifest cannot recreate the
    # external Phase 1 freeze grant captured by the running process.
    seal=tmp_path/'blind_manifest.json'
    original_seal=seal.read_bytes()
    seal.unlink()
    path.write_bytes(original+b'\n')
    assert blind_manifest(tmp_path,plan,assets)!=token
    monkeypatch.setattr(s10_run,'test',lambda _:None)
    with pytest.raises(PermissionError,match='original stdout'):
        s10_run.run(tmp_path,assets,plan,1)
    with pytest.raises(PermissionError,match='supplied grant'):
        s10_run.run(tmp_path,assets,plan,1,token)
    assert not read_calls
    path.write_bytes(original)
    seal.write_bytes(original_seal)
    labels=read(token)
    assert read_calls==['mut','mol']
    for u in units(plan):
        m,arr=objects[u.name]
        truth=labels[u.dataset,u.backbone,u.case]
        scored=score_unit(u,m,arr,truth,plan)
        cv=scored['diagnostic_oracle']
        assert len(cv['test_ids'])==5
        assert len(np.unique(np.concatenate(cv['test_ids'])))==len(truth)
        assert 'oracle_source_reweight' in cv['methods']
        if u.dataset=='mol':
            assert len(scored['scores'])==2
        save(eval_file(tmp_path,u),scored)
    for name,content in outputs(tmp_path,plan,token).items():
        publish(tmp_path/name,content)
    diagnostic_manifest(tmp_path,plan,token)
    assert verify(tmp_path,assets,plan)['units']==2
    report=(tmp_path/'REPORT.md').read_text()
    assert report.index('## 无标签预检')<report.index('## 盲预测统一评分')<report.index('## [DIAGNOSTIC-ORACLE]')
    env={**os.environ,'PYTHONPATH':os.pathsep.join((str(EXP/'scripts'),str(EXP/'tests')))}
    code=('from pathlib import Path; import sys; from s10_io import load; from s10_fixture import FakeAssets; '
          'from s10_run import verify; p=Path(sys.argv[1]); cfg=load(p/"configs/plan.json"); '
          'assert verify(p,FakeAssets(p,cfg),cfg)["units"]==2')
    subprocess.run([sys.executable,'-B','-c',code,str(tmp_path)],cwd=tmp_path,env=env,check=True)
    (tmp_path/'REPORT.md').write_text(report+'\n')
    with pytest.raises(PermissionError):
        verify(tmp_path,assets,plan)
