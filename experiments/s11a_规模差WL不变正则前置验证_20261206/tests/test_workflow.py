from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest

import s11_assets
import s11_run
from fake_s11 import ToyAssets,toy_plan
from s10_seal import receipt
from s11_io import EXP,PLAN,blind_paths,load,publish,save,score_paths,source_key,units
from s11_run import outputs,score_one,source_phase,verify
from s11_seal import bind,blind_seal,diagnostic_seal


def test_authenticated_bytes_survive_concurrent_replacement(tmp_path,monkeypatch):
    path=tmp_path/'seal.json'
    payload=dict(approved=True)
    original=bind(path,payload,False)
    previous=Path.read_bytes
    def swap(p):
        data=previous(p)
        if p==path:
            p.write_bytes(b'fake')
        return data
    monkeypatch.setattr(Path,'read_bytes',swap)
    assert bind(path,payload,True)==original
    with pytest.raises(PermissionError):
        bind(path,payload,True)


def test_cli_bootstraps_upstream_imports(tmp_path,monkeypatch):
    monkeypatch.delenv('PYTHONPATH',raising=False)
    done=subprocess.run(['bash',str(EXP/'run.sh'),'--help'],cwd=tmp_path,text=True,capture_output=True)
    assert done.returncode==0,done.stdout+done.stderr
    assert '--blind-sha256' in done.stdout


def test_four_worker_source_phase_shares_two_models(tmp_path):
    plan=toy_plan(load(PLAN))
    plan['mutagenicity']['cases']=['P0','P2','P3']
    source_phase(tmp_path,ToyAssets(tmp_path,plan),plan,4)
    assert len(list((tmp_path/'results/source').glob('*.json')))==2
    assert len(list((tmp_path/'results/blind').glob('*.npz')))==4


def test_two_datasets_end_to_end_with_real_gate_code(tmp_path,monkeypatch,capsys):
    plan=toy_plan(load(PLAN))
    plan['mutagenicity']['cases']=['P0','P2','P3']
    save(tmp_path/'configs/plan.json',plan)
    for key in ('README.md','EXPERIMENT_DESIGN.md','run.sh','.gitignore'):
        (tmp_path/key).write_text('synthetic\n')
    save(tmp_path/'unit_tests.log',receipt(tmp_path,1,'1 passed\n'))
    a=ToyAssets(tmp_path,plan)
    opened=[]
    def mut(ids,allowed,meta):
        assert ids==a.hids and set(ids)==allowed and meta=='toy'
        opened.append('mut')
        return dict(zip(ids,a.truth))
    def mol(archive):
        assert archive is a.upstream.base.mol
        opened.append('mol')
        return {'H3_H':a.truth}
    monkeypatch.setattr(s11_assets,'_records',mut)
    monkeypatch.setattr(s11_assets,'_read_mol_labels',mol)
    reader=lambda token:s11_assets.Assets.label_inputs(a,tmp_path,plan,token)
    with pytest.raises(PermissionError):
        reader('invalid')
    fitted=[]
    real=s11_run.train_one
    def train_once(folder,plan,old,key,*args):
        fitted.append(key)
        return real(folder,plan,old,key,*args)
    monkeypatch.setattr(s11_run,'train_one',train_once)
    source_phase(tmp_path,a,plan,1)
    assert fitted==list(dict.fromkeys(source_key(u) for u in units(plan)))
    assert len(fitted)==2 and opened==[]
    token=blind_seal(tmp_path,plan,a)
    print('BLIND FREEZE',token)
    assert 'BLIND FREEZE '+token in capsys.readouterr().out
    path=tmp_path/'blind_manifest.json'
    original=path.read_bytes()
    j,n=blind_paths(tmp_path,units(plan)[0])
    data=n.read_bytes()
    n.write_bytes(data+b'changed')
    with pytest.raises(PermissionError):
        reader(token)
    path.unlink()
    assert blind_seal(tmp_path,plan,a)!=token
    monkeypatch.setattr(s11_run,'test',lambda folder:None)
    with pytest.raises(PermissionError,match='original stdout'):
        s11_run.run(tmp_path,a,plan,1)
    with pytest.raises(PermissionError,match='original digest'):
        s11_run.run(tmp_path,a,plan,1,token)
    assert opened==[]
    n.write_bytes(data)
    path.write_bytes(original)
    truth,snapshot=reader(token)
    assert opened==['mol','mut','mut','mut']
    for u in units(plan):
        score_one(tmp_path,plan,u,truth[u.dataset,u.backbone,u.case],*snapshot[u.name])
    for filename,data in outputs(tmp_path,plan,token).items():
        publish(tmp_path/filename,data)
    diagnostic_seal(tmp_path,plan,token)
    assert verify(tmp_path,a,plan,token)['units']==4
    env={**os.environ,'PYTHONPATH':os.pathsep.join((str(EXP/'scripts'),str(EXP/'tests')))}
    code=('from pathlib import Path; import sys; from fake_s11 import ToyAssets; '
          'from s11_io import load; from s11_run import verify; p=Path(sys.argv[1]); cfg=load(p/"configs/plan.json"); '
          'assert verify(p,ToyAssets(p,cfg),cfg,sys.argv[2])["rescored"]')
    subprocess.run([sys.executable,'-B','-c',code,str(tmp_path),token],cwd=tmp_path,env=env,check=True)
    report=(tmp_path/'REPORT.md').read_text()
    assert report.index('P0 生杀标准')<report.index('源端机制与选参') and 'H3 Q5' in report
    assert '孤立点单位对角' in report and '将孤立点对角设为零' in report and 'λ=1、γ=0.5' in report
    paths=[score_paths(tmp_path,units(plan)[0])[0],*(tmp_path/f for f in
            ('results_summary.json','results_aggregate.json','REPORT.md','diagnostic_manifest.json'))]
    original={p:p.read_bytes() for p in paths}
    altered=load(paths[0])
    altered['pools']['all']['methods']['gine_raw']['auc']=.9999
    for p in paths:
        p.unlink()
    save(paths[0],altered)
    for filename,bytes_ in outputs(tmp_path,plan,token).items():
        publish(tmp_path/filename,bytes_)
    diagnostic_seal(tmp_path,plan,token)
    for grant in (None,token):
        with pytest.raises(PermissionError,match='independent scoring'):
            verify(tmp_path,a,plan,grant)
    for p,bytes_ in original.items():
        p.write_bytes(bytes_)
    (tmp_path/'REPORT.md').write_text(report+'\n')
    with pytest.raises(PermissionError):
        verify(tmp_path,a,plan)
