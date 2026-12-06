from pathlib import Path
from types import SimpleNamespace
import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

import s10b_assets
import s10b_run
from fixture_assets import FakeAssets
from s10b_blind import assemble
from s10b_eval import metrics
from s10b_io import (EXP,PLAN,TORCH_PYTHON,key_for,load,methods,prediction,publish,read_npz,save,save_npz,source_receipt,
                      units)
from s10b_run import outputs,score_blind,verify
from s10b_seal import blind_manifest,bound,diagnostic_manifest,official_blind,receipt


def test_seal_digest_binds_exactly_the_checked_bytes(tmp_path,monkeypatch):
    p=tmp_path/'blind_manifest.json'
    payload=dict(registered=True)
    original=bound(p,payload,False)
    read_bytes=Path.read_bytes
    swap=b'{"replaced":true}\n'
    def replaced_after_read(path):
        result=read_bytes(path)
        if path==p:
            p.write_bytes(swap)
        return result
    monkeypatch.setattr(Path,'read_bytes',replaced_after_read)
    assert bound(p,payload,True)==original
    assert hashlib.sha256(read_bytes(p)).hexdigest()!=original
    with pytest.raises(PermissionError):
        bound(p,payload,True)


def test_scheduler_slots_and_cpu_fallback(tmp_path,monkeypatch):
    plan=load(PLAN)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES',raising=False)
    def missing(*args,**kwargs):
        raise FileNotFoundError
    monkeypatch.setattr(s10b_run.subprocess,'run',missing)
    assert s10b_run.visible_devices()==[]
    with pytest.raises(RuntimeError,match='Cannot determine'):
        s10b_run.available_slots(4)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-one, 3, 2, 5, 7')
    assert s10b_run.visible_devices()==['GPU-one','3','2','5']
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    assert s10b_run.visible_devices()==[]
    assert s10b_run.available_slots(4)==[None]*4
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','-1,0')
    assert s10b_run.visible_devices()==[]
    logs=[]
    monkeypatch.setattr(s10b_run,'invoke',lambda folder,stage,key,slot,lam:logs.append((slot,key,lam)))
    args=[(f'model-{i}',i) for i in range(9)]
    s10b_run.scheduled(tmp_path,'train',args,['GPU-one','3','2','5'])
    for i,slot in enumerate(['GPU-one','3','2','5']):
        assert [(k,l) for s,k,l in logs if s==slot]==args[i::4]
    assert len(units(plan))==34 and len(methods(plan))==25


def test_mol_metrics_reference_cut_and_degenerate_q5():
    u=next(u for u in units(load(PLAN)) if u.dataset=='mol')
    y=np.array([1,0,1,0])
    ids=np.arange(len(y))
    v=np.array([10,10,12,14])
    s=np.array([.5,.1,.2,.3])
    out=metrics(u,y,ids,v,s,s,s>0,.3,False,None)
    assert out['nll'] is None and out['brier'] is None and out['roc_auc']==.75
    assert out['same_v']==dict(auc=1.,pairs=1,positives=1,coverage=.25)
    assert out['near_v']['auc']==pytest.approx(2/3)
    allpos=metrics(u,y[:1],ids[:1],v[:1],s[:1],s[:1],s[:1]>0,.3,True,None)
    assert allpos['roc_auc'] is None and allpos['same_v']['auc'] is None


def test_synthetic_dual_dataset_through_production_h_gate(tmp_path,monkeypatch):
    plan=load(PLAN)
    plan['mutagenicity']=dict(splits=['node'],seeds=[3405],cases=['P3'])
    plan['molhiv']=dict(backbones=['full_gine'],cases=['H3'])
    plan['adapt'].update(epochs=[1,2],batch_size=8)
    for profile in plan['source_protocol'].values():
        profile.update(epochs=1,batch_size=4,lr=.001)
    save(tmp_path/'configs/plan.json',plan)
    for f in ('README.md','EXPERIMENT_DESIGN.md','.gitignore','run.sh'):
        (tmp_path/f).write_text('synthetic\n')
    save(tmp_path/'unit_tests.log',receipt(tmp_path,1,'1 passed\n'))
    env={**os.environ,'PYTHONPATH':os.pathsep.join((str(EXP/'scripts'),str(EXP/'tests'))),'CUDA_VISIBLE_DEVICES':''}
    assets=FakeAssets(tmp_path)
    mut,mol=units(plan)
    y=np.arange(15,dtype=np.int8)%2
    m_h=list(range(40,55))
    archive=SimpleNamespace(expected=lambda split,case,role:m_h,raw_label_meta=lambda:'mock')
    fake_mol=SimpleNamespace(roles={'H3_H':m_h})
    assets.frozen=SimpleNamespace(mut=SimpleNamespace(archive=archive),mol=fake_mol)
    read_calls=[]
    def mut_reader(ids,allow,meta):
        assert ids==m_h and allow==set(m_h) and meta=='mock'
        read_calls.append('mut')
        return dict(zip(ids,y,strict=True))
    def mol_reader(mol):
        assert mol is fake_mol
        read_calls.append('mol')
        return {'H3_H':y}
    monkeypatch.setattr(s10b_assets,'_records',mut_reader)
    monkeypatch.setattr(s10b_assets,'_read_mol_labels',mol_reader)
    read=lambda tok:s10b_assets.Assets.read_labels(assets,tmp_path,plan,tok)
    with pytest.raises(PermissionError):
        read('invalid')
    done=subprocess.run([TORCH_PYTHON,'-B',str(Path(__file__).with_name('fixture_engine.py')),str(tmp_path)],
                        cwd=tmp_path,env=env,text=True,capture_output=True)
    assert done.returncode==0,done.stdout+done.stderr
    worker=prediction(tmp_path,'mol-full_gine','all')
    initial=worker.read_bytes()
    worker_arrays=read_npz(worker)
    mark=key_for(mol,'worker_ids','H')
    worker_arrays[mark]=worker_arrays[mark][::-1]
    worker.unlink()
    save_npz(worker,worker_arrays)
    with pytest.raises(PermissionError,match='graph order'):
        assemble(tmp_path,assets,plan)
    worker.write_bytes(initial)
    trial=source_receipt(tmp_path,'mol-full_gine',1.)
    initial=trial.read_bytes()
    changed=load(trial)
    changed['cal_selection']+=.1
    trial.unlink()
    save(trial,changed)
    with pytest.raises(PermissionError,match='registered selection'):
        assemble(tmp_path,assets,plan)
    trial.write_bytes(initial)
    meta,arr=assemble(tmp_path,assets,plan)
    jp,npz=official_blind(tmp_path)
    save(jp,meta)
    save_npz(npz,arr)
    token=blind_manifest(tmp_path,plan,assets)
    path=tmp_path/'blind_manifest.json'
    original=path.read_bytes()
    good=npz.read_bytes()
    npz.write_bytes(good+b'broken')
    with pytest.raises(PermissionError):
        read(token)
    # A well-formed but stale/recomputed grant is rejected even when the
    # authorized compiled outputs are chemically identical.
    path.unlink()
    forged=blind_manifest(tmp_path,plan,assets)
    assert forged!=token
    monkeypatch.setattr(s10b_run,'test',lambda _:None)
    with pytest.raises(PermissionError,match='original stdout'):
        s10b_run.run(tmp_path,assets,plan,1,None)
    with pytest.raises(PermissionError,match='supplied original'):
        s10b_run.run(tmp_path,assets,plan,1,token)
    assert read_calls==[]
    npz.write_bytes(good)
    path.write_bytes(original)
    fake_mol.roles['H3_H']=m_h[::-1]
    with pytest.raises(PermissionError,match='scoring order'):
        read(token)
    assert read_calls==[]
    fake_mol.roles['H3_H']=m_h
    truth,snapshot=read(token)
    assert read_calls==['mol','mut']
    npz.write_bytes(b'Changed after label grant')
    scored=score_blind(plan,token,truth,snapshot)
    npz.write_bytes(good)
    assert len(scored['rows'])==2
    assert 'Q5' in scored['rows'][1]['scores']
    save(tmp_path/'results/scored.json',scored)
    for filename,content in outputs(scored,plan,token).items():
        publish(tmp_path/filename,content)
    diagnostic_manifest(tmp_path,token)
    assert verify(tmp_path,assets,plan,token)['units']==2
    code=('from pathlib import Path; import sys; from fixture_assets import FakeAssets; '
          'from s10b_run import verify; from s10b_io import load; '
          'p=Path(sys.argv[1]); assert verify(p,FakeAssets(p),load(p/"configs/plan.json"),sys.argv[2])["units"]==2')
    subprocess.run([sys.executable,'-B','-c',code,str(tmp_path),token],cwd=tmp_path,env=env,check=True)
    stored=[tmp_path/f for f in ('results/scored.json','results_summary.json','results_aggregate.json',
                                 'REPORT.md','diagnostic_manifest.json')]
    authenticated={p:p.read_bytes() for p in stored}
    scored['rows'][0]['scores']['all']['metrics']['gine_raw']['auc']=.1234
    for p in stored:
        p.unlink()
    save(stored[0],scored)
    for filename,content in outputs(scored,plan,token).items():
        publish(tmp_path/filename,content)
    diagnostic_manifest(tmp_path,token)
    with pytest.raises(PermissionError,match='Scoring does not reproduce'):
        verify(tmp_path,assets,plan,token)
    for p,b in authenticated.items():
        p.write_bytes(b)
    text=(tmp_path/'REPORT.md').read_text()
    assert '## Mutagenicity Track B' in text and '## ogbg-molhiv' in text and 'Q5' in text
    (tmp_path/'REPORT.md').write_text(text+'\n')
    with pytest.raises(PermissionError):
        verify(tmp_path,assets,plan)
