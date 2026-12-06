from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from s9_fixture import ToyAssets,init_labels
from s9_io import EXP,TORCH_PYTHON,encode,load,publish,save,units
from s9_predict import blind_unit
from s9_report import aggregate
from s9_run import fit_unit,load_unit,outputs,score_unit,verify
from s9_seal import blind_path,blind_seal,diagnostic_seal,test_receipt as proof_of_tests
import s9_run


def test_production_stage_dispatches_torch_work_out_of_base(monkeypatch,tmp_path):
    plan=load(EXP/'configs/plan.json')
    called=[]
    groups=[]
    monkeypatch.setattr(s9_run.subprocess,'run',lambda cmd,check:called.append(cmd))
    monkeypatch.setattr(s9_run,'_batch',lambda fn,commands,jobs,*args:groups.append((fn,commands,jobs)))
    s9_run.prepare(tmp_path,None,plan,4)
    assert called[0][0]==TORCH_PYTHON and called[0][-1]=='--prepare-raw'
    assert len(groups[0][1])==11 and all(cmd[0][0]==TORCH_PYTHON for cmd in groups[0][1])
    assert len(groups[1][1])==34 and groups[1][0] is s9_run.fit_unit


def test_dual_dataset_end_to_end_and_blind_intervention(tmp_path):
    init_labels(tmp_path)
    assets=ToyAssets(tmp_path)
    plan=deepcopy(load(EXP/'configs/plan.json'))
    plan['mutagenicity']=dict(splits=['node'],cases=['P3'],seeds=[3405])
    plan['molhiv']=dict(backbones=['strict_gine'],cases=['H0','H3'])
    plan['geometry']['min_j']=2
    plan['training'].update(epochs=4,patience=2,width=12,batch=8)
    plan['controls'].update(eta_shuffles=3,graph_shuffles=7)
    plan['cv']['rho']=[.01,.1]
    save(tmp_path/'configs/plan.json',plan)
    for file in ('README.md','EXPERIMENT_DESIGN.md','.gitignore','run.sh'):
        (tmp_path/file).write_text('synthetic\n')
    save(tmp_path/'unit_tests.log',proof_of_tests(tmp_path,1))
    roster=units(plan)
    with pytest.raises(PermissionError):
        assets.read_labels(tmp_path,plan,'invalid')
    # In Phase 1 the real readers would now fail even on the toy archives.
    for name in ('mut_labels.txt','mol_labels.csv.gz'):
        (tmp_path/name).rename(tmp_path/(name+'.absent'))
    subprocess.run([TORCH_PYTHON,'-B',str(Path(__file__).with_name('s9_fixture.py')),str(tmp_path),
                    assets.mol.raw_label_sha],check=True,cwd=tmp_path)
    for u in roster:
        fit_unit(tmp_path,assets,plan,u)
    token=blind_seal(tmp_path,plan,assets)
    a,source,x,h=load_unit(tmp_path,assets,roster[0])
    changed=replace(h,M0=h.M0+np.arange(h.M0.shape[1])[None,:])
    alt=blind_unit(roster[0],a,source,x,changed,plan)
    original=load(blind_path(tmp_path,roster[0]))
    for key in ('fit','em','em_base'):
        assert encode(alt['proofs'][key])==encode(original['proofs'][key])
    for name in ('mut_labels.txt','mol_labels.csv.gz'):
        (tmp_path/(name+'.absent')).rename(tmp_path/name)
    path=blind_path(tmp_path,roster[0])
    frozen=path.read_bytes()
    path.write_bytes(frozen+b'\n')
    with pytest.raises(PermissionError):
        assets.read_labels(tmp_path,plan,token)
    path.write_bytes(frozen)
    truth=assets.read_labels(tmp_path,plan,token)
    assert set(truth)=={(u.dataset,u.backbone,u.case) for u in roster}
    for u in roster:
        score_unit(tmp_path,assets,plan,u,truth[u.dataset,u.backbone,u.case])
    for file,value in outputs(tmp_path,plan,token).items():
        publish(tmp_path/file,value)
    diagnostic_seal(tmp_path,plan,token)
    assert verify(tmp_path,assets,plan)['units']==3
    result=load(tmp_path/'results_summary.json')
    for row in result['rows']:
        cv=row['diagnostic_oracle']
        assert cv['label']=='[DIAGNOSTIC-ORACLE]'
        assert len(cv['test_ids'])==5
        assert len({gid for ids in cv['test_ids'] for gid in ids})==12
        assert len(row['shuffles']['cela_v4_shuffled_eta']['draws'])==3
    row=deepcopy(result['rows'][0])
    row['diagnostic_oracle']['directions']['oracle_eta_fusion']['cos_eta']=None
    combined=aggregate({**result,'rows':[result['rows'][0],row]},plan)
    assert combined['scopes']['mut/P3']['directions']['oracle_eta_fusion']['cos_eta_defined']<=1
    assert combined['gates']['Gate 2a']['checks']['mut/P3']['cela_v4_struct']['passed'] is None
    mol=result['rows'][1]
    method='cela_v4_shuffled_eta'
    ref='fixed_fusion'
    pairs=load(tmp_path/'results_aggregate.json')['scopes']['mol/strict_gine/H0']
    expected=np.std([draw['pair_change'][ref]['net_credit'] for draw in mol['shuffles'][method]['draws']])
    assert pairs['pair_change_shuffle_sd'][method][ref]['net_credit']==pytest.approx(expected)
    text=(tmp_path/'REPORT.md').read_text()
    assert text.index('严格无标签适配')<text.index('## [DIAGNOSTIC-ORACLE]')<text.index('## 自动判决')
    env={**os.environ,'PYTHONPATH':os.pathsep.join((str(EXP/'scripts'),str(EXP/'tests')))}
    code=('from pathlib import Path; import sys; from s9_fixture import ToyAssets; from s9_run import verify; '
          'from s9_io import load; p=Path(sys.argv[1]); '
          'assert verify(p,ToyAssets(p),load(p/"configs/plan.json"))["units"]==3')
    subprocess.run([sys.executable,'-B','-c',code,str(tmp_path)],cwd=tmp_path,env=env,check=True)
    (tmp_path/'REPORT.md').write_text(text+'\n')
    with pytest.raises(PermissionError):
        verify(tmp_path,assets,plan)
