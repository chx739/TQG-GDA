"""Check process boundaries and score assembly without using any experiment input."""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import access, seal, decisions, deploy, analysis, folds

def test_no_labels_from_missing_or_fabricated_freeze(tmp_path,monkeypatch):
    manifest=tmp_path/'manifest.json'
    monkeypatch.setattr(seal,'MANIFEST',manifest)
    calls=[]
    monkeypatch.setattr(access,'_records',lambda *a:calls.append(a))
    for token in (None,'','x'*64):
        with pytest.raises(PermissionError): access.read_evaluation('node','P0',[1],token)
    manifest.write_text('{}')
    with pytest.raises((PermissionError,FileNotFoundError,ValueError)):
        access.read_evaluation('node','P0',[1],seal.sha(manifest))
    assert not calls

def test_cross_setting_oracle_and_source_masks(monkeypatch):
    monkeypatch.setattr(access,'archive',lambda:({'A':{'mutagenicity_node/t0':[1,2,3,4,5]}},
        {'roles':{'fit':[2,3]}},{'node':{4},'edge':{1}}, {3,5}))
    assert access.permitted_oracle_ids('node','P0',[1,2,3,4,5])==[2]
    with pytest.raises(ValueError): access.permitted_oracle_ids('node','S3',[4])

def test_all_deployed_comparisons_and_cluster_duplicates(monkeypatch):
    h=list(range(1000,1040))
    A=list(range(100,180))
    c=list(range(30))
    rng=np.random.default_rng(134)
    y=(rng.normal(size=len(h))>0).astype(int)
    model=dict(scores={str(i):dict(s=rng.normal(),t=rng.normal(),size=int(i%10),w=rng.random()) for i in [*h,*A,*c]},
               roles={'targets':{'P0':{'A':A,'H':h}},'cal':c},cal_labels={str(i):int(i%2) for i in c})
    monkeypatch.setattr(decisions,'archive',lambda:({'A':{'mutagenicity_node/t0':A},'H':{'mutagenicity_node/t0':h}},
                                                     {'roles':{}},None,None))
    selected=folds.joint_reference({'synthetic':A},'fixture')
    monkeypatch.setattr(folds,'reference_ids',lambda salt:selected)
    monkeypatch.setitem(decisions.PLAN['selection'],'bootstrap',30)
    d=decisions.make_decision(model,'node',3405,'B','P0')
    o={'selected_lambda':0.5}
    p=deploy.deployed(d,o)
    assert len(p['methods'])==11
    for item in p['methods'].values():
        assert sum(item['equal'])==p['k']
    summary=analysis.clustered_intervals({('node','P0',s):(y,p) for s in (3405,3406)},reps=30)
    assert summary['unique_graphs']==len(h)
    assert summary['pooled']['gine']['equal_acc_delta']==[0,0]
    assert summary['paired']['oracle-mid']['pooled']['equal_acc_delta']==[0,0]
    for i in A:
        # Main fold role remains the same in an overlapping domain.
        assert (i in d['reference_ids'])==(i in decisions.reference_fold([i,9000],decisions.PLAN['reference']['primary'])[0])



def test_balanced_overlapping_folds():
    pools={'a':list(range(21)),'b':list(range(10,33)),'nested':list(range(3,14))}
    R=folds.joint_reference(pools,'one')
    for ids in pools.values(): assert len(R.intersection(ids))==len(ids)//2
    assert R == folds.joint_reference(dict(reversed(list(pools.items()))),'one')
