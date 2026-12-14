import sys,io,os,json,tempfile,traceback
import numpy as np
from pathlib import Path
import run0 as r
from linear import features,fit,predict,obj
def test_lr():
    rng=np.random.default_rng(33)
    x=rng.normal(size=(32,7))
    x[:,-1]=1
    y=np.arange(32)%2
    a=rng.normal(size=7)
    value,gradient=obj(a,x,y)
    assert np.max(np.abs(gradient-[(obj(a+u*1e-5,x,y)[0]-obj(a-u*1e-5,x,y)[0])/2e-5 for u in np.eye(7)]))<1e-7
    q=mockdata(None,0,1,2)
    xx,scales=features(q)
    assert [k.shape[1] for k in xx]==[64,64,128,64,64,128,192,65,129,128,192,256]
    assert max(abs(np.mean(a*a)-np.mean(xx[0]**2)) for a in xx)<1e-12
    state=fit(q,np.arange(12)%2)
    assert np.array_equal(predict(q,state)[0], q['r0'])
    assert np.array_equal(xx[10][:,64:128],xx[1])
    assert np.array_equal(xx[10][:,128:],xx[9][:,64:])
    q['mean']*=7
    assert features(q,state['scales'])[1]==scales
def mockdata(ds,s,i,t):
    rng=np.random.default_rng(100*s+10*i+t)
    return dict(ids=np.arange(t*12,t*12+12),mean=rng.normal(size=(12,64)),std=rng.random((12,64)),maximum=rng.normal(size=(12,64)),c0=rng.normal(size=(12,64)),n=np.arange(1,13),r0=rng.normal(size=12))
def test_e2e(tmp_path,monkeypatch):
    import torch,assets
    torch.set_num_threads(1)
    d=tmp_path
    raw=d/'synthetic'
    raw.write_bytes(b'0\n1\n'*24)
    ids=[list(range(j*12,j*12+12)) for j in range(4)]
    def make(name,b=b'x'):
        r.write(d/name,b)
        return d/name
    shards=[make('sh'+str(j),r.enc(dict(ids=v,labels=[0,1]*6))) for j,v in enumerate(ids)]
    shas=list(map(r.digest,shards))
    w=[make('w'+str(s)) for s in range(4)]
    g=[make('g'+str(s)) for s in range(4)]
    monkeypatch.setattr(r,'setup',lambda ds:(ids,shards,shas,raw))
    monkeypatch.setattr(assets,'paths',lambda ds,s:([w[s]],g))
    monkeypatch.setattr(assets,'extract',mockdata)
    h=r.snapshot()
    def invoke(stage,j,x='',tamper=False):
        pid=os.fork()
        if pid==0:
            try:
                r.role(stage,'NCI1',d,j,x,h)
            except AssertionError:
                os._exit(3)
            except BaseException:
                traceback.print_exc()
                os._exit(2)
            os._exit(0)
        assert os.waitstatus_to_exitcode(os.waitpid(pid,0)[1])==(3 if tamper else 0)
    ready={'assets':'synthetic','source':[],'blind':[]}
    for s in range(4):
        invoke('source',s)
        ready['source'].append(r.digest(d/f'source{s}/weights.json'))
    for s in range(4):
        invoke('blind',s,ready['source'][s])
        ready['blind'].append(r.digest(d/f'blind{s}/predictions.json'))
    invoke('freeze',0,r.enc(ready).decode())
    bh=r.digest(d/'freeze0/blind_manifest.json')
    invoke('score',0,bh)
    sh=r.digest(d/'score0/scores.json')
    invoke('verify',0,bh+':'+sh)
    assert json.loads((d/'verify0/receipt.json').read_bytes())['rescored']
    (d/'blind0/predictions.json').write_bytes(b'broken')
    invoke('score',1,bh,True)
