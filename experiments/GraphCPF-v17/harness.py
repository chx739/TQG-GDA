from check import *
cfg=(3,0,True)
gs=list(map(features,graphs(34,cfg)))
tt=list(map(features,graphs(25,cfg)))
y=np.arange(len(gs))%2
key=('PROTEINS',0)
db={}
bank=b.source_bank(key,gs,y,list(range(len(y))),cfg,'cpu',1,db.__setitem__)
import json
bank=json.loads(p.dump(bank))
base=list(b.deploy(key,gs,y,cfg,'cpu',bank,tt,1,db.__getitem__))
for i in GRID: GRID[i]['epochs']=1
res=list(adapt17.deploy(key,gs,y,cfg,'cpu',bank,tt,1,db.__getitem__))
for k,(j,pred,d) in enumerate(res):
    assert set(pred)==set(p.METHODS)
    assert all(np.allclose(pred[f],v,atol=0,rtol=0) for f,v in base[k][1].items())
    assert set(d['v17'])==set(GRID)
    for name,dd in d['v17'].items():
        p.validate_diagnostics(dd,bank,k,len(tt),dd['ranks'])
        for label,pre,post in [(dd,name+'_pre',name),(d,'v3_pre',m.STACK)]:
            pr=np.asarray(pred[pre+'/fixed']);po=np.asarray(pred[post+'/fixed'])
            dc=label['changes'][m.STACK]
            assert int(np.sum((pr>=.5)!=(po>=.5)))==dc['flips']
            expected=pr*np.exp(dc['delta'])/(1-pr+pr*np.exp(dc['delta']))
            assert np.allclose(expected,po,atol=2e-12,rtol=0)
    p.dump(d)
print('PASS synthetic V3+V17 deployment, OOF and final 6 members per model, all arms',len(GRID))
