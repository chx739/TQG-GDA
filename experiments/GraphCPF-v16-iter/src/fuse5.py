"""Load only source-scoped, verified prediction evidence and call the anonymous rule."""
from inputs5 import *
from policy5 import policy
from scipy.special import expit,logit
from decision_opt import save
def run(sh,ds,s):
    src,out,y,read,c4=isolate('fuse5',sh,ds,s)
    cert=json.loads(checked(T/'seals/banks.json',(T/'seals/banks.sha256').read_text().split()[0]))
    c2name=f'../round2/seals/fusion_{ds}.json'
    c2=json.loads(checked(R4/c2name,c4['code'][c2name]))
    bank=unpack(f'train5/{src}/bank.npz',cert['inputs'],T)
    for t in range(4):
        if t==s:continue
        h=read(t)
        assert np.array_equal(bank['fold'],h['fold'])
        old=unpack(f'fuse4/{src}/{t}.npz',c4['vectors'],R4)
        proof=unpack(f'fuse4/{src}/{t}.proof.npz',c4['extra'],R4)
        features=unpack(f'gpu/{src}/{t}.npz',c2['extra'],B/'round2')
        zs=np.column_stack([proof['X'],bank['ring_oof'],bank['wl_oof']])
        zt=np.stack([logit(old['V3pre']),proof['signals_net'],
                     np.tile(proof['tree_matches'].mean(0),(5,1)),bank[f'ring{t}'][5:],bank[f'wl{t}'][5:]],axis=2)
        u=expit(h['b']+h['x'][:,0])
        d=0.
        for j in range(5):
            ix=h['fold']==j
            d+=ix.mean()*(u[ix&(y==1)].mean()-u[ix&(y==0)].mean())
        assert np.allclose(old['_separation'],d)
        rows,extra=policy(y,zs,zt,h['ss'],h['tt'],features['xs'],features['xt'],d,old['_q'][0],old['Guard'])
        for j,r in enumerate(rows):
            r.update({k:old[k][j] for k in ['Round4','V16','V3','Guard','V3pre']})
            r['Round3_NewMean']=old['NewMean'][j]
            assert abs(r['_g']-old['_g'][j])<1e-10
            if r['_g']==0:
                assert np.array_equal(r['Round5'],r['R5_AnchorClosed' if r['_large'] else 'R5_RawClosed'])
                assert (r['R5_AnchorClosed']>=.5).sum()==(r['Guard']>=.5).sum()
            else:assert np.array_equal(r['R5_AnchorClosed'],r['R5_RawClosed'])
            if r['_g']==1:assert abs(r['Round5'].mean()-r['_q'])<1.e-10
        save(out,t,rows)
        np.savez(out/f'{t}.proof.npz',**extra)
        print('completed',s,t,'gate',rows[0]['_g'],'weights',np.round(extra['adjusted'],4))
if __name__=='__main__':run(*sys.argv[1:3],int(sys.argv[3]))
