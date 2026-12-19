"""No scoring. Test sealed training evidence and solver tolerances per source under Landlock."""
from inputs5 import *
from checkviews5 import kernel_features,verify_fits
sh,ds,arg=sys.argv[1:];s=int(arg)
src=Path(sh)/ds/arg;out=T/'preflight5'/src
label=ROOT[sh]/ds/f'private{s}/labels.npy'
allow=[label,T/'train5'/src,T/'prep'/ds,T/'fuse5'/src,R4/'fuse4'/src,*shards(sh,ds)]
restrict_self(allow,[out],denied(sh,ds,s),f'preflight5 {sh} {ds} {s}')
y=np.load(label)
bank=dict(np.load(T/'train5'/src/'bank.npz'))
feats=dict(np.load(T/'prep'/ds/'features.npz'))
print(verify_fits(bank,kernel_features(feats),[np.load(v) for v in shards(sh,ds)],s,y))
from scipy.special import expit
for t in range(4):
    if t==s:continue
    p=dict(np.load(T/'fuse5'/src/f'{t}.proof.npz'))
    X=np.column_stack([np.load(R4/'fuse4'/src/f'{t}.proof.npz')['X'],bank['ring_oof'],bank['wl_oof']])
    a,b=p['parameters'].T
    Z=X*a+b;w=p['weights']
    r=expit(Z)-y[:,None]
    grad=np.array([(r*X).mean(0)+.002*(a-1),r.mean(0)+.002*b])
    err=np.max(abs(np.clip(p['parameters']-grad.T,[.03,-4],[4,4])-p['parameters']))
    gw=Z.T@(expit(Z@w)-y)/len(y)+.008*w
    print(s,t,'residual',err,gw@w-gw.min())
    assert err<1.e-5 and gw@w-gw.min()<1.e-6
