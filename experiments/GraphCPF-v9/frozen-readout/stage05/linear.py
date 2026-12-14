import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
# R13 through R19. h = Sum/sqrt(n) = Mean*sqrt(n), d = population Std.
ARMS=('hx','mh','mhx','hd','hc','hxc','mhxc')
def features(row,scales=None):
    n=np.asarray(row['n'],float).reshape(-1,1)
    m=np.asarray(row['mean'],float)
    assert m.shape==(len(n),64) and n.min()>=1
    b=dict(m=m,x=row['maximum'],s=m*n,h=m*np.sqrt(n),d=row['std'],l=np.log(n),c=row['c0'])
    b={k:np.asarray(v,float) for k,v in b.items()}
    assert all(v.shape==(len(m),1 if k=="l" else 64) and np.isfinite(v).all() for k,v in b.items())
    if scales is None:
        rms={k:max(1e-6,float(np.sqrt(np.mean(v*v)))) for k,v in b.items()}
        scales={k:rms['m']/r for k,r in rms.items()}
    return [np.column_stack([b[k]*scales[k] for k in a]) for a in ARMS],scales

def obj(theta,X,y):
    u=X@theta
    w=theta.copy()
    w[-1]=0
    return np.logaddexp(0,np.where(y==1,-u,u)).sum()+.5*w@theta,X.T@(expit(u)-y)+w

def fit(row,y):
    assert set(y)=={0,1}
    xs,scales=features(row)
    heads=[]
    for x in xs:
        X=np.column_stack([x,np.ones(len(x))])
        r=minimize(obj,np.zeros(X.shape[1]),args=(X,y),jac=True,method='L-BFGS-B',
                   options=dict(maxiter=1000,ftol=1e-12,gtol=1e-6))
        if not (r.success and r.nit<1000 and np.isfinite(r.x).all() and np.isfinite(r.jac).all() and np.isfinite(r.fun)):
            raise ArithmeticError((len(heads)+13,r.message,r.nit))
        heads.append(dict(w=r.x.tolist(),steps=r.nit,loss=float(r.fun),grad=float(np.abs(r.jac).max())))
    return dict(scales=scales,heads=heads)

def predict(row,state):
    xs,_=features(row,state['scales'])
    z=np.stack([x@a['w'][:-1]+a['w'][-1] for x,a in zip(xs,state['heads'],strict=True)])
    assert z.shape==(7,len(row['ids'])) and np.isfinite(z).all()
    return z
