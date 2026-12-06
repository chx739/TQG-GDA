"""Compact algebra for component-identifiable tilting and label-shift EM."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import helmert
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp

from s9_io import save_npz


@dataclass(frozen=True)
class Compact:
    ids: np.ndarray
    sizes: np.ndarray
    context: np.ndarray
    k: np.ndarray
    j: np.ndarray
    supported: np.ndarray
    U_obs: np.ndarray
    M0: np.ndarray
    M1: np.ndarray
    zero: np.ndarray

    @property
    def graph(self):
        return np.repeat(np.arange(len(self.ids)),self.sizes)

    def save(self,path):
        save_npz(path,vars(self))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            return cls(**dict(data))


def basis(compact):
    J = compact.U_obs.shape[1]
    legal = np.isfinite(compact.U_obs)
    effective = compact.supported & (legal.sum(1)>=2)
    adjacent = [set() for _ in range(J)]
    for row in np.unique(legal[effective],axis=0):
        ix = np.flatnonzero(row).tolist()
        for node in ix:
            adjacent[node].update(ix)
    components = []
    remaining = set(range(J))
    while remaining:
        first = min(remaining)
        comp = {first}
        todo = [first]
        while todo:
            updates = adjacent[todo.pop()] - comp
            todo.extend(sorted(updates))
            comp.update(updates)
        remaining.difference_update(comp)
        components.append(sorted(comp))
    H = np.zeros((J,J-len(components)))
    start = 0
    for group in components:
        width = len(group)-1
        if width:
            H[np.ix_(group,np.arange(start,start+width))] = helmert(len(group),full=False).T
        start += width
    return components,H,effective


def _minimize(fun, zero, cfg):
    result = minimize(fun,zero,method='L-BFGS-B',jac=True,
                      options={k:cfg[k] for k in ('maxiter','ftol','gtol')})
    state = dict(converged=bool(result.success),status=int(result.status),nit=int(result.nit),
                 message=str(result.message),loss=float(result.fun),
                 grad_inf=float(np.max(np.abs(result.jac),initial=0.)))
    return result.x,state


@dataclass(frozen=True)
class Conditional:
    u: np.ndarray
    mass: np.ndarray
    observed: np.ndarray
    constant: float
    H: np.ndarray
    ridge: float

    def evaluate(self,zeta):
        eta = self.H @ zeta
        shifted = self.u+eta
        z = logsumexp(shifted,axis=1)
        p = np.exp(shifted-z[:,None])
        loss = self.mass@z-self.observed@eta-self.constant
        grad = self.H.T @ (self.mass@p-self.observed)
        return float(loss),grad,p

    def __call__(self,zeta):
        loss,grad,_ = self.evaluate(zeta)
        return loss+.5*self.ridge*(zeta@zeta), grad+self.ridge*zeta


def conditional(compact,H,effective,ridge):
    gids = compact.graph[effective]
    n = np.bincount(gids,minlength=len(compact.ids))
    weights = 1/(n[gids]*np.count_nonzero(n))
    # The same (graph, atom, k) has the same masked u even at different observed j.
    classes = np.column_stack((compact.context[effective],compact.k[effective]))
    _, first, group = np.unique(classes,axis=0,return_index=True,return_inverse=True)
    u = compact.U_obs[effective]
    j = compact.j[effective]
    mass = np.bincount(group,weights,minlength=len(first))
    observed = np.bincount(j,weights,minlength=u.shape[1])
    return Conditional(u[first],mass,observed,float(weights @ u[np.arange(len(j)),j]),H,ridge)


def fit_eta(compact,cfg):
    comps,H,effective = basis(compact)
    zeta = np.zeros(H.shape[1])
    diag = dict(effective_fraction=float(effective.mean()),effective_nodes=int(effective.sum()),
                effective_graphs=int(len(set(compact.graph[effective]))),in_support_fraction=float(compact.supported.mean()),
                fisher_min=None,fisher_max=None,fisher_condition=None,nll_drop=0.)
    state = dict(converged=True,nit=0,message='No identifiable comparison',status=0,loss=0.,grad_inf=0.)
    if H.shape[1]:
        obj = conditional(compact,H,effective,cfg['ridge'])
        base = obj.evaluate(zeta)[0]
        zeta,state = _minimize(obj,zeta,cfg)
        final,_,p = obj.evaluate(zeta)
        fisher = np.diag(obj.mass@p)-p.T@(obj.mass[:,None]*p)
        eig = np.linalg.eigvalsh(H.T @ fisher @ H)
        positive = eig[eig>0]
        diag.update(fisher_min=float(positive.min()) if len(positive) else None,
                    fisher_max=float(eig.max()),fisher_condition=float(eig.max()/positive.min()) if len(positive) else None,
                    nll_start=base,nll_end=final,nll_drop=base-final)
    eta = H @ zeta
    return dict(eta=eta,zeta=zeta,H=H,components=comps,theta_norm=float(np.linalg.norm(eta)),
                optimizer=state,**diag)


@dataclass(frozen=True)
class Block:
    cols: np.ndarray
    graphs: np.ndarray
    weights: np.ndarray
    lp0: np.ndarray
    lp1: np.ndarray


@dataclass(frozen=True)
class Partition:
    """Exact collapse of repeated graph/atom/component rows in compact caches."""
    blocks: list
    n: int
    J: int

    @classmethod
    def from_compact(cls,compact,components):
        graph = compact.graph
        support = compact.supported
        blocks = []
        for cols in components:
            if len(cols)<2:
                continue
            selected = np.flatnonzero(support & np.isin(compact.j,cols))
            if not len(selected):
                continue
            _,first,counts = np.unique(compact.context[selected],return_index=True,return_counts=True)
            row = selected[first]
            gi = graph[row]
            a,b = (x[np.ix_(row,cols)] for x in (compact.M0,compact.M1))
            lp0,lp1 = (m-logsumexp(m,axis=1)[:,None] for m in (a,b))
            blocks.append(Block(np.asarray(cols),gi,counts/compact.sizes[gi],lp0,lp1))
        return cls(blocks,len(compact.ids),compact.U_obs.shape[1])

    def subset(self,index):
        mapping = np.full(self.n,-1,dtype=np.int64)
        mapping[index] = np.arange(len(index))
        blocks = []
        for row in self.blocks:
            idx = mapping[row.graphs]
            take = idx>=0
            if take.any():
                blocks.append(Block(row.cols,idx[take],row.weights[take],row.lp0[take],row.lp1[take]))
        return Partition(blocks,len(index),self.J)

    def evaluate(self,eta, *, cache=False):
        out = np.zeros(self.n)
        saved = []
        for b in self.blocks:
            eps = np.asarray(eta,dtype=np.float64)[b.cols]
            s0,s1 = b.lp0+eps,b.lp1+eps
            lz0,lz1 = logsumexp(s0,axis=1),logsumexp(s1,axis=1)
            out += np.bincount(b.graphs,b.weights*(lz0-lz1),minlength=self.n)
            if cache:
                saved.append((np.exp(s0-lz0[:,None]),np.exp(s1-lz1[:,None])))
        return out,saved

    def gradient(self,saved,coefficients):
        grad = np.zeros(self.J)
        for b,(q0,q1) in zip(self.blocks,saved,strict=True):
            w = b.weights*np.asarray(coefficients)[b.graphs]
            grad[b.cols] = w@(q0-q1)
        return grad


def logistic(y,score):
    return np.logaddexp(0.,np.where(y==1,-score,score))


def fusion(g,w,g_ref,w_ref):
    if not len(g_ref) or len(g_ref)!=len(w_ref):
        raise ValueError('Both rank references must use the same nonempty roster')
    def ranks(values,reference):
        ref=np.sort(reference)
        return np.searchsorted(ref,values,side='left')+np.searchsorted(ref,values,side='right')
    return (ranks(g,g_ref)+ranks(w,w_ref))/(4*len(g_ref))


def platt(scores,y):
    mean,std=scores.mean(),scores.std()
    if std==0 or set(y)!={0,1}:
        raise ValueError('Undefined source Platt calibration')
    x=(scores-mean)/std
    def objective(params):
        score=params[0]*x+params[1]
        error=expit(score)-y
        return float(logistic(y,score).mean()),np.array([np.mean(error*x),np.mean(error)])
    result=minimize(objective,[1.,logit(y.mean())],method='L-BFGS-B',jac=True,
                    bounds=[(0.,None),(None,None)],options={'gtol':1e-10,'ftol':1e-15,'maxiter':1000})
    if not result.success or result.x[0]<=0.:
        raise ValueError('Nonpositive or unconverged source Platt slope')
    slope=float(result.x[0]/std)
    return slope,float(result.x[1]-slope*mean)


def oracle_objective(part,H,base,y,beta,rho,zeta):
    d, cache = part.evaluate(H@zeta,cache=True)
    score = base+beta*d
    coeff = (expit(score)-y)*beta/len(y)
    return float(logistic(y,score).mean()+.5*rho*(zeta@zeta)), H.T @ part.gradient(cache,coeff)+rho*zeta


def fit_oracle(part,H,base,y,beta,rho,cfg):
    if H.shape[1]==0 or beta==0.:
        return np.zeros(part.J),dict(converged=True,nit=0,message='No effective correction',status=0,
                                     loss=float(logistic(y,base).mean()),grad_inf=0.)
    args = (part,H,base,y,beta,rho)
    z,state = _minimize(lambda x: oracle_objective(*args,x),np.zeros(H.shape[1]),cfg)
    return H@z,state


def regularized_em(logits,pi_s,cfg):
    if not 0.<pi_s<1. or not len(logits) or not np.isfinite(logits).all():
        raise ValueError('Undefined source prior or adaptation logits')
    center = logit(pi_s)
    cap = np.log(cfg['odds_cap'])
    lo,hi = expit(center-cap),expit(center+cap)
    pi = pi_s
    status = False
    for step in range(1,cfg['maxiter']+1):
        q = expit(logits+logit(pi)-center)
        update = float(np.clip((q.mean()+cfg['kappa']*pi_s)/(1+cfg['kappa']),lo,hi))
        status = abs(update-pi)<cfg['tol']
        pi = update
        if status:
            break
    return dict(pi=pi,nu=float(np.clip(logit(pi)-center,-cap,cap)),iterations=step,
                converged=status,at_lower=bool(pi==lo),at_upper=bool(pi==hi))


def cosine(a,b):
    den = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(a@b/den,-1.,1.)) if den else None
