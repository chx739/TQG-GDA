"""Source-projected edge-WL geometry and strictly convex source readouts."""
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, diags, eye

from s10_linear import Scaler, logistic_head, select_ridge


def graph_colors(graph, depth, vocabularies):
    atoms, edges, bonds = graph
    adj = [[] for _ in atoms]
    for (i,j), b in zip(edges,bonds,strict=True):
        adj[i].append((j,int(b)))
        adj[j].append((i,int(b)))
    labels = list(map(int, atoms))
    features = []
    for t in range(depth+1):
        vocab = vocabularies[t]
        labels = [vocab.setdefault(key,len(vocab)) for key in labels]
        features.append(Counter(labels))
        if t < depth:
            labels = [(labels[i],tuple(sorted((b,labels[j]) for j,b in neighbors))) for i,neighbors in enumerate(adj)]
    return features


def feature_counts(graphs, depth):
    vocab = [{} for _ in range(depth+1)]
    rows = {gid:graph_colors(graph,depth,vocab) for gid,graph in graphs}
    return rows


def wl_features(rows, s, a, depth):
    selected = {}
    for gid in s:
        for t,bucket in enumerate(rows[gid]):
            for color in bucket:
                selected.setdefault((t,color),len(selected))
    data, indices, ptr = [],[],[0]
    for gid in np.r_[s,a]:
        fv = [(selected[t,k],v) for t,colors in enumerate(rows[gid]) for k,v in colors.items()
              if (t,k) in selected]
        norm = np.sqrt(sum(v*v for _,v in fv))
        if norm:
            indices.extend(k for k,_ in fv)
            data.extend(v/norm for _,v in fv)
        ptr.append(len(data))
    mat = csr_matrix((data,indices,ptr),shape=(len(s)+len(a),len(selected)),dtype=float)
    return mat[:len(s)],mat[len(s):]


def depth_coverage(rows, source, target, depth):
    vocab={k for gid in source for k in rows[gid][depth]}
    mass,seen,energy,retained=0,0,0,0
    for gid in target:
        for k,n in rows[gid][depth].items():
            mass+=n
            energy+=n*n
            if k in vocab:
                seen+=n
                retained+=n*n
    return dict(token_mass=seen/mass if mass else None,l2_energy=retained/energy if energy else None)


def neighbors(phi, ids, k, block=192):
    n = len(ids)
    k = min(k,n-1)
    if k <= 0:
        return csr_matrix((n,n),dtype=float)
    order = np.argsort(ids,kind='stable')
    phi = phi[order]
    rows, cols, values = [],[],[]
    for start in range(0,n,block):
        stop = min(n,start+block)
        sim = (phi[start:stop] @ phi.T).toarray()
        ii = np.arange(stop-start)
        sim[ii, start+ii] = -np.inf
        # Threshold first, then break an exact boundary tie by increasing graph ID.
        cut = np.partition(sim,n-k,axis=1)[:,n-k]
        for loc,(row, boundary) in enumerate(zip(sim,cut,strict=True)):
            if boundary <= 0:
                ix = np.flatnonzero(row > 0)
            else:
                above, tied = np.flatnonzero(row > boundary), np.flatnonzero(row == boundary)
                ix = np.r_[above,tied[:k-len(above)]]
            rows.extend(np.full(len(ix),order[start+loc]))
            cols.extend(order[ix])
            values.extend(row[ix])
    w = csr_matrix((values,(rows,cols)),shape=(n,n))
    return w.maximum(w.T)


def laplacian(w):
    degree = np.asarray(w.sum(axis=1)).ravel()
    scales = np.divide(1., np.sqrt(degree),where=degree>0,out=np.zeros_like(degree))
    return eye(len(degree),format='csr') - diags(scales) @ w @ diags(scales)


def psd(m):
    value, axes = np.linalg.eigh((m+m.T)/2)
    return (axes * np.maximum(value,0.)) @ axes.T


def operator(z,w):
    # A normalized graph Laplacian need not kill a constant Euclidean column
    # on an irregular graph. Center the input in this pool before the penalty.
    c = z - z.mean(0)
    return psd(c.T @ (laplacian(w) @ c) / len(z))


def covariance(z):
    c = z-z.mean(0)
    return c.T @ c / len(z)


def scale_operator(op, lam, floor):
    return op * (lam / max(float(np.trace(op)/len(op)),floor))


def fit(roles,y,y_cal,half,geometry,cfg):
    s,c,a,h = roles
    if cfg['operator']!='pool_centered_normalized':
        raise ValueError('Unregistered Laplacian operator')
    scaler = Scaler.fit(s.mean_max)
    zs,zc,za,zh = [scaler(r.mean_max) for r in roles]
    rho, base = select_ridge(zs,y,zc,y_cal,cfg['rho'])
    sx,ax = wl_features(geometry,s.ids,a.ids,cfg['wl_depth'])
    sw = neighbors(sx,s.ids,cfg['k'])
    aw = neighbors(ax,a.ids,cfg['k'])
    ds, da = operator(zs,sw),operator(za,aw)
    # Fit two independent kNN graphs, not an induced subgraph of the full A.
    d_halves = [operator(za[ix],neighbors(ax[ix],a.ids[ix],cfg['k'])) for ix in half]
    cov = psd(covariance(za)-covariance(zs))
    cov_half = [psd(covariance(za[ix])-covariance(zs)) for ix in half]
    out = {}
    def head(op, lam):
        return logistic_head(zs,y,rho,scale_operator(op,lam,cfg['trace_floor']))
    for lam in cfg['lambda']:
        out[f'target_wl_laplacian/{lam:g}'] = (head(da,lam),head(ds,lam),
                                               [head(m,lam) for m in d_halves])
    primary = cfg['primary']
    out['excess_covariance'] = (head(cov,primary), base,[head(m,primary) for m in cov_half])
    diag = dict(rho=rho, primary=primary, operator=cfg['operator'], dimensions=zs.shape[1],
                target_edges=int(aw.nnz//2),source_edges=int(sw.nnz//2),
                projected_target_coverage=float(np.mean(ax.getnnz(axis=1)>0)),
                depth2_coverage=depth_coverage(geometry,s.ids,a.ids,cfg['wl_depth']),
                trace_source=float(np.trace(ds)),trace_target=float(np.trace(da)),trace_cov=float(np.trace(cov)))
    return (zs,zc,za,zh),out,diag
