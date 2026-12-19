"""Label-free structural preprocessing. Atom and bond codes follow the TU readme."""
import numpy as np
from pathlib import Path
import sys
from inputs5 import T,rawfiles,all_denied,restrict_self,sha,json
D=sys.argv[1]
out=T/'prep'/D
out.mkdir(exist_ok=True)
allow=rawfiles(D)
restrict_self(allow,[out],all_denied(),'chem5 '+D)
base=Path("/root/autodl-tmp/datasets")/D
def read(key):return np.loadtxt(base/f"{D}_{key}.txt",dtype=int,delimiter=",")
lab=read('node_labels')
g=read('graph_indicator')-1
a,b=read('A').T-1
typed=(base/f"{D}_edge_labels.txt").exists()
e=read("edge_labels")+1 if typed else np.ones(len(a),int)
assert (g[a]==g[b]).all()
adj=[{} for _ in lab]
for s,t,k in zip(a.tolist(),b.tolist(),e.tolist()):
    assert s!=t and t not in adj[s]
    adj[s][t]=k
assert all(adj[t][s]==k for s,row in enumerate(adj) for t,k in row.items())
ring=np.zeros((len(lab),6),int)
def dfs(path,bonds):
    root=path[0]
    row=adj[path[-1]]
    if len(path)>=3 and root in row and path[1]<path[-1]:
        ring[path,len(path)-3]+=1
        orders=bonds+[row[root]]
        if len(path)==6 and orders in ([1,2]*3,[2,1]*3):
            ring[path,4]+=1
        if len(path)==5 and orders.count(2)==2 and all(orders[j]!=2 or orders[j-1]!=2 for j in range(5)) and any(lab[v] in (1,4,7) for v in path):
            ring[path,5]+=1
    if len(path)<6:
        for v,k in row.items():
            if v>root and v not in path and len(adj[v])>=2:dfs(path+[v],bonds+[k])
for s,row in enumerate(adj):
    if len(row)>=2:dfs([s],[])
arom=ring[:,4:].sum(1)>0
flags=np.zeros((len(lab),8),int)
for i,row in enumerate(adj):
    around=[lab[v] for v in row]
    flags[i]=[lab[i]==4 and around.count(1)>=2,
              lab[i]==4 and any(lab[v]==0 and arom[v] for v in row),
              lab[i]==1 and ring[i,0] and around.count(0)>=2,
              ring[i,4:].sum()>1,
              lab[i]==4 and any(lab[v]==4 and k==2 for v,k in row.items()),
              lab[i] in (2,5,6,9) and any(arom[v] for v in row),
              lab[i]==0 and any(lab[v]==1 and k==2 for v,k in row.items()),
              lab[i]==4 and arom[i]]
features=np.c_[ring>0,ring[:,:4].sum(1)>1,flags].astype('f')
# No element dictionary for untyped graphs. Use topology, without assuming chemical meanings.
if not typed:
    deg=np.array([len(row) for row in adj])
    same=np.bincount(b,weights=(lab[a]==lab[b]),minlength=len(lab))/deg.clip(1)
    mean_deg=np.bincount(b,weights=deg[a],minlength=len(lab))/deg.clip(1)
    neighbor_ring=np.bincount(b,weights=ring[a,:4].sum(1)>0,minlength=len(lab))/deg.clip(1)
    local=np.c_[np.log1p(ring[:,:4]),same,np.log1p(mean_deg),neighbor_ring,2*ring[:,0]/(deg*(deg-1)).clip(1)]
    features=np.c_[features[:,:7],local].astype('f')
# Exact dictionary compression of sorted edge-colored WL tuples.
def color(seq):
    table={}
    return np.fromiter((table.setdefault(q,len(table)) for q in seq),dtype=np.int64)
cols=[lab]
for _ in range(3):
    old=cols[-1].tolist()
    cols.append(color((old[i],tuple(sorted((k,old[j]) for j,k in row.items()))) for i,row in enumerate(adj)))
ringcolor=color((int(x),tuple(r)) for x,r in zip(lab,features[:,:7]))
contfile=base/f'{D}_node_attributes.txt'
cont=np.empty((len(lab),0))
if contfile.exists():
    x=np.loadtxt(contfile,delimiter=',').reshape(len(lab),-1)
    cont=np.sign(x)*np.log1p(abs(x))/3.
assert np.isfinite(cont).all()
deg=np.bincount(b,minlength=len(g))
assert lab.min()>=0 and min(e)>=1
np.savez(out/'features.npz',features=features,colors=np.stack(cols+[ringcolor],axis=1),lab=lab,g=g,a=a,b=b,e=e,cont=cont,deg=deg)
meta=dict(raw={str(p):sha(p.read_bytes()) for p in allow},digest=sha((out/'features.npz').read_bytes()),typed=typed,continuous=cont.shape[1],graphs=int(g.max())+1,nodes=len(lab),edges=len(a),rings=(ring[:,:4].sum(0)//np.arange(3,7)).tolist(),wl=[len(np.unique(col)) for col in cols])
(out/'meta.json').write_text(json.dumps(meta,sort_keys=True,indent=2))
print(D,meta,flush=True)
