import json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path("src").resolve()))
import v221_pipeline as pipe
from v221_role import restrict
out=Path(sys.argv[1])
card=pipe.gpu(1)
(out/"scratch").mkdir()
(out/"denied").write_text("synthetic")
def compute():
    scratch=out/"scratch"
    os.environ.update(HOME=str(scratch),TMPDIR=str(scratch),XDG_CACHE_HOME=str(scratch),CUDA_VISIBLE_DEVICES=card["uuid"])
    audit=restrict([], [scratch], [out/"denied"], card, scratch)
    import v221_run as run
    import v221_cost as cost
    import v221_evidence as ev
    import numpy as np
    def graphs(n,start):
        rng=np.random.default_rng(12+start)
        result=[]
        for j in range(n):
            k=5+j%4
            edges=[(x,x+1) for x in range(k-1)]
            if j%2: edges.append((0,k-1))
            result.append(dict(gid=start+j,node_ids=list(range(k)),nodes=rng.integers(0,5,k).tolist(),attr=rng.normal(size=k).tolist(),edges=edges))
        return result
    a,b=graphs(16,0),graphs(8,50)
    y=[i%2 for i in range(16)]
    seed=3405
    P=pipe.PLAN
    # Exercise a CV-enabled schema with synthetic graphs only.
    d=P["epoch_diagnostic"]["units"][0]
    meta=dict(run_id="synthetic",dataset=d,source=0,seed=seed,attempt_id="fit",ledger_dir=scratch)
    fits=run.fit(P,d,a,y,seed,"cuda:0",scratch,attempt=meta)["fits"]
    print("Synthetic fits complete",len(fits),flush=True)
    meta=dict(run_id="synthetic",dataset=d,source=0,target=1,seed=seed,attempt_id="adapt",ledger_dir=scratch)
    pred=run.predictions(P,a,y,b,seed,"cuda:0",scratch,fits,attempt=meta)
    gids=[g["gid"] for g in b]
    sel=fits[0]["selected"]
    pin=ev.write_block(scratch,d,0,1,seed,gids,pred,selected_epoch=sel)
    _,epoch,rows,vectors=ev._read(scratch,(d,0,1,seed),gids,pin)
    pairs=ev.expected_grid(P); core=ev.expected_core(P,d)
    ev._coverage(P,d,core,pairs,epoch,rows,vectors)
    assert len(rows)==9276 and len(pairs)==9264 and len(core)==12 and len(fits)==16
    print("SYNTHETIC FULL-GRID PASS",len(rows),len(vectors),"unique vectors",pin,audit,flush=True)
pipe.schedule(compute,[()])
