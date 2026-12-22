import os
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path("src").resolve()))
import v221_pipeline as p
from v221_role import restrict
gpu = p.gpu(0)
with tempfile.TemporaryDirectory(dir="/root/autodl-tmp") as td:
    root=Path(td)
    scratch=root/"scratch"
    scratch.mkdir()
    denied=root/"forbidden"
    denied.write_text("synthetic control")
    def compute():
        os.environ.update(CUDA_VISIBLE_DEVICES=gpu["uuid"],HOME=str(scratch),TMPDIR=str(scratch),XDG_CACHE_HOME=str(scratch))
        isolation=restrict([], [scratch], [denied],gpu,scratch)
        from v221_cost import stage,summary
        from v221_source import Inference,fit_source
        graphs=[dict(gid=i,node_ids=[2*i,2*i+1],nodes=[0,i%2],attr=None,edges=[[0,1]]) for i in range(8)]
        meta=dict(ledger_dir=scratch,run_id="synthetic",dataset="fixture",source=0,seed=3405,attempt_id="gpu-cost-smoke")
        with stage(meta,"job","cuda:0") as counts:
            weights,_=fit_source(graphs,[i%2 for i in range(8)],3405,p.PLAN["defaults"],{1},"cuda:0")
            engine=Inference(weights[1],"cuda:0")
            engine.features(graphs)
            z,_=engine.predict(graphs)
            counts.update(engine.forward_counts)
        info=summary(meta)["stages"]["job"]
        assert len(z)==8 and info["gpu_stream_ms"]>0 and info["completed"]==1 and info["failed"]==0
        assert info["counts"]["feature_batches"] and info["counts"]["prediction_batches"]
        print("synthetic confined GPU cost PASS", gpu, isolation, info,flush=True)
    p.schedule(compute,[()])
