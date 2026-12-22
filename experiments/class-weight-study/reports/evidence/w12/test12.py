"""Synthetic concurrency check on the unmodified dispatch function. No real inputs."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from threading import Barrier, Lock
from tempfile import TemporaryDirectory
import os, sys
sys.path.insert(0, 'experiments/class-weight-study/src')
import v20_pipeline as vp
from v20_config import code_sha256
assert os.environ['WORKERS'] == '12'
assert code_sha256() == 'd528d1bd35e4820c3a0a3b05115540f77adbb1dd83b225a01e53584e77073178'
with TemporaryDirectory() as folder:
    cfg = SimpleNamespace(root=Path(folder), units=['synthetic_edge', 'synthetic_node'])
    for source, width, total in [(True, 8, 8), (False, 12, 24)]:
        barrier, lock = Barrier(width, timeout=20), Lock()
        seen, done = [], set()
        def mock_worker(cmd, **kw):
            job = (cmd[3], int(cmd[4]), int(cmd[5]))
            with lock:
                seen.append(job)
            barrier.wait()
            with lock:
                done.update(vp.pred_path(cfg, *job, seed) for seed in vp.SEEDS)
            return SimpleNamespace(returncode=0)
        with patch.object(vp.subprocess, 'run', mock_worker), patch.object(vp, 'completed', done.__contains__):
            vp.dispatch20(cfg, source, [{'index':'synthetic'}])
        assert len(seen) == total and sorted(seen) == sorted(vp.jobs(cfg, source))
        assert len(done) == total * 3
        print(f'PASS synthetic dispatch source={source} simultaneous={width} jobs={total} unique_seeds={len(done)}')

