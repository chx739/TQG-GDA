"""Remote synthetic queue, barrier and failure tests, no data access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import threading, sys, os, signal, subprocess, time
sys.path.insert(0, str(Path(__file__).resolve().parent))
from width12 import r, schedule, state, identity_of, guarded_signal

def test(n, alive, fail):
    with TemporaryDirectory(dir='work') as tmp:
        home = Path(tmp)
        ds = 'synthetic'
        for u in r.units(ds):
            (home/u).mkdir()
        jobs = r.combinations(ds)
        def path(j):
            u,s,se = j
            return home/u/f'{s}-{se}'
        for j in jobs[:n]:
            path(j).mkdir()
        lock = threading.Lock()
        pending = [0]*n
        high = [0]*n
        called = set()
        def run(mode,pin,u,s,se,t,i):
            j = (u,s,se)
            with lock:
                assert mode=='task' and pin=='test' and j in jobs[n:] and t!=s
                assert (j,t) not in called and (t==-1 or (j,-1) in called)
                assert not (path(j)/'complete').exists()
                pending[i]+=1
                high[i]=max(high[i],pending[i])
                assert pending[i] <= 12-int(alive)
            time.sleep(.006)
            if fail and j==jobs[n] and t>=0:
                raise RuntimeError('fixture')
            with lock:
                called.add((j,t))
                pending[i]-=1
        try:
            schedule(ds,'test',[lambda:alive]*n,run,home,lambda *a:None)
        except RuntimeError as e:
            assert fail and str(e)=='fixture' and not (path(jobs[n])/'complete').exists()
            print('FAIL CLOSED PASS',n)
            return
        assert not fail and called=={(j,t) for j in jobs[n:] for t in range(-1,4) if t!=j[1]}
        for i,j in enumerate(jobs[n:]):
            assert r.read(path(j)/'complete')==dict(gpu=i%n,unit=j[0],source=j[1],seed=j[2])
        assert all(not list(path(j).iterdir()) for j in jobs[:n])
        print('QUEUE PASS',n,alive,high,len(called))

for n in (1,2,4):
    test(n,True,False)
    test(n,False,False)
    test(n,True,True)
with subprocess.Popen(['sleep','10']) as p:
    try:
        time.sleep(.1)
        identity=identity_of(p.pid)
        guarded_signal(p.pid,identity,signal.SIGSTOP)
        time.sleep(.1)
        assert state(p.pid)=='T'
        guarded_signal(p.pid,identity,signal.SIGCONT)
        time.sleep(.1)
        assert state(p.pid)!='T'
        print('IDENTITY BARRIER PASS')
    finally:
        p.kill()
