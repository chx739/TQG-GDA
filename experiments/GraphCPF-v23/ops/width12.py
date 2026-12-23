"""External concurrency control for an active R2 launch. No model imports."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import os, sys, signal, subprocess, time

D = Path.cwd()
entry = 'r2/experiments/GraphCPF-v23/src/dispatch.py'
sys.path.insert(0, str((D / entry).parent))
import dispatch as r


def schedule(ds, pin, workers, run, home, report=print):
    # One original serial worker per GPU. Its children keep running.
    n = len(workers)
    queues = [deque() for _ in workers]
    count = 0
    for job in r.combinations(ds):
        unit, s, seed = job
        root = home / unit / f'{s}-{seed}'
        try:
            root.mkdir()
        except FileExistsError:
            continue
        queues[count % n].append((job, -1))
        count += 1
    active = {}
    slots = [0] * n
    left = {}
    report('CLAIMED', count, [len(q) for q in queues])
    with ThreadPoolExecutor(max_workers=12*n) as pool:
        while active or any(queues):
            for i, q in enumerate(queues):
                cap = 12 - int(workers[i]())
                while q and slots[i] < cap:
                    job, t = q.popleft()
                    active[pool.submit(run, 'task', pin, *job, t, i)] = i, job, t
                    slots[i] += 1
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for f in done:
                f.result()
                i, job, t = active.pop(f)
                slots[i] -= 1
                unit, s, seed = job
                if t == -1:
                    left[job] = {j for j in range(4) if j != s}
                    queues[i].extend((job, j) for j in sorted(left[job]))
                else:
                    left[job].remove(t)
                    if not left[job]:
                        del left[job]
                        r.record(home / unit / f'{s}-{seed}' / 'complete',
                                 dict(gpu=i, unit=unit, source=s, seed=seed))
                        report('BUNDLE DONE', unit, s, seed, i)
    r.need(not left, 'not drained')


def cmd(pid):
    return Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')[:-1]


def state(pid):
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]


def identity_of(pid):
    # Field 22 (process start time, in clock ticks) is stable over its lifetime.
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19], cmd(pid)


def guarded_signal(pid, identity, sig):
    r.need(identity_of(pid) == identity, 'launcher identity')
    os.kill(pid, sig)


def check(pid, pin):
    ds = r.approve(pin)
    r.definitions()
    r.need(D == r.D and not (r.HOME/'blind').exists(), 'wrong phase')
    r.need(cmd(pid) == ['./py','-uBsP',entry,'launch',pin] and
           Path(f'/proc/{pid}/cwd').resolve() == D and state(pid) == 'S', 'launcher')
    devices = r.read(r.HOME/'devices.json')
    cards = r.cards()
    r.need([[c[k] for k in ('index','pci','uuid')] for c in cards] ==
           r.read(D/'approval.json')['devices'] and
           [c['uuid'] for c in cards] == [c['uuid'] for c in devices], 'devices')
    children = Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
    owners = {}
    for child in children:
        args = cmd(child)
        r.need(args[2:-1] == [str(r.HERE),'worker',pin], 'existing worker')
        owners[int(args[-1])] = int(child)
    r.need(sorted(owners) == list(range(len(cards))), 'existing pool')
    procs = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid',
                                     '--format=csv,noheader'], text=True)
    for line in procs.splitlines():
        p, uuid = line.split(', ')
        args = cmd(p)
        i = int(args[-1])
        r.need(args[2:5] == [str(r.HERE),'task',pin] and cards[i]['uuid'] == uuid and
               int(Path(f'/proc/{p}/stat').read_text().rsplit(')',1)[1].split()[1]) == owners[i],
               'foreign GPU work')
    r.need(all(int(c['used']) < 2500 for c in cards), 'unexpected load')
    print('PREFLIGHT WIDTH12', ds, pid, owners, procs, flush=True)
    return ds, owners


def main():
    mode, pid, pin, *rest = sys.argv[1:]
    pid = int(pid)
    identity = identity_of(pid)
    ds, owners = check(pid, pin)
    if mode == 'check':
        return
    ticket = D/'width12.json'
    r.need(mode == 'expand' and rest == [r.sha(ticket)] and
           ticket.stat().st_mode & 0o222 == 0, 'ticket')
    a = r.read(ticket)
    r.need(a['parent'] == pin and a['host'] == r.HOST and a['pid'] == pid and
           a['code'] == r.sha(Path(__file__)) and a['decision'] == 'PASS' and
           a['width'] == 12 and a['review'] and a['run'] == D.name, 'scope')
    (D/'logs/width12.started').touch(exist_ok=False)
    # Hold only the waiting launcher. Its original workers remain live and
    # still return their exit statuses to the original launch() before freeze.
    guarded_signal(pid, identity, signal.SIGSTOP)
    for _ in range(100):
        if state(pid) == 'T':
            break
        time.sleep(.02)
    r.need(state(pid) == 'T', 'launcher not held')
    workers = [lambda w=owners[i]: state(w) != 'Z' for i in range(len(owners))]
    schedule(ds, pin, workers, r.child, r.HOME)
    r.need(state(pid) == 'T', 'lost barrier')
    print('EXTRA DRAINED', flush=True)
    guarded_signal(pid, identity, signal.SIGCONT)


if __name__ == '__main__':
    main()
