"""Snapshot, approval and process boundaries. No numerical imports in the dispatcher."""
import hashlib
import itertools
import json
import os
import socket
import subprocess
import sys
import traceback
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
STORAGE = Path("/root/autodl-tmp")
MODEL = "NVIDIA GeForce RTX 4080 SUPER"


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def encode(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(',', ':'),
                       default=lambda x: x.tolist())+'\n').encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def put(file, data):
    data = data if isinstance(data, bytes) else encode(data)
    with file.open('xb') as f:
        f.write(data)
    return digest(data)


CFG = read(ROOT/'configs/plan.json')
IDS = CFG['dataset_ids']
REG = {d: read(ROOT/'datasets'/d/'plan.json') for d in IDS}
SEEDS = CFG['full_seeds']
REPS = CFG['simulation']
DOM = range(4)
D0 = 13
SCHEDULES = list(itertools.product(*list(CFG['grids']['S']['axes'].values())[:3]))
HEADS = list(itertools.product(*list(CFG['grids']['S']['axes'].values())[3:]))
DEFAULT = 'S121'


def grid_manifest():
    """Hash every Cartesian row in registration order, before any inputs are opened."""
    grids = CFG['grids']
    info = {}
    for key,width in [('G',6),('D',6),('F',4),('S',3)]:
        spec=grids[key]
        axes=grids[spec.get('axes_from',key)]['axes']
        need(list(axes)==spec['axis_order'] and all(len(set(a))==len(a) for a in axes.values()),
             'axis order or duplicates')
        h=hashlib.sha256()
        default=tuple(CFG['defaults'][k] for k in axes)
        found=None
        for i,row in enumerate(itertools.product(*axes.values())):
            name=key+str(i).zfill(width)
            if row==default:
                found=name
            h.update((name+','+','.join(map(str,row))+'\n').encode())
        need(i+1==spec['rows'] and found==spec['default_id'],'grid shape or default')
        info[key]=dict(rows=i+1,default_id=found,sha256=h.hexdigest())
    need(len(CFG['arms'])==10 and [info[k]['rows'] for k in 'GDFS']==[194400,194400,2700,243]
         and list(REPS)==['R0','R1','R2'] and CFG['status']=='ready', 'matrix')
    need(SCHEDULES[D0]==(140,.003,.0001) and HEADS[4]==(.2,.001), 'source defaults')
    return info


def snapshot():
    files = [REPO/'scripts/experiment.py', REPO/'docs/disrfm_baseline.md']
    for folder, glob in [('scripts','*.sh'),('src','*.py'),('tests','*.py'),
                         ('configs','*.*'),('datasets','*/plan.json'),('docs','*.md')]:
        files.extend(p for p in (ROOT/folder).glob(glob) if not p.name.startswith('.'))
    need(len(set(IDS)) == len(IDS) == 6 and SEEDS == list(range(3405,3415))
         and (CFG['primary_key'], CFG['comparator_key']) == ('R0.A01','R0.A02'), 'plan')
    pins = {}
    for d, reg in REG.items():
        need(reg['K'] == 0 and reg['dataset'] == d and reg['status']=='ready'
             and reg['primary_key']==CFG['primary_key'] and reg['comparator_key']=='R0.A02'
             and reg['domains']==4 and reg['units']==120 and reg['outputs_per_unit']==1170325 and reg['expected_vector_keys']==140439000
             and reg['seeds']==SEEDS and reg['runner']=='scripts/pipeline.sh', 'registration '+d)
        need(len([k for k in reg['pins'] if k.endswith('.npy')])==4, 'indices')
        for k,v in reg['pins'].items():
            path = REPO/k
            need(path.resolve()==path and path.is_relative_to(REPO) and sha(path)==v, k)
            pins[k]=v
        raw=reg['inputs']['raw_sha256']
        need(raw.items() <= reg['v19_raw_sha256'].items() and
             set(reg['v19_raw_sha256'])-set(raw)==set(reg['v19_only_extra_inputs']),
             'strong input schema')
        for k,v in reg['v19_raw_sha256'].items():
            ds=reg['inputs']['tu_dataset']
            need(k in {ds+'_'+field+'.txt' for field in
                       ('A','graph_indicator','node_labels','edge_labels','node_attributes')},
                 'unlabelled inputs only')
            pins[str(Path(reg['inputs']['raw_root'])/k)]=v
    grid = grid_manifest()
    versions={p:version(p) for p in ('numpy','scipy','torch','scikit-learn')}
    versions['python']=sys.version.split()[0]
    manifests={str(p.relative_to(REPO)):sha(p) for p in sorted(files)}
    data=digest(encode(pins))
    return dict(snapshot=digest(encode([manifests, versions, data, grid])), data_index_sha256=data,
                versions=versions, files=manifests, grid=grid)


def external(path):
    path=Path(path)
    need(path.is_absolute() and path.resolve()==path and path.is_relative_to(STORAGE)
         and not path.is_relative_to(REPO) and path!=STORAGE,'external path')
    return path


def protected(key):
    path=external(os.environ[key])
    need(path.is_file() and path.stat().st_mode & 0o222 == 0,'writeable approval')
    raw=path.read_bytes()
    need(digest(raw)==os.environ[key+'_SHA256'], 'untrusted '+key)
    return json.loads(raw), digest(raw)


def approval(doc, spec, action, run, session):
    need(doc['verdict']=='PASS' and doc['coordinator_signoff'] and doc['user_run_auth']
         and doc['review_sha256'] and doc['checklist_refs'] and doc['approval_id']
         and doc['reviewer_session'] not in [*doc['author_sessions'],session]
         and doc['reviewer_session'] and doc['author_sessions']
         and doc['session']==session and session, 'independent approval')
    need(doc['run_id']==run.name and doc['root']==str(run) and doc['host']==socket.gethostname()
         and doc['primary_key']==CFG['primary_key'] and doc['dataset_shifts']==IDS
         and doc['snapshot']==spec['snapshot'] and doc['data_index_sha256']==spec['data_index_sha256']
         and doc['versions']==spec['versions'] and action in doc['allowed_actions']
         and doc['model']==MODEL, 'approval scope')


def query_card(index):
    def query(field):
        return subprocess.check_output(["nvidia-smi", "-i", str(index), "--query-"+field,
                                        "--format=csv,noheader,nounits"], text=True).strip()
    name, pci, uuid, total, used, driver = map(str.strip, query(
        "gpu=name,pci.bus_id,uuid,memory.total,memory.used,driver_version").split(","))
    need(int(used) < 512 and not query("compute-apps=pid"), "GPU already in use")
    return dict(index=index, name=name, pci=pci, uuid=uuid, total_mib=int(total),
                used_mib=int(used), driver=driver)


def dispatch(fn, jobs, cards=(None,), width=1):
    """Fork before numerical libraries load. One isolated child per fit or direction."""
    active, pending = {}, iter(jobs)
    failed = exhausted = False
    available = list(cards) * width
    need(available, "empty scheduling pool")
    while True:
        while available and not (failed or exhausted):
            args = next(pending, None)
            if args is None:
                exhausted = True
                break
            card = available.pop(0)
            sys.stdout.flush()
            pid = os.fork()
            if not pid:
                try:
                    os.closerange(3, os.sysconf("SC_OPEN_MAX"))
                    os.dup2(os.open("/dev/null", os.O_RDONLY), 0)
                    fn(card, *args)
                    sys.stdout.flush()
                    sys.stderr.flush()
                except BaseException:
                    traceback.print_exc()
                    sys.stderr.flush()
                    os._exit(1)
                os._exit(0)
            active[pid] = (card, args)
        if not active:
            break
        pid, status = os.wait()
        card, args = active.pop(pid)
        available.append(card)
        rc = os.waitstatus_to_exitcode(status)
        print(fn.__name__, args, "pid", pid, "exit", rc, flush=True)
        failed |= rc != 0
    need(not failed, "role failed, preserve evidence and stop")


def runtime(card, scratch):
    import tempfile
    # Forked dispatchers may have cached a parent tempdir before confinement.
    tempfile.tempdir = None
    os.environ.update(CUDA_VISIBLE_DEVICES=card["uuid"] if card else "", TMPDIR=str(scratch),
                      HOME=str(scratch), XDG_CACHE_HOME=str(scratch), TORCHINDUCTOR_CACHE_DIR=str(scratch))


def device_for(card):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if card:
        need(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == card["name"],
             "visible GPU")
        torch.empty(1, device="cuda:0")
    return "cuda:0" if card else "cpu"


def ordered_ids(reg, d):
    import numpy as np
    paths = sorted(k for k in reg["pins"] if k.endswith(".npy"))
    need(len(paths) == 4 and paths[d].endswith(f"_{d}.npy"), "domain index")
    file = REPO / paths[d]
    need(sha(file) == reg["pins"][paths[d]], "index pin")
    ids = np.load(file, allow_pickle=False)
    need(ids.ndim == 1 and ids.dtype.kind in "iu" and
         ids.size == reg["inputs"]["graphs_by_domain"][str(d)] and
         len(set(ids.tolist())) == ids.size, "index shape")
    return ids.tolist()


def partition(reg):
    index = {d: ordered_ids(reg, d) for d in range(4)}
    need(sorted(sum(index.values(), [])) == list(range(reg["inputs"]["graphs"])), "partition")
    return index
