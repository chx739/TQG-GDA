"""Landlock-isolated class-weight workflow: prepare-graphs, prepare-source, source, adapt, blind freeze, score, verify."""
import concurrent.futures as cf
import csv
import io
import json
import os
import queue
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from v20_adapt import adapt20, fit_source20
from v20_approval import verify_approval
from v20_config import (
    ARM,
    DIRS,
    PLAN,
    ROOT,
    SEEDS,
    V19_PINS,
    completed,
    data_index_manifest,
    digest,
    encode,
    get_np,
    need,
    put_np,
    readj,
    require_v19_repo,
    same,
    sha,
)
from v20_metrics import classes20, inputs20, score20_all


ENTRY_SCRIPT = ROOT / 'run_study.sh'


def graphfile(cfg, u, i):
    return cfg.root / u / 'inputs' / 'graphs' / f'g{i}.json'


def receiptfile(cfg, u, i):
    return cfg.root / u / 'inputs' / 'receipts' / f's{i}' / 'receipt.json'


def labelfile(cfg, u, i):
    return cfg.root / u / 'private_shards' / f's{i}' / f'y{i}.json'


def sentinel_file(cfg, u):
    return cfg.root / u / 'private_shards' / '.sentinel'


def data_index_file(cfg):
    return cfg.root / 'inputs' / 'data_index.json'


def seal_file(cfg):
    return cfg.root / 'seal' / 'blind_manifest.json'


def _save_excl_or_same(path, blob, mode=0o600):
    if path.exists():
        need(path.read_bytes() == blob, f'existing file differs: {path}; use a fresh RUN_ID')
        return
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, 'wb') as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())


def loc(cfg, u, s, t):
    return cfg.root / u / ('source' if t == -1 else 'blind') / (f's{s}' if t == -1 else f's{s}_t{t}')


def pred_path(cfg, u, s, t, seed):
    return loc(cfg, u, s, t) / f'{seed}.npz'


def jobs(cfg, is_source):
    return [(u, s, -1) for u in cfg.units for s in range(4)] if is_source else [
        (u, s, t) for u in cfg.units for s, t in DIRS
    ]


def load_graph(cfg, u, i):
    require_v19_repo(cfg.repo)
    import data as vd
    from features import structure
    rows = readj(graphfile(cfg, u, i))
    return [structure(vd.Raw(**v)) for v in rows]


def gpu_cards(cfg):
    if cfg.device == 'cpu':
        return [None]
    visible = os.environ.get('GPU', os.environ.get('CUDA_VISIBLE_DEVICES', '0')).split(',')
    busy = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
        text=True,
    )
    occupied = {line.split(',')[0].strip() for line in busy.splitlines()}
    rows = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,name,pci.bus_id,uuid,memory.total,memory.used', '--format=csv,noheader,nounits'],
        text=True,
    )
    byid = {}
    for r in csv.reader(io.StringIO(rows), skipinitialspace=True):
        index, name, pci, uid, mem, used = map(str.strip, r)
        if (not name.endswith(PLAN['gpu']['model']) or int(mem) < PLAN['gpu']['min_memory_mib']
                or int(used) >= 512 or uid in occupied):
            continue
        byid[index] = byid[uid] = dict(index=index, model=name, pci=pci, uuid=uid, memory_mib=int(mem))
    need(all(s.strip() in byid for s in visible), 'GPU unavailable, busy or unsupported')
    cards = [byid[s.strip()] for s in visible]
    need(len(cards) > 0 and len({c['uuid'] for c in cards}) == len(cards), 'invalid or duplicated GPU list')
    print('Selected GPUs', cards, flush=True)
    return cards


def protect_cpu(cfg, out, allowed, forbidden, write=()):
    require_v19_repo(cfg.repo)
    from landlock import denied, restrict
    if not os.environ.get('DEPS'):
        os.environ['DEPS'] = sys.prefix
    out.mkdir(parents=True, exist_ok=True)
    for wdir in write:
        Path(wdir).mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(out)
    os.environ['TMPDIR'] = str(out)
    v19_ro = [cfg.repo / 'experiments' / 'GraphCPF-v19' / rel for rel in V19_PINS]
    version = restrict([*allowed, *v19_ro], write=write, scratch=out, log_fd=1)
    denials = denied(*forbidden)
    print(f'Landlock={version} denials={denials}', flush=True)
    return version, denials


def protect_cuda(cfg, card, out, allowed, forbidden):
    need(cfg.device == 'cuda' and isinstance(card, dict) and card.get('uuid') and card.get('pci'),
         'CUDA worker card required')
    require_v19_repo(cfg.repo)
    from landlock import denied, restrict
    os.environ['CUDA_VISIBLE_DEVICES'] = card['uuid']
    if not os.environ.get('DEPS'):
        os.environ['DEPS'] = sys.prefix
    dep = Path(os.environ['DEPS']).resolve(strict=True)
    for base in (dep, Path(sys.prefix).resolve()):
        for x in (cfg.root, cfg.data, cfg.repo):
            need(base != x and base not in x.parents and x not in base.parents,
                 'overlapping dependency roots')
    out.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(out)
    os.environ['TMPDIR'] = str(out)
    v19_ro = [cfg.repo / 'experiments' / 'GraphCPF-v19' / rel for rel in V19_PINS]
    local_models = ROOT / 'src/models.py'
    version = restrict([*allowed, *v19_ro, local_models], scratch=out, card=card, log_fd=1)
    forbidden = [*forbidden, ENTRY_SCRIPT]
    denials = denied(*forbidden)
    print(f'Landlock={version} denials={denials} card={card}', flush=True)
    import models
    need(Path(models.__file__).resolve() == local_models, 'wrong CUDA models import')
    import torch
    need(torch.__version__.split('.')[0] == '2', 'torch 2.x required')
    need(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'CUDA device not available')
    props = torch.cuda.get_device_properties(0)
    uid = str(props.uuid).lower().removeprefix('gpu-')
    need('gpu-' + uid == card['uuid'].lower(), 'wrong GPU UUID')
    models.deterministic(SEEDS[0])
    print('torch', torch.__version__, props.name, 'CUDA', torch.version.cuda, flush=True)


def verify_data_worker(cfg):
    """Unlabeled data-index digest verification under Landlock (denies all graph_labels & sentinels)."""
    appr = verify_approval(cfg, 'run', check_data=False)
    require_v19_repo(cfg.repo)
    import data as vd
    from types import SimpleNamespace as NS
    spec = NS(repo=cfg.repo, data=cfg.data)
    file_map = {}
    allowed, seen = [], set()
    forbidden = []
    for u in cfg.units:
        for k, p in sorted(vd.paths(spec, u).items(), key=lambda kv: str(kv[0])):
            file_map[f'{u}/{k}/{p.name}'] = p
            if p not in seen:
                seen.add(p)
                allowed.append(p)
        lp = vd.label_path(spec, u)
        if lp not in forbidden:
            forbidden.append(lp)
        sent = sentinel_file(cfg, u)
        if sent.exists():
            forbidden.append(sent)
    out = data_index_file(cfg).parent
    protect_cpu(cfg, out, allowed, forbidden)
    dim = {key: digest(p) for key, p in file_map.items()}
    got = sha(encode(dim))
    need(got == appr['data_index_sha256'],
         f"data_index_sha256 mismatch: {got} != {appr['data_index_sha256']}")
    same(data_index_file(cfg), encode(dim))
    print(f'verify-data units={list(cfg.units)} data_index_sha256={got[:16]} PASS', flush=True)


def prepare_graphs_worker(cfg, unit):
    """Unlabeled graph prep under Landlock (explicitly denies reading graph_labels.txt & private_shards)."""
    need(unit in cfg.units, f'unauthorized unit: {unit}')
    appr = verify_approval(cfg, 'run', check_data=False)
    require_v19_repo(cfg.repo)
    import data as vd
    from types import SimpleNamespace as NS
    ds = unit.split('_')[0]
    spec = NS(repo=cfg.repo, data=cfg.data)
    files = vd.paths(spec, unit)
    label_path = vd.label_path(spec, unit)
    di = data_index_file(cfg)
    need(di.is_file(), f'missing verified data_index.json: {di}')
    out = cfg.root / unit / 'inputs' / 'graphs'
    forbidden = [label_path]
    sent = sentinel_file(cfg, unit)
    if sent.exists():
        forbidden.append(sent)
    protect_cpu(cfg, out, [*files.values(), di], forbidden)
    dim = readj(di)
    need(sha(encode(dim)) == appr['data_index_sha256'], 'data_index.json digest mismatch')
    for k, p in files.items():
        need(dim.get(f'{unit}/{k}/{p.name}') == digest(p), f'unverified input file {p}')
    ids = vd.indices(files, ds)
    graphs = vd.parse(files, ds)
    for i, z in enumerate(ids):
        same(graphfile(cfg, unit, i), encode(vd.split(graphs, z)))
    print(f'prepare-graphs {unit} partitions={[len(g) for g in ids]} PASS', flush=True)


def prepare_source_worker(cfg, unit, s):
    """Single-source private label shard prep under Landlock; emits label-free public receipt."""
    need(unit in cfg.units and s in (0, 1, 2, 3), f'unauthorized unit/source: {unit} s{s}')
    appr = verify_approval(cfg, 'run', check_data=False)
    require_v19_repo(cfg.repo)
    import config as vcfg
    import data as vd
    ds, shift = unit.split('_')
    split_file = (cfg.repo / 'data' / f'{vcfg.PREFIX[shift]}_{ds}_{s}.npy').resolve(strict=True)
    label_path = (cfg.data / ds / f'{ds}_graph_labels.txt').resolve(strict=True)
    di = data_index_file(cfg)
    need(di.is_file(), f'missing verified data_index.json: {di}')
    shard_dir = labelfile(cfg, unit, s).parent
    rec_dir = receiptfile(cfg, unit, s).parent
    shard_dir.mkdir(parents=True, exist_ok=True)
    rec_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(shard_dir, 0o700)
    sent = sentinel_file(cfg, unit)
    need(sent.is_file(), f'missing private_shards sentinel: {sent}')

    allowed = [label_path, split_file, graphfile(cfg, unit, s), di]
    # Probe only paths guaranteed to exist on disk so Landlock always validates real EACCES (never ENOENT)
    forbidden = [graphfile(cfg, unit, j) for j in range(4) if j != s]
    forbidden.append(sent)
    for j in range(4):
        if j != s and labelfile(cfg, unit, j).exists():
            forbidden.append(labelfile(cfg, unit, j))
        if j != s and receiptfile(cfg, unit, j).exists():
            forbidden.append(receiptfile(cfg, unit, j))

    protect_cpu(cfg, shard_dir, allowed, forbidden, write=[rec_dir])
    dim = readj(di)
    need(sha(encode(dim)) == appr['data_index_sha256'], 'data_index.json digest mismatch')
    need(dim.get(f'{unit}/{s}/{split_file.name}') == digest(split_file), f'unverified split file {split_file}')
    ids = np.load(vd.pinned(split_file), allow_pickle=False).tolist()
    g_bytes = graphfile(cfg, unit, s).read_bytes()
    gids = [g['gid'] for g in json.loads(g_bytes)]
    need(gids == ids, 'wrong source graph IDs')
    y, _ = classes20(label_path, ids, vcfg.COUNTS[ds])
    lf = labelfile(cfg, unit, s)
    shard_blob = encode(dict(ids=ids, y=y.tolist()))
    _save_excl_or_same(lf, shard_blob, mode=0o600)
    need(stat.S_IMODE(lf.stat().st_mode) == 0o600, f'shard mode must be 0600: {lf}')
    rec_blob = encode(dict(
        arm=ARM, run_id=cfg.run_id,
        unit=unit,
        source=s,
        count=len(y),
        ids_sha256=sha(encode(ids)),
        graph_sha256=sha(g_bytes),
        shard_sha256=sha(shard_blob),
    ))
    _save_excl_or_same(receiptfile(cfg, unit, s), rec_blob, mode=0o600)
    print(f'prepare-source {unit} s{s} n={len(y)} shard_sha256={sha(shard_blob)[:16]} PASS', flush=True)


def worker20(cfg, u, s, t, card):
    need((u, s, t) in jobs(cfg, t == -1), 'unknown job')
    appr = verify_approval(cfg, 'run', check_data=False)
    need(encode(cfg.snapshot()) == (cfg.root / 'plan.json').read_bytes(), 'snapshot mismatch')
    di = data_index_file(cfg)
    need(di.is_file() and sha(encode(readj(di))) == appr['data_index_sha256'],
         'data_index.json missing or mismatched')
    out = loc(cfg, u, s, t)
    lf = labelfile(cfg, u, s)
    need(
        stat.S_IMODE(lf.parent.stat().st_mode) == 0o700
        and stat.S_IMODE(lf.stat().st_mode) == 0o600,
        'private source shard permissions must be 0700/0600',
    )
    allowed = [graphfile(cfg, u, s), lf]
    if t >= 0:
        allowed.append(graphfile(cfg, u, t))
        for seed in SEEDS:
            p = pred_path(cfg, u, s, -1, seed)
            allowed.extend([p, p.with_suffix('.sha256')])
    ds = u.split('_')[0]
    blocked = [cfg.data / ds / f'{ds}_graph_labels.txt', sentinel_file(cfg, u)]
    blocked.extend(labelfile(cfg, u, j) for j in range(4) if j != s)
    blocked.extend(graphfile(cfg, u, j) for j in range(4) if j not in (s, t))
    protect_cuda(cfg, card, out, allowed, blocked)

    import torch
    source = load_graph(cfg, u, s)
    row = readj(lf)
    need(row['ids'] == [g.graph.gid for g in source], 'wrong source order')
    y = np.asarray(row['y'], dtype=np.int64)
    target = load_graph(cfg, u, t) if t >= 0 else None

    for seed in SEEDS:
        p = pred_path(cfg, u, s, t, seed)
        if completed(p):
            continue
        same(p.with_suffix('.gpu.json'), encode(dict(
            arm=ARM, run_id=cfg.run_id, unit=u, source=s, target=t, seed=seed, card=card,
        )))
        ts = time.monotonic()
        if card:
            torch.cuda.reset_peak_memory_stats()
        if t < 0:
            bundle = fit_source20(source, y, seed, cfg.device, cfg.grid, cfg.cuts, record_curves=True)
            bundle['identity20'] = np.asarray([ARM, cfg.run_id, u, str(s), str(seed)])
            put_np(p, **bundle)
            del bundle
        else:
            bundle = get_np(pred_path(cfg, u, s, -1, seed))
            need(bundle['identity20'].tolist() == [ARM, cfg.run_id, u, str(s), str(seed)], 'wrong source checkpoint')
            audit = seed == SEEDS[0] and t == min(j for j in range(4) if j != s)
            z, details, adapt_curves = adapt20(
                bundle, source, target, y, seed, cfg.device, cfg.grid, cfg.cuts, audit=audit
            )
            replay_s = sum(d.get('_replay_seconds', 0.0) for d in details)
            put_np(
                p,
                z=z,
                ids=[g.graph.gid for g in target],
                methods=cfg.keys,
                job=[ARM, cfg.run_id, u, str(s), str(t), str(seed)],
                info=np.frombuffer(encode(details), np.uint8),
                adapt_curves=np.frombuffer(encode(adapt_curves), np.uint8),
            )
            del bundle
        mem = torch.cuda.max_memory_allocated() / (2 ** 20) if card else 0.0
        extra_t = f' replay_seconds={replay_s:.2f}' if t >= 0 else ''
        print(f'{u} s{s} t{t} seed={seed} saved={p.name} seconds={time.monotonic() - ts:.2f}{extra_t} peak_MiB={mem:.2f}',
              flush=True)


def probe20_worker(cfg, folder, card):
    need(folder.parent == cfg.out and folder.name.startswith('study-probe-') and folder == folder.resolve(),
         'bad probe path')
    forbidden = []
    for u in cfg.units:
        ds = u.split('_')[0]
        forbidden.append(cfg.data / ds / f'{ds}_graph_labels.txt')
    protect_cuda(cfg, card, folder, [], forbidden)
    require_v19_repo(cfg.repo)
    import data as vd
    from features import structure

    def fake(i, n, attr=True, typed=True):
        rng = np.random.default_rng(101 + i)
        k = 5 + i % 6
        edges = [(j, (j + 1) % k) for j in range(k)]
        if i % 3 == 1:
            edges.append((1, 3))
        bonds = rng.integers(1, 4, len(edges)).tolist()
        x = rng.integers(1, 6, k).tolist()
        x[0] = 1 + (i % 2) if i < n else 42
        return structure(vd.Raw(i, x, edges + [(v, u) for u, v in edges],
                                bonds * 2 if typed else None,
                                rng.normal(size=k).tolist() if attr else None))

    n = 16
    source = [fake(i, n, False, False) for i in range(n)]
    target = [fake(i + n, n) for i in range(5)]
    y = np.arange(n) % 2
    g = cfg.grid
    path = folder / 'sample.npz'
    pack = fit_source20(source, y, 3405, cfg.device, g, cfg.cuts, record_curves=True)
    put_np(path, **pack)
    z, _, ac = adapt20(get_np(path), source, target, y, 3405, cfg.device, g, cfg.cuts, audit=True)
    need(z.shape == (len(cfg.keys), len(target)) and bool(np.isfinite(z).all())
         and '16' in ac.get('d00_M_TT', {}), 'CUDA preflight failed')
    print(f"Restricted CUDA probe OK card={card['index']} ({card['model']})", flush=True)


def run_probes(cfg, cards):
    cfg.out.mkdir(parents=True, exist_ok=True)
    for card in cards:
        with tempfile.TemporaryDirectory(dir=cfg.out, prefix='study-probe-') as scratch:
            subprocess.run(['bash', str(ENTRY_SCRIPT), '__probe', scratch, json.dumps(card)], check=True)


def preflight_unlabeled(cfg):
    """Unlabeled data-pin check under Landlock + restricted CUDA probe (no class reads)."""
    require_v19_repo(cfg.repo)
    import data as vd
    for u in cfg.units:
        ds = u.split('_')[0]
        ids, files, label_path = inputs20(cfg, u)
        with tempfile.TemporaryDirectory(prefix='study-pre-') as tmp:
            subprocess.run(
                ['bash', str(ENTRY_SCRIPT), '__preflight_unit', u, tmp],
                check=True,
            )
    if cfg.device == 'cuda':
        run_probes(cfg, gpu_cards(cfg))
    print(f'PREFLIGHT PASS units={list(cfg.units)} code_sha256={cfg.snapshot()["code_sha256"]}', flush=True)


def preflight_unit_worker(cfg, unit, scratch):
    require_v19_repo(cfg.repo)
    import data as vd
    from types import SimpleNamespace as NS
    ds = unit.split('_')[0]
    spec = NS(repo=cfg.repo, data=cfg.data)
    files = vd.paths(spec, unit)
    label_path = vd.label_path(spec, unit)
    protect_cpu(cfg, Path(scratch), list(files.values()), [label_path])
    ids = vd.indices(files, ds)
    graphs = vd.parse(files, ds)
    need(all(graphs[i].gid == i for g in ids for i in g), 'bad graph identity')
    print(f'preflight {unit} graphs={len(graphs)} partitions={[len(g) for g in ids]} graph_labels=EACCES PASS',
          flush=True)


def manifest20(cfg, approval_id):
    """Blind coordinator manifest: binds approval_id, plan, data_index, unlabeled graphs,
    label-free source receipts, source packs & blind predictions. NEVER reads private_shards/y*.json!"""
    need(isinstance(approval_id, str) and len(approval_id.strip()) > 0, 'approval_id required for manifest20')
    res = {
        'approval_id': approval_id,
        'arm': ARM,
        'run_id': cfg.run_id,
        'plan': digest(cfg.root / 'plan.json'),
        'data_index': digest(data_index_file(cfg)),
    }
    for u in cfg.units:
        for i in range(4):
            gp = graphfile(cfg, u, i)
            res[str(gp.relative_to(cfg.root)).replace('\\', '/')] = digest(gp)
            rp = receiptfile(cfg, u, i)
            need(rp.is_file(), f'missing source receipt {rp}')
            res[str(rp.relative_to(cfg.root)).replace('\\', '/')] = digest(rp)
    for is_src in (True, False):
        for u, s, t in jobs(cfg, is_src):
            for seed in SEEDS:
                p = pred_path(cfg, u, s, t, seed)
                need(completed(p), f'missing artifact {p}')
                if cfg.device == 'cuda':
                    gpu_path = p.with_suffix('.gpu.json')
                    res[gpu_path.relative_to(cfg.root).as_posix()] = readj(gpu_path)
                res[str(p.relative_to(cfg.root)).replace('\\', '/')] = p.with_suffix('.sha256').read_text().strip()
    return res


def seal_worker(cfg):
    """Landlock-isolated blind seal worker: proves EACCES on all raw labels, sentinels & private shards."""
    appr = verify_approval(cfg, 'run', check_data=False)
    snap = encode(cfg.snapshot())
    di = data_index_file(cfg)
    allowed = [cfg.root / 'plan.json', di]
    forbidden = []
    for u in cfg.units:
        ds = u.split('_')[0]
        for sub in ('inputs', 'source', 'blind'):
            allowed.append(cfg.root / u / sub)
        lp = cfg.data / ds / f'{ds}_graph_labels.txt'
        if lp not in forbidden:
            forbidden.append(lp)
        forbidden.append(sentinel_file(cfg, u))
        forbidden.extend(labelfile(cfg, u, i) for i in range(4))
    protect_cpu(cfg, seal_file(cfg).parent, allowed, forbidden)
    need(snap == (cfg.root / 'plan.json').read_bytes(), 'changed runner before seal')
    need(sha(encode(readj(di))) == appr['data_index_sha256'], 'data_index.json digest mismatch')
    blob = encode(manifest20(cfg, appr['approval_id']))
    same(seal_file(cfg), blob)
    print('BLIND FREEZE', digest(seal_file(cfg)), seal_file(cfg), flush=True)


def dispatch20(cfg, is_source, cards):
    pending = []
    for u, s, t in jobs(cfg, is_source):
        if all(completed(pred_path(cfg, u, s, t, seed)) for seed in SEEDS):
            continue
        loc(cfg, u, s, t).mkdir(parents=True, exist_ok=True)
        pending.append((u, s, t))
    if not pending:
        return
    slots = queue.Queue()
    workers = int(os.environ.get('WORKERS', '1'))
    need(workers >= 1, 'WORKERS is per GPU, at least 1')
    for _ in range(workers):
        for c in cards:
            slots.put(c)

    def task(job):
        u, s, t = job
        card = slots.get()
        try:
            logfile = cfg.root / u / 'logs' / (f's{s}_t{t}.log' if t >= 0 else f's{s}_source.log')
            logfile.parent.mkdir(parents=True, exist_ok=True)
            call = ['bash', str(ENTRY_SCRIPT), '__worker', u, str(s), str(t), json.dumps(card)]
            with logfile.open('a', buffering=1) as f:
                print(time.strftime('%F %T'), 'START', job, card, file=f, flush=True)
                r = subprocess.run(call, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            need(r.returncode == 0, f'worker failed, see {logfile}')
            need(all(completed(pred_path(cfg, u, s, t, i)) for i in SEEDS), f'incomplete job {job}')
            return job
        finally:
            slots.put(card)

    n = slots.qsize()
    print(f"STAGE {'source' if is_source else 'adapt'} jobs={len(pending)} parallel_workers={n}", flush=True)
    with cf.ThreadPoolExecutor(max_workers=n) as pool:
        todo = [pool.submit(task, j) for j in pending]
        try:
            for i, fut in enumerate(cf.as_completed(todo), 1):
                print(time.strftime('%F %T'), f'{i}/{len(todo)}', fut.result(), 'done', flush=True)
        except BaseException:
            for fut in todo:
                fut.cancel()
            raise


def run_formal(cfg, action):
    """Formal locked execution (run, score, verify, or all) gated by external APPROVAL_JSON."""
    need(
        cfg.out != cfg.repo and cfg.out != cfg.data
        and cfg.repo not in cfg.out.parents and cfg.data not in cfg.out.parents,
        'OUT must be outside the checkout and input data',
    )
    need(cfg.root == cfg.root.resolve(), 'redirected RUN_ID')
    appr = verify_approval(cfg, action, check_data=(action in ('score', 'verify')))
    print(f"APPROVED arm={ARM} run_id={cfg.run_id} id={appr['approval_id']} reviewer={appr['reviewer_session']} action={action}", flush=True)

    if action == 'all':
        for stage in ('run', 'score', 'verify'):
            subprocess.run(['bash', str(ENTRY_SCRIPT), stage], check=True)
        print(f'all PASS exit=0 run_id={cfg.run_id}', flush=True)
        return

    import fcntl
    if action == 'run':
        cfg.root.mkdir(parents=True, exist_ok=True)
    with (cfg.root / '.lock').open('a') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snap = encode(cfg.snapshot())
        if action in ('score', 'verify'):
            need((cfg.root / 'plan.json').read_bytes() == snap, 'code/paths/settings differ from run')
            di = data_index_file(cfg)
            need(di.is_file() and sha(encode(readj(di))) == appr['data_index_sha256'],
                 'data_index.json mismatch at score/verify')
            score20_all(
                cfg,
                verify=(action == 'verify'),
                manifest_fn=manifest20,
                pred_loader=lambda u, s, t, seed: get_np(pred_path(cfg, u, s, t, seed)),
                src_loader=lambda u, s, seed: get_np(pred_path(cfg, u, s, -1, seed)),
                labelfile_fn=lambda u, i: labelfile(cfg, u, i),
                receiptfile_fn=lambda u, i: receiptfile(cfg, u, i),
                approval_id=appr['approval_id'],
                seal_path=seal_file(cfg),
            )
            return

        same(cfg.root / 'plan.json', snap)
        for u in cfg.units:
            sent = sentinel_file(cfg, u)
            sent.parent.mkdir(parents=True, exist_ok=True)
            if not sent.exists():
                _save_excl_or_same(sent, b'study-private-sentinel\n', mode=0o600)
        subprocess.run(['bash', str(ENTRY_SCRIPT), '__verify_data'], check=True)
        if seal_file(cfg).exists():
            subprocess.run(['bash', str(ENTRY_SCRIPT), '__seal'], check=True)
            print('Already sealed', cfg.root, flush=True)
            return

        need(cfg.device == 'cuda', 'Use DEVICE=cuda for live data. Synthetic tests run on CPU.')
        cards = gpu_cards(cfg)
        run_probes(cfg, cards)
        for u in cfg.units:
            subprocess.run(['bash', str(ENTRY_SCRIPT), '__prep_graphs', u], check=True)
            for s in range(4):
                subprocess.run(['bash', str(ENTRY_SCRIPT), '__prep_source', u, str(s)], check=True)
        dispatch20(cfg, True, cards)
        print('SOURCE READY', flush=True)
        dispatch20(cfg, False, cards)
        need(encode(cfg.snapshot()) == snap, 'changed runner during production')
        subprocess.run(['bash', str(ENTRY_SCRIPT), '__seal'], check=True)
