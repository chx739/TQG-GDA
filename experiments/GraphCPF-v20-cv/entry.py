"""One source per CV job. No target-domain role or target scoring entry point."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import re
import runpy
import stat
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

import numpy as np

import data
import hardware
import landlock
from config import COUNTS, ROOT, require
from storage import digest, encode, read_json, record, sha

BASE = Path('/root/autodl-tmp')
CODE = BASE / 'gcpf_cv_code'
SPEC = SimpleNamespace(repo=BASE / 'TQG-GDA-v19', data=BASE / 'datasets')
UNITS = [f'{d}_{s}' for d in ('Mutagenicity', 'NCI1', 'PROTEINS') for s in ('edge', 'node')]
JOBS = [(u, i) for u in UNITS for i in range(4)]
SEED = 3405


def snapshot():
    require(Path(__file__).resolve() == CODE / 'entry.py' and
            ROOT == SPEC.repo / 'experiments/GraphCPF-v19', 'unexpected code location')
    own = ('run.sh', 'entry.py', 'README.md', 'curves.py', 'test_curves.py', 'report.py')
    files = {name: digest(CODE / name) for name in own}
    for pattern in ('src/*.py', 'configs/plan.json', 'datasets/*/plan.json'):
        for f in ROOT.glob(pattern):
            files['v19/' + str(f.relative_to(ROOT))] = digest(f)
    versions = {pkg: importlib.metadata.version(pkg)
                for pkg in ('torch', 'numpy', 'scipy', 'scikit-learn')}
    versions['python'] = sys.version
    print(encode(dict(files=files, versions=versions)).decode().strip())
    return dict(code_sha256=sha(encode([files, versions])), data_index_sha256=sha(encode(data.PINS)),
                units=UNITS, primary_key='D', seed=SEED, allowed_actions=['source_cv'])


def approval(run_id, expected):
    require(re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]*', run_id), 'bad RUN_ID')
    path = BASE / 'gcpf_cv_approval' / (run_id + '.json')
    require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_uid == 0 and
            stat.S_IMODE(path.stat().st_mode) == 0o444 and path.parent.stat().st_uid == 0 and
            not os.access(path.parent, os.W_OK) and not os.access(path, os.W_OK), 'approval custody')
    doc = read_json(path)
    for key, value in dict(expected, verdict='PASS', run_id=run_id).items():
        require(doc.get(key) == value, f'approval mismatch {key}')
    for key in ('approval_id', 'author_session', 'reviewer_session', 'coordinator_signoff', 'user_run_auth'):
        require(isinstance(doc.get(key), str) and doc[key].strip(), f'missing {key}')
    require(doc['author_session'].strip() != doc['reviewer_session'].strip(), 'self review')
    return doc


def dispatch(fn, jobs, limit):
    """Fork only from the label-free, single-threaded parent before any CUDA import."""
    landlock.single_thread()
    pending, live = list(jobs), set()
    try:
        while pending or live:
            while pending and len(live) < limit:
                args = pending.pop(0)
                pid = os.fork()
                if not pid:
                    try:
                        fn(*args)
                    except BaseException:
                        traceback.print_exc()
                        os._exit(1)
                    os._exit(0)
                live.add(pid)
            pid, status = os.wait()
            live.remove(pid)
            require(status == 0, f'{fn.__name__} failed pid={pid} status={status}')
    finally:
        for pid in live:
            os.kill(pid, 15)
        for pid in live:
            os.waitpid(pid, 0)


def isolate(name, allowed, forbidden, out=None, card=None):
    if out:
        out.mkdir(parents=True, mode=0o700)
        tempfile.tempdir = os.environ['TMPDIR'] = str(out)
    version = landlock.restrict(allowed, scratch=out, card=card, log_fd=1)
    checks = landlock.denied(*forbidden)
    print(f'{name} Landlock={version} denials={checks}')


def graphs(unit, root):
    files = data.paths(SPEC, unit)
    out = root / unit / 'graphs' if root else None
    isolate(f'graphs {unit}', list(files.values()), [data.label_path(SPEC, unit)], out)
    ds = unit.split('_')[0]
    groups = data.indices(files, ds)
    raw = data.parse(files, ds)
    for i, group in enumerate(groups):
        rows = data.split(raw, group)
        if out:
            record(out / f'g{i}.json', rows)
    print(f'{unit} partitions={list(map(len, groups))} pinned PASS')


def private(unit, i, root, graph_hash):
    from roles import private_classes
    base = root / unit
    graph = base / 'graphs' / f'g{i}.json'
    split = data.paths(SPEC, unit)[i]
    label = data.label_path(SPEC, unit)
    out = base / 'private' / str(i)
    isolate(f'prepare {unit} s{i}', [split, label, graph],
            [base / 'graphs' / f'g{j}.json' for j in range(4) if j != i], out)
    ids = np.load(data.pinned(split), allow_pickle=False).tolist()
    require([g['gid'] for g in read_json(graph, graph_hash)] == ids, 'source graph IDs')
    with label.open('rb') as stream:
        y, _ = private_classes(stream, ids, COUNTS[unit.split('_')[0]])
    shard = record(out / 'y.json', y.tolist())
    record(out / 'receipt.json', dict(run_id=root.name, unit=unit, source=i, graph=graph_hash,
                                      ids=sha(encode(ids)), shard=shard))


def train(unit, i, root, card, receipt_hash):
    base = root / unit
    graph = base / 'graphs' / f'g{i}.json'
    private_dir = base / 'private' / str(i)
    shard, receipt = private_dir / 'y.json', private_dir / 'receipt.json'
    out = base / f's{i}'
    forbidden = [data.label_path(SPEC, unit)]
    for j in range(4):
        if j != i:
            forbidden.extend([base / 'graphs' / f'g{j}.json', base / 'private' / str(j) / 'y.json'])
    isolate(f'CV {unit} s{i}', [graph, shard, receipt, CODE / 'curves.py'], forbidden, out, card)
    hardware.activate(card)
    from features import structure
    from curves import evaluate
    ref = read_json(receipt, receipt_hash)
    require((ref['run_id'], ref['unit'], ref['source']) == (root.name, unit, i), 'wrong receipt')
    source = [structure(data.Raw(**r)) for r in read_json(graph, ref['graph'])]
    require(sha(encode([g.graph.gid for g in source])) == ref['ids'], 'wrong source')
    y = np.asarray(read_json(shard, ref['shard']), dtype=np.int64)
    require(y.shape == (len(source),) and np.isin(y, [0, 1]).all(), 'invalid private shard')
    for k in range(4):
        start = time.monotonic()
        result = evaluate(source, y, SEED, k, 'cuda')
        record(out / f'fold{k}.json', result)
        print(f'{time.strftime("%H:%M:%S")} {unit} s{i} k{k} done {time.monotonic()-start:.1f}s')


def report(root):
    folds = [root / u / f's{i}' / f'fold{k}.json' for u, i in JOBS for k in range(4)]
    script = CODE / 'report.py'
    forbidden = [root / u / 'private' / str(i) / 'y.json' for u, i in JOBS]
    isolate('aggregate', [script, *folds], forbidden, root / 'reports')
    sys.argv = [str(script), str(root)]
    runpy.run_path(str(script), run_name='__main__')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['preflight', 'run'])
    parser.add_argument('--gpu-index', type=int, default=0)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    expected = snapshot()
    if args.action == 'preflight':
        dispatch(graphs, [(u, None) for u in UNITS], 3)
        print(encode(expected).decode().strip())
        return

    rid = os.environ.get('RUN_ID', '')
    doc = approval(rid, expected)
    root = BASE / 'gcpf_cv_runs' / rid
    root.mkdir(mode=0o700)
    dispatch(graphs, [(u, root) for u in UNITS], args.workers)
    dispatch(private, [(u, i, root, digest(root / u / 'graphs' / f'g{i}.json'))
                       for u, i in JOBS], args.workers)
    os.environ['GPU'] = str(args.gpu_index)
    card, = hardware.select_gpu()
    print(f'GPU {card} parallel_workers={args.workers} approval={doc["approval_id"]}')
    refs = {f'{u}/{i}': digest(root / u / 'private' / str(i) / 'receipt.json') for u, i in JOBS}
    record(root / 'run.json', dict(approval=doc, gpu=card, workers=args.workers, receipts=refs))
    dispatch(train, [(u, i, root, card, refs[f'{u}/{i}']) for u, i in JOBS], args.workers)
    dispatch(report, [(root,)], 1)
    print('SOURCE CV COMPLETE')


if __name__ == '__main__':
    main()
