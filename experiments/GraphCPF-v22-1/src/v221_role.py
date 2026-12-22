"""Minimal Landlock allowlist (adapted from GraphCPF-v19), TU splitters."""
import ctypes as c
import math
import mmap
import os
from pathlib import Path
import sys

from v221_approval import DEPS, REPO, ROOT, need, sha

LIBC = c.CDLL(None, use_errno=True)


class Rule(c.Structure):
    _pack_ = 1
    _fields_ = [('access', c.c_uint64), ('fd', c.c_int32)]


def checked(ret):
    if ret < 0:
        code = c.get_errno()
        raise OSError(code, os.strerror(code))
    return ret


def restrict(read, write, denied, card=None, scratch=None):
    need(len(os.listdir('/proc/self/task')) == 1, 'single-thread startup required')
    runtime = [Path(sys.prefix), DEPS, ROOT / 'src', ROOT / 'configs/plan.json']
    runtime.extend(Path(p) for p in ('/usr/lib', '/etc/ld.so.cache', '/dev/urandom',
        '/proc/cpuinfo', '/sys/devices/system/cpu', '/proc/self/status', '/proc/self/maps',
        '/proc/self/mountinfo', '/proc/meminfo', '/sys/devices/system/node') if Path(p).exists())
    devices = [Path('/dev/null')]
    if card:
        info = Path('/proc/driver/nvidia/gpus') / card['pci'][4:].lower() / 'information'
        attrs = dict(x.strip().split(':', 1) for x in info.read_text().splitlines() if ':' in x)
        need(attrs['GPU UUID'].strip() == card['uuid'], 'GPU identity')
        devices.extend(Path('/dev/' + name) for name in
                       ('nvidiactl', 'nvidia-uvm', 'nvidia' + str(int(attrs['Device Minor']))))
        need(all(p.is_char_device() for p in devices), 'GPU devices')
        devices.append(Path('/proc/self/task'))
        runtime.extend(Path(p) for p in ('/proc/driver/nvidia', '/proc/devices',
            '/proc/sys/vm/mmap_min_addr', '/sys/module/nvidia') if Path(p).exists())
    abi = checked(LIBC.syscall(444, 0, 0, 1))
    handled = c.c_uint64((1 << min(12 + abi, 15)) - 1)
    rules = checked(LIBC.syscall(444, c.byref(handled), c.sizeof(handled), 0))
    try:
        for writable, paths in [(False, [*runtime, *read]), (True, [*devices, *write])]:
            for path in set(paths):
                need(path in runtime or path in devices or path.resolve(strict=True) == path,
                     f'role link {path}')
                access = 4 | (8 if path.is_dir() else 0)
                if writable:
                    access |= 2 | (1 << 14 if abi >= 3 else 0)
                    if path.is_dir():
                        access |= (1 << 7) | (1 << 8)
                    if path == scratch:
                        access |= (1 << 4) | (1 << 5)
                if path == Path('/proc/self/task'):
                    access = 2
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    checked(LIBC.syscall(445, rules, 1, c.byref(Rule(access, fd)), 0))
                finally:
                    os.close(fd)
        checked(LIBC.prctl(38, 1, 0, 0, 0))
        checked(LIBC.syscall(446, rules, 0))
    finally:
        os.close(rules)
    for path in denied:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except PermissionError:
            continue
        os.close(fd)
        raise PermissionError(f'expected denial {path}')
    return dict(abi=abi, denied=[str(p) for p in denied], pid=os.getpid())


def indices(reg):
    import numpy as np
    paths = sorted(REPO / p for p in reg['pins'] if p.endswith('.npy'))
    need(len(paths) == 4, 'index count')
    result = {}
    for d, path in enumerate(paths):
        need(path.name.endswith(f'_{d}.npy') and sha(path) == reg['pins'][str(path.relative_to(REPO))],
             'index identity')
        arr = np.load(path, allow_pickle=False)
        need(arr.ndim == 1 and arr.dtype.kind in 'iu'
             and arr.size == reg['inputs']['graphs_by_domain'][str(d)], 'index shape')
        result[d] = sorted(arr.tolist())
    need(sorted(sum(result.values(), [])) == list(range(reg['inputs']['graphs'])), 'partition')
    return result


def label_path(spec):
    return Path(spec['raw_root']) / (spec['tu_dataset'] + '_graph_labels.txt')


def split_labels(path, gids, count):
    """Scan delimiters only outside this source, decode only authorized rows."""
    need(gids == sorted(set(gids)) and gids and 0 <= gids[0] <= gids[-1] < count, 'label IDs')
    selected, values = set(gids), []
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        start = 0
        for i in range(count):
            need(start < len(mm), 'short label file')
            end = mm.find(b'\n', start)
            if end == -1:
                end = len(mm)
            if i in selected:
                values.append(int(mm[start:end]))
            start = end + 1
        need(start >= len(mm), 'long label file')
    classes = sorted(set(values))
    need(len(classes) == 2, 'binary source required')
    return dict(gids=gids, classes=classes, y=[int(v == classes[1]) for v in values])


def split_graphs(spec, index):
    root = Path(spec['raw_root'])
    name = spec['tu_dataset']
    fields = spec['continuous_node_fields']
    indicator, edges = name + '_graph_indicator.txt', name + '_A.txt'
    allowed = {indicator, edges, spec['node_type_field'], *fields}
    need(len(fields) <= 1 and allowed == set(spec['raw_sha256'])
         and label_path(spec).name not in allowed, 'registered schema')
    for file, pin in spec['raw_sha256'].items():
        need(sha(root / file) == pin, f'raw pin {file}')

    def column(file, parse):
        with (root / file).open() as f:
            return [parse(line.strip()) for line in f]

    owners = column(indicator, lambda s: int(s) - 1)
    nodes = column(spec['node_type_field'], int)
    attrs = column(fields[0], lambda v: float(v) if v else None) if fields else [None] * len(nodes)
    need(len(nodes) == len(owners) == len(attrs)
         and all(v is None or math.isfinite(v) for v in attrs), 'node columns')
    graphs = [dict(gid=i, nodes=[], node_ids=[], attr=[], edges=set()) for i in range(spec['graphs'])]
    local = []
    for i, gid in enumerate(owners):
        need(0 <= gid < len(graphs), 'graph ID')
        graph = graphs[gid]
        local.append(len(graph['nodes']))
        graph['node_ids'].append(i + 1)
        graph['nodes'].append(nodes[i])
        graph['attr'].append(attrs[i])
    with (root / edges).open() as stream:
        for row in stream:
            a, b = (int(x) - 1 for x in row.split(','))
            need(0 <= a < len(nodes) and 0 <= b < len(nodes) and owners[a] == owners[b], 'endpoint')
            if a != b:
                graphs[owners[a]]['edges'].add(tuple(sorted((local[a], local[b]))))
    for g in graphs:
        need(g['nodes'], 'empty graph')
        g['edges'] = sorted(g['edges'])
    return {d: [graphs[i] for i in ids] for d, ids in index.items()}
