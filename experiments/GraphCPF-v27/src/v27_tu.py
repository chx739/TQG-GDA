"""V22.1 TU role boundary adapted for V27. All guards run before opening data."""
import ctypes as c
import math
import mmap
import os
from pathlib import Path
import sys

from v27_protocol import ROOT, need, sha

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
    runtime = [Path(sys.prefix), ROOT / 'src', ROOT / 'configs']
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
    indicator, edges = name + '_graph_indicator.txt', name + '_A.txt'
    allowed = {indicator, edges, name + '_node_labels.txt'}
    need(not spec['continuous_node_fields'] and allowed == set(spec['raw_sha256'])
         and spec['node_type_field'] == name + '_node_labels.txt', 'input schema')
    for file, pin in spec['raw_sha256'].items():
        need(sha(root / file) == pin, f'raw pin {file}')

    def column(file):
        with (root / file).open() as f:
            return [int(line) for line in f]

    owners = [v - 1 for v in column(indicator)]
    nodes = column(spec['node_type_field'])
    need(len(nodes) == len(owners), 'node count')
    graphs = [dict(gid=i, nodes=[], edges=set()) for i in range(spec['graphs'])]
    local = []
    for gid, node in zip(owners, nodes, strict=True):
        need(0 <= gid < len(graphs), 'graph id')
        graph = graphs[gid]
        local.append(len(graph['nodes']))
        graph['nodes'].append(node)
    with (root / edges).open() as stream:
        for row in stream:
            a, b = (int(x) - 1 for x in row.split(','))
            need(0 <= a < len(nodes) and 0 <= b < len(nodes) and owners[a] == owners[b], 'edge')
            if a != b:
                graphs[owners[a]]['edges'].update([(local[a], local[b]), (local[b], local[a])])
    for g in graphs:
        need(g['nodes'], 'empty graph')
        g['edges'] = sorted(g['edges'])
    return {d: [graphs[i] for i in ids] for d, ids in index.items()}
