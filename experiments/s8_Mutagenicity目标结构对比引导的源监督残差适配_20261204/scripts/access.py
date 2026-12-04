"""Frozen rosters and purpose-limited TU graph-label byte reads."""
from dataclasses import dataclass
import os
from pathlib import Path

from common import ROOT, S2, S3, S7, S7_RUN, checked, sha, units

S2_SHA = '6d32b7491141c2ca6d993da0f650a22bdcd00a5694076ac4e63d7edb40705352'
S3_SHA = '39dacdf0b61c9f2d4478e41c755b7ac4f148802d3ad3b590f415ed3e93973ba0'
S3_ROSTER_SHA = 'd453cb607ec708750f206f33198f6483adec7b815e1d68ee3a20bb0b25a84a04'
S7_SHA = 'b7fa14218356f64b9719b29c8ba37bbb35b0b88a9eff4f62919e0afb852013c6'
S7_SUMMARY_SHA = '9de0c15019694ad2f4e890ecdeac3d224d57ab7369e4fbd5ae7cbb7a2bd25edb'


@dataclass(frozen=True)
class Archive:
    s2: dict
    inputs: dict
    s3: dict
    s7: dict
    source_domains: dict
    held: frozenset

    @classmethod
    def open(cls):
        s2 = checked(S2 / 'FROZEN.json', S2_SHA)
        s3 = checked(S3 / 'FROZEN.json', S3_SHA)
        s7 = checked(S7 / 'manifest_frozen.json', S7_SHA)
        if s3['roster_sha256'] != S3_ROSTER_SHA or s7['primary_units'] != 70:
            raise ValueError('S3/S7 registration mismatch')
        roster = checked(S3 / 'roster.json', S3_ROSTER_SHA)
        if roster['formal_freeze_sha256'] != S2_SHA:
            raise ValueError('S3 and S2 freeze linkage differs')
        inputs = checked(S2 / 'inputs/inputs.json', s2['inputs_sha256'])
        source_domains = {}
        for split in ('node', 'edge'):
            name = f'mutagenicity_{split}/domains.json'
            source_domains[split] = frozenset(checked(S2 / 'inputs' / name, inputs['files'][name])['1'])
        held = frozenset(roster['roles']['eval']).union(*s2['H'].values())
        if len(held) != 1932 or held.intersection(roster['roles']['fit']):
            raise ValueError('Global H veto roster differs')
        return cls(s2, inputs, roster, s7, source_domains, held)

    def pins(self):
        paths = {S2 / 'FROZEN.json': S2_SHA, S3 / 'FROZEN.json': S3_SHA,
                 S3 / 'roster.json': S3_ROSTER_SHA, S7 / 'manifest_frozen.json': S7_SHA}
        return {str(path.relative_to(ROOT)): digest for path, digest in paths.items()}

    def expected(self, split, case, role):
        if split == 'node' and case == 'S3':
            return self.s3['roles'][{'A': 'fit', 'H': 'eval'}[role]]
        if split in ('node', 'edge') and case in ('P0', 'P2', 'P3'):
            return self.s2[role][f'mutagenicity_{split}/t{case[1:]}']
        raise PermissionError('Unregistered target role')

    def allowed_source(self, split):
        return self.source_domains[split] - self.held

    def raw_label_meta(self):
        return self.s3['raw_label_archive']

    def s7_member(self, path):
        return self.s7['files'][path.relative_to(S7).as_posix()]

    def s7_model(self, track, split, seed):
        path = S7_RUN / 'models' / split / str(seed) / f'{track}.json'
        model = checked(path, self.s7_member(path))
        if (model['track'], model['split'], model['seed']) != (track, split, seed):
            raise ValueError('S7 model role identity mismatch')
        return path, model

    def verify_matrix(self, plan):
        history = {Path(name).stem for name in self.s7['files']
                   if name.startswith('results/run-001/predictions/') and not name.endswith('-S3_alt.json')}
        planned = [unit.name for unit in units(plan)]
        if len(planned) != self.s7['primary_units'] or set(planned) != history:
            raise ValueError('S8 requires the full registered 70-unit matrix')


def _identity(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _records(ids, allowed, meta):
    """Read two registered bytes per permitted graph, with the S7 file identity checks."""
    if len(set(ids)) != len(ids) or any(type(i) is not int or i not in allowed for i in ids):
        raise PermissionError('Attempt to decode out-of-role labels')
    count = meta['graph_count']
    if meta['record_bytes'] != 2 or meta['identity'][2] != 2 * count or any(
            not 0 <= i < count for i in ids):
        raise ValueError('Invalid TU label record layout')
    path = Path(meta['path'])
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        def check_identity():
            if _identity(os.fstat(fd)) != meta['identity'] or _identity(path.stat()) != meta['identity']:
                raise ValueError('TU label archive identity changed')

        check_identity()
        result = {}
        for gid in ids:
            record = os.pread(fd, 2, 2 * gid)
            if record not in (b'0\n', b'1\n'):
                raise ValueError('Unexpected raw TU class')
            result[gid] = record[0] - 48
        check_identity()
        return result
    finally:
        os.close(fd)


def read_source(archive, split, ids):
    """Reject any attempt to read a graph in the global veto roster."""
    return _records(list(ids), archive.allowed_source(split), archive.raw_label_meta())


def read_evaluation(seal, split, case, ids, verified_manifest):
    """Revalidate the entire freeze before granting the registered H roster."""
    from seal import verify_seal

    if not isinstance(verified_manifest, str) or len(verified_manifest) != 64:
        raise PermissionError('Explicit global freeze digest required')
    verify_seal(seal, expected=verified_manifest)
    ids = list(ids)
    expected = seal.archive.expected(split, case, 'H')
    if ids != list(expected):
        raise PermissionError('Evaluation roster/order differs from trusted archive')
    return _records(ids, set(expected), seal.archive.raw_label_meta())


def check_asset_receipt(receipt):
    for name, expected in receipt.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != expected:
            raise ValueError(f'Frozen input changed at {name}')
