"""Isolated, registered A-only transactions for both frozen asset formats."""
from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    sys.pycache_prefix = '/dev/null'

from s13b_io import (EXP, canonical_path, check_digest, check_private, digest, install_frozen_imports,
                    encode, load_registered, private_file, sync_dir)


def receipt_channel(path, expected, cohort_names):
    return dict(kind='frozen_a_receipts', path=str(path), sha256=expected, cohorts=cohort_names)


def npz_channel(path, expected, ids):
    return dict(kind='a_npz', path=str(path), sha256=expected, ids=list(map(int, ids)))


@contextmanager
def granted_reader(channel, grant, registration):
    import numpy as np
    from s11b_v2_oracle import load_journal

    allowed = frozenset(i for row in registration for i in row['first'])
    kind = channel['kind']
    if kind not in ('a_npz', 'frozen_a_receipts'):
        raise PermissionError('Unknown A-only label channel')
    path = Path(channel['path'])
    with private_file(path, os.O_RDONLY) as stream:
        before = check_private(path, stream)
        raw = stream.read()
        after = check_private(path, stream)
        if (before.st_mtime_ns, before.st_ctime_ns) != (after.st_mtime_ns, after.st_ctime_ns):
            raise PermissionError('Authenticated A file changed while reading')
    check_digest(digest(raw), channel['sha256'], path)
    if kind == 'a_npz':
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            if sorted(archive.zip.namelist()) != ['ids.npy', 'y.npy']:
                raise PermissionError('Unexpected isolated A label fields')
            ids = archive['ids']
            if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or ids.tolist() != channel['ids']
                    or len(set(ids.tolist())) != len(ids) or not allowed <= set(ids.tolist())):
                raise PermissionError('Isolated A roster differs from the grant before label decoding')
            labels = archive['y']
        if labels.shape != ids.shape or not np.isin(labels, [0, 1]).all():
            raise PermissionError('Invalid binary isolated A labels')
        lookup = {int(i): int(y) for i, y in zip(ids, labels, strict=True) if i in allowed}
    else:
        historical = {}
        for row in load_journal(BytesIO(raw)):
            key = (row['query'], row['round'])
            if (key in historical or any(type(i) is not int for i in row['ids'])
                    or not set(row['ids']) <= grant.allowed or len(set(row['ids'])) != len(row['ids'])):
                raise PermissionError('Frozen A receipts contain an invalid or vetoed transaction')
            historical[key] = row
        names = channel['cohorts']
        if set(names) != {row['key'] for row in registration} or len(set(names.values())) != len(names):
            raise PermissionError('Frozen A receipt cohort mapping differs from the preregistration')
        lookup = {}
        for request in registration:
            row = historical.get((names[request['key']], 0))
            if row is None or row['ids'] != request['first']:
                raise PermissionError('Frozen A receipt does not match the registered cohort')
            for gid, label in zip(row['ids'], row['labels'], strict=True):
                if lookup.setdefault(gid, label) != label:
                    raise PermissionError('Frozen A receipts disagree on a repeated graph')
        del historical
    del raw

    def read(request):
        if len(set(request)) != len(request) or any(type(i) is not int or i not in allowed for i in request):
            raise PermissionError('Out-of-grant A label record')
        return np.asarray([lookup[i] for i in request], dtype=np.int8)

    yield read


def _authorize(init):
    from s11b_v2_oracle import Grant, QueryLedger

    grant = Grant(*(frozenset(v) for v in init['grants']))
    registration = init['registration']
    if any(set(row) != {'key', 'rounds', 'first'} or len(row['rounds']) != 1 for row in registration):
        raise PermissionError('S13b requires the exact one-round cohort registration')
    ledger = QueryLedger(grant, registration)
    channel = init['channel']
    if channel['kind'] == 'a_npz':
        ids = channel['ids']
        if (any(type(i) is not int for i in ids) or len(set(ids)) != len(ids)
                or set(ids) != grant.a or grant.allowed != grant.a):
            raise PermissionError('Isolated channel must contain only the complete, unvetoed A roster')
    return grant, registration, ledger, channel


def audit_answers(init, expected):
    grant, registration, _, channel = _authorize(init)
    with granted_reader(channel, grant, registration) as read:
        answers = {row['key']: read(row['first']).tolist() for row in registration}
    check_digest(digest(encode(answers)), expected, 'committed A answers')


def broker(init):
    from s11b_v2_oracle import append_event, load_journal

    grant, registration, ledger, channel = _authorize(init)
    journal = canonical_path(Path(init['root']), init['journal'])
    with private_file(journal, os.O_CREAT | os.O_RDWR | os.O_APPEND, lock=True) as log:
        os.fsync(log.fileno())
        parent = journal.parent
        while parent != Path(init['root']):
            sync_dir(parent)
            parent = parent.parent
        sync_dir(parent)
        for row in load_journal(log):
            ledger.commit(row)
        with granted_reader(channel, grant, registration) as read:
            if ledger.labels:
                ids = sorted(ledger.labels)
                if read(ids).tolist() != [ledger.labels[i] for i in ids]:
                    raise PermissionError('Recovered commits differ from authenticated A labels')
            print('READY', flush=True)
            count = 0
            for line in sys.stdin:
                key, round_number, ids = json.loads(line)
                ledger.verify_request(key, round_number, ids)
                step = (key, round_number)
                if count >= len(ledger.schedule) or ledger.schedule[count] != step:
                    raise PermissionError('Query reordered, reused, or skipped a registered transaction')
                check_private(journal, log)
                row = ledger.entries.get(step)
                if row is None:
                    request = dict(query=key, round=round_number, ids=ids)
                    append_event(log, request, 'reserved')
                    row = dict(request, labels=read(ids).tolist())
                    ledger.commit(row)
                    check_private(journal, log)
                    append_event(log, row, 'complete')
                check_private(journal, log)
                count += 1
                print(json.dumps(row['labels']), flush=True)
            if count != len(ledger.schedule):
                raise PermissionError('Incomplete registered active query grid')


def _command():
    return [sys.executable, '-B', __file__]


def audit_in_subprocess(registrations):
    """Receive a commitment verdict while keeping A-channel labels in the broker."""
    request = ''.join(json.dumps(row) + '\n' for row in registrations)
    child = subprocess.run([*_command(), '--audit'],
                           input=request, stdout=subprocess.PIPE, text=True)
    if child.returncode != 0 or child.stdout != 'AUDITED\n':
        raise PermissionError('Committed A answers differ from the authenticated active-label channels')


class OracleClient:
    """Send registered cohort transactions to a fresh A-only subprocess."""

    def __init__(self, channel, grant, registration, journal, root, *, unit=None):
        self.init = dict(channel=channel, grants=[sorted(v) for v in (grant.a, grant.held, grant.source)],
                         registration=registration, journal=journal.relative_to(root).as_posix(),
                         root=str(root.resolve()), unit=unit)
        self.child = None

    def _exchange(self, message):
        try:
            print(json.dumps(message), file=self.child.stdin, flush=True)
            line = self.child.stdout.readline()
        except (OSError, ValueError) as error:
            raise PermissionError('A-only broker rejected the transaction') from error
        if not line.endswith('\n'):
            raise PermissionError('A-only broker rejected or truncated the transaction')
        return line.rstrip('\n')

    def __enter__(self):
        self.child = subprocess.Popen(_command(), stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, text=True)
        try:
            if self._exchange(self.init) != 'READY':
                raise PermissionError('A-only broker did not authenticate its grant')
        except BaseException:
            self.abort()
            raise
        return self

    def query(self, name, round_number, ids):
        import numpy as np

        return np.asarray(json.loads(self._exchange([name, round_number, ids])), dtype=np.int8)

    def abort(self):
        if self.child.poll() is None:
            self.child.kill()
        self.child.communicate()

    def __exit__(self, exc_type, *_):
        if exc_type is not None:
            self.abort()
            return
        self.child.stdin.close()
        try:
            if self.child.wait(timeout=10):
                raise PermissionError('A-only broker did not complete its registered grid')
        finally:
            if self.child.poll() is None:
                self.child.kill()
                self.child.wait()
            self.child.stdout.close()


def serve(argv, authorize):
    if argv == ['--audit']:
        for line in sys.stdin:
            init, expected = json.loads(line)
            authorize(init)
            audit_answers(init, expected)
        print('AUDITED', flush=True)
    elif not argv:
        init = json.loads(sys.stdin.readline())
        authorize(init)
        broker(init)
    else:
        raise SystemExit('Unknown A-only broker mode')


def authorize_frozen_request(init, registry):
    unit = init['unit']
    channel, grant, schedule = registry.oracle_registration(unit)
    ordered_grants = [sorted(v) for v in (grant.a, grant.held, grant.source)]
    if (init['channel'] != channel or init['grants'] != ordered_grants
            or init['registration'] != schedule or Path(init['root']) != EXP
            or init['journal'] != f'results/blind/{unit}/oracle.jsonl'):
        raise PermissionError('Oracle request differs from the independent frozen channel, roster, or schedule')
    init.update(channel=channel, grants=ordered_grants, registration=schedule)


if __name__ == '__main__':
    plan = load_registered()
    install_frozen_imports(plan)
    from s13b_registry import Registry

    registry = Registry(plan, oracle_only=True)
    serve(sys.argv[1:], lambda init: authorize_frozen_request(init, registry))
