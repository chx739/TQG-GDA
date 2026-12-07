"""Isolated A-only label broker with an exact registered query grid."""
from __future__ import annotations

import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

import numpy as np


def _write_record(stream, record):
    raw = (json.dumps(record, separators=(',', ':')) + '\n').encode()
    written = stream.write(raw)
    if written != len(raw):
        raise OSError('Short oracle journal write')
    os.fsync(stream.fileno())


def _broker():
    init = json.loads(sys.stdin.readline())
    path = Path(init['path'])
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    st = os.fstat(fd)
    if stat.S_IMODE(st.st_mode) != 0o600 or not stat.S_ISREG(st.st_mode):
        raise PermissionError('A label file must be a regular 0600 file')
    with os.fdopen(fd, 'rb') as src:
        raw = src.read()
        if sha256(raw).hexdigest() != init['sha256']:
            raise PermissionError('A label digest differs from registration')
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        ids = z['ids'].astype(np.int64)
        labels = z['y'].astype(np.int64)
    allowed = np.asarray(init['allowed'], dtype=np.int64)
    veto = set(map(int, init['veto']))
    if (not np.array_equal(ids, allowed) or labels.shape != ids.shape or not np.isin(labels, (0, 1)).all()
            or set(map(int, ids)) & veto):
        raise PermissionError('A-only label roster or H/S veto is invalid')
    lookup = dict(zip(map(int, ids), map(int, labels), strict=True))
    registrations = init['registrations']
    if len(registrations) != len(set(registrations)):
        raise PermissionError('Duplicate oracle cohort registration')

    journal = Path(init['journal'])
    journal.parent.mkdir(parents=True, exist_ok=True)
    jfd = os.open(journal, os.O_CREAT | os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    journal_lock = os.fdopen(jfd, 'a+b', buffering=0)
    fcntl.flock(jfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jstat = os.fstat(jfd)
    if stat.S_IMODE(jstat.st_mode) != 0o600 or not stat.S_ISREG(jstat.st_mode):
        raise PermissionError('Oracle journal must be a regular 0600 file')
    if journal.stat().st_ino != jstat.st_ino or journal.stat().st_dev != jstat.st_dev:
        raise PermissionError('Oracle journal identity changed')
    dirfd = os.open(journal.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(dirfd)
    finally:
        os.close(dirfd)
    journal_lock.seek(0)
    lines = journal_lock.read().splitlines()
    completed = {}
    pending = None
    for raw_line in lines:
        row = json.loads(raw_line)
        state = row.pop('state')
        if state == 'reserved' and pending is None and set(row) == {'cohort', 'ids'}:
            if row['cohort'] not in registrations or row['ids'] != registrations[row['cohort']]['ids']:
                raise PermissionError('Reservation differs from the exact registered query')
            pending = row
        elif state == 'complete' and pending is not None:
            if ({k: row[k] for k in pending} != pending or set(row) != {'cohort', 'ids', 'labels', 'count', 'pos', 'label_sha256'}):
                raise PermissionError('Incomplete or mismatched oracle transaction')
            key = row['cohort']
            if key in completed or key not in registrations or row['ids'] != registrations[key]['ids']:
                raise PermissionError('Unexpected committed oracle transaction')
            if len(row['labels']) != len(row['ids']) or not all(type(y) is int and y in (0, 1) for y in row['labels']):
                raise PermissionError('Invalid committed oracle answer')
            if row['count'] != len(row['ids']) or row['pos'] != sum(row['labels']) or row['label_sha256'] != init['sha256']:
                raise PermissionError('Committed oracle answer receipt mismatch')
            if row['labels'] != [lookup[i] for i in row['ids']]:
                raise PermissionError('Committed oracle answer differs from authenticated A labels')
            completed[key] = row
            pending = None
        else:
            raise PermissionError('Malformed oracle transaction journal')
    if pending is not None:
        raise PermissionError('Uncertain oracle release after interruption')
    if set(completed) - set(registrations):
        raise PermissionError('Journal contains an unregistered cohort')

    print('READY', flush=True)
    seen = set()
    for line in sys.stdin:
        key, requested = json.loads(line)
        if key not in registrations or key in seen or requested != registrations[key]['ids']:
            raise PermissionError('Query differs from the exact registered cohort')
        if (len(requested) != registrations[key]['budget'] or len(set(requested)) != len(requested)
                or any(type(i) is not int or i not in lookup or i in veto for i in requested)):
            raise PermissionError('Query violates A-only ID or budget registration')
        if key in completed:
            row = completed[key]
            if row['ids'] != requested:
                raise PermissionError('Resume query differs from committed transaction')
            answer = row['labels']
        else:
            current = journal.stat(follow_symlinks=False)
            opened = os.fstat(jfd)
            if ((current.st_dev, current.st_ino) != (jstat.st_dev, jstat.st_ino)
                    or (opened.st_dev, opened.st_ino) != (jstat.st_dev, jstat.st_ino)
                    or stat.S_IMODE(opened.st_mode) != 0o600):
                raise PermissionError('Oracle journal identity or permissions changed')
            reserve = dict(state='reserved', cohort=key, ids=requested)
            _write_record(journal_lock, reserve)
            answer = [lookup[i] for i in requested]
            current = journal.stat(follow_symlinks=False)
            opened = os.fstat(jfd)
            if ((current.st_dev, current.st_ino) != (jstat.st_dev, jstat.st_ino)
                    or (opened.st_dev, opened.st_ino) != (jstat.st_dev, jstat.st_ino)
                    or stat.S_IMODE(opened.st_mode) != 0o600):
                raise PermissionError('Oracle journal identity or permissions changed')
            row = dict(cohort=key, ids=requested, labels=answer, count=len(requested),
                       pos=sum(answer), label_sha256=init['sha256'])
            complete = dict(row, state='complete')
            _write_record(journal_lock, complete)
            completed[key] = row
        seen.add(key)
        print(json.dumps(answer), flush=True)
    if seen != set(registrations):
        raise PermissionError('Incomplete registered query grid')
    journal_lock.close()


class NpzOracleClient:
    """Parent receives only individual query answers from an A-only subprocess."""

    def __init__(self, path, digest, allowed, veto, registrations, journal):
        self.initial = dict(path=str(path), sha256=digest, allowed=list(map(int, allowed)),
                            veto=sorted(map(int, veto)), registrations=registrations, journal=str(journal))

    def __enter__(self):
        self.child = subprocess.Popen([sys.executable, '-B', __file__, '--broker'], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, text=True)
        try:
            self.child.stdin.write(json.dumps(self.initial) + '\n')
            self.child.stdin.flush()
            line = self.child.stdout.readline()
        except BaseException:
            self.abort()
            raise
        if not line.endswith('\n') or line.rstrip('\n') != 'READY':
            self.child.kill()
            self.child.communicate()
            raise PermissionError('A-only oracle failed to authenticate the registered label file')
        return self

    def query(self, key, ids):
        try:
            self.child.stdin.write(json.dumps([key, list(map(int, ids))]) + '\n')
            self.child.stdin.flush()
            line = self.child.stdout.readline()
            if not line.endswith('\n'):
                raise PermissionError('A-only oracle rejected or truncated the registered query')
            return np.asarray(json.loads(line), dtype=np.int64)
        except BaseException:
            self.abort()
            raise

    def abort(self):
        child = getattr(self, 'child', None)
        if child is not None and child.poll() is None:
            child.kill()
        if child is not None:
            child.communicate()

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.abort()
            return False
        self.child.stdin.close()
        try:
            code = self.child.wait(timeout=5)
        except BaseException:
            self.abort()
            raise
        self.child.stdout.close()
        if code and exc_type is None:
            raise PermissionError('A-only oracle did not complete the registered query grid')


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == '--broker':
    try:
        _broker()
    except BaseException as error:
        print(f'BROKER_ERROR {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        raise
