"""Two-byte label channels and transactional A-only query budgets."""
from dataclasses import dataclass, field
import fcntl
import gzip
import json
from hashlib import file_digest
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np


def identity(stat):
    return (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)


@dataclass(frozen=True)
class LabelSpec:
    path: Path
    sha256: str
    count: int
    compressed: bool
    registered_identity: tuple | None=None


@dataclass(frozen=True)
class Grant:
    a: frozenset
    held: frozenset
    source: frozenset
    allowed: frozenset = field(init=False)

    def __post_init__(self):
        object.__setattr__(self,'allowed',self.a-self.held-self.source)


class LabelFile:
    """Authenticate bytes without exposing records, then read granted offsets.

    The gzip decoder may internally expand skipped bytes while seeking. Only
    two bytes at a whitelisted record offset are returned to this reader.
    """
    def __init__(self,spec,allowed):
        self.spec=spec
        self.allowed=frozenset(allowed)
        if any(type(g) is not int or not 0<=g<spec.count for g in self.allowed):
            raise PermissionError('Invalid physical label grant')

    def __enter__(self):
        try:
            self.stream=os.fdopen(os.open(self.spec.path,os.O_RDONLY|os.O_NOFOLLOW),'rb',buffering=0)
        except OSError as error:
            raise PermissionError('Cannot open registered label archive') from error
        try:
            self._identity=identity(os.fstat(self.stream.fileno()))
            if (self.spec.registered_identity is not None and self._identity!=self.spec.registered_identity):
                raise PermissionError('TU label file identity changed')
            if file_digest(self.stream,'sha256').hexdigest()!=self.spec.sha256:
                raise PermissionError('Raw label SHA-256 differs from registration')
            fd=self.stream.fileno()
            size=self._identity[2]
            if self.spec.compressed and size<18:
                raise PermissionError('Incomplete gzip label archive')
            length=struct.unpack('<I',os.pread(fd,4,size-4))[0] if self.spec.compressed else size
            if length!=2*self.spec.count:
                raise PermissionError('Label archive is not registered fixed-width binary records')
            self._check()
            return self
        except BaseException:
            self.stream.close()
            raise

    def __exit__(self,*exc):
        self.stream.close()

    def _check(self):
        if (self.stream.closed or identity(os.fstat(self.stream.fileno()))!=self._identity
                or identity(self.spec.path.stat())!=self._identity):
            raise PermissionError('Label archive changed after authentication')

    def read(self,ids):
        ids=tuple(ids)
        if any(type(i) is not int or i not in self.allowed for i in ids) or len(ids)!=len(set(ids)):
            raise PermissionError('Out-of-grant label record')
        out={}
        self._check()
        def add(i,record):
            if record not in (b'0\n',b'1\n'):
                raise PermissionError('Invalid registered binary label record')
            out[i]=record[0]-48
        if self.spec.compressed:
            self.stream.seek(0)
            with gzip.GzipFile(fileobj=self.stream) as stream:
                for i in sorted(ids):
                    stream.seek(2*i)
                    add(i,stream.read(2))
        else:
            fd=self.stream.fileno()
            for i in ids:
                add(i,os.pread(fd,2,2*i))
        self._check()
        return np.asarray([out[i] for i in ids],dtype=np.int8)


class ActiveOracle:
    """One registered budget and method/seed transaction. Each round is single-use."""
    def __init__(self,grant,reader,k,rounds=None,name=None):
        self.grant=grant
        self.reader=reader
        self.name=name
        self.k=k
        self.rounds=(k,) if rounds is None else tuple(rounds)
        self.seen=set()
        self.audit=[]
        if k<1 or not self.rounds or min(self.rounds)<1 or sum(self.rounds)!=k or k>len(grant.allowed):
            raise PermissionError('Invalid active-label budget')

    def query(self,ids):
        ids=tuple(ids)
        at=len(self.audit)
        if at>=len(self.rounds) or len(ids)!=self.rounds[at]:
            raise PermissionError('Query must match one remaining registered round budget')
        if any(type(g) is not int or g not in self.grant.allowed for g in ids):
            raise PermissionError('Requested ID is outside A or vetoed by H/S')
        if len(set(ids))!=len(ids) or self.seen.intersection(ids):
            raise PermissionError('Duplicate query within the active budget')
        y=self.reader.read(ids) if self.name is None else self.reader.query(self.name,at,list(ids))
        if y.shape!=(len(ids),) or not np.isin(y,[0,1]).all():
            raise PermissionError('Invalid response from registered label channel')
        self.audit.append(dict(ids=list(ids),positives=int(y.sum())))
        self.seen.update(ids)
        return y


def load_journal(stream):
    """Recover completed transactions. An uncertain release must stop."""
    receipts=[]
    pending=None
    for line in stream:
        if not line.endswith(b'\n'):
            raise PermissionError('Truncated active-label journal, transaction state is uncertain')
        try:
            row=json.loads(line)
            state=row.pop('state')
            if state=='reserved' and pending is None and set(row)=={'query','round','ids'}:
                pending=row
            elif state=='complete' and pending is not None and set(row)=={'query','round','ids','labels'}:
                if ({k:row[k] for k in pending}!=pending or len(row['ids'])!=len(row['labels'])
                        or any(type(y) is not int or y not in (0,1) for y in row['labels'])):
                    raise PermissionError('Receipt differs from the exact reserved query')
                receipts.append(row)
                pending=None
            else:
                raise PermissionError('Inconsistent active query transaction state')
        except (ValueError,TypeError,KeyError) as error:
            raise PermissionError('Malformed query receipt') from error
    if pending is not None:
        raise PermissionError('Uncertain label release after interruption, refusing physical replay')
    return receipts


def append_event(log,row,state):
    raw=json.dumps(dict(row,state=state),separators=(',',':')).encode()+b'\n'
    if log.write(raw)!=len(raw):
        raise OSError('Incomplete active-label journal write')
    os.fsync(log.fileno())

class QueryLedger:
    """Per-unit immutable first-round registration, plus an append-only label receipt."""
    def __init__(self, grant, registration):
        self.grant = grant
        self.rows = {row['key']:row for row in registration}
        if len(self.rows) != len(registration):
            raise PermissionError('Duplicate query registration')
        self.schedule = [(key,r) for key,row in self.rows.items() for r in range(len(row['rounds']))]
        self.entries = {}
        self.labels = {}
        for key,row in self.rows.items():
            try:
                name,budget,seed=key.split('__')
                k=int(budget.removeprefix('K'))
                if budget!=f'K{k}' or not seed.startswith('R') or int(seed[1:])<0:
                    raise ValueError('Invalid query key')
            except (ValueError,TypeError) as error:
                raise PermissionError('Invalid query registration key') from error
            lengths=[k//2,k-k//2] if name=='ad_2round' else [k]
            if (k<1 or k>len(grant.allowed) or min(lengths)<1
                    or row['rounds']!=lengths or any(type(n) is not int for n in row['rounds'])):
                raise PermissionError('Invalid registered query budget')
            self.verify_request(key,0,row['first'])

    def verify_request(self, key, r, ids):
        if type(r) is not int or (key,r) not in self.schedule:
            raise PermissionError('Unregistered query transaction')
        row = self.rows[key]
        if (len(ids) != row['rounds'][r] or any(type(i) is not int or i not in self.grant.allowed for i in ids)
                or len(set(ids)) != len(ids) or (r == 0 and ids != row['first'])):
            raise PermissionError('Query IDs or budget differ from exact grant')
        if r and ((key,0) not in self.entries or set(ids) & set(self.entries[key,0]['ids'])):
            raise PermissionError('Repeated or premature second-round query')

    def commit(self, row):
        key,r,ids = row['query'],row['round'],row['ids']
        self.verify_request(key,r,ids)
        if len(self.entries) >= len(self.schedule) or (key,r) != self.schedule[len(self.entries)]:
            raise PermissionError('Unexpected query receipt order')
        for gid,label in zip(ids,row['labels'],strict=True):
            if gid in self.labels and self.labels[gid]!=label:
                raise PermissionError('A label differs between registered query receipts')
            self.labels[gid]=label
        self.entries[key,r] = row

    def audit(self):
        if len(self.entries) != len(self.schedule):
            raise PermissionError('Incomplete registered query receipts')
        return {key:[dict(ids=self.entries[key,r]['ids'],positives=sum(self.entries[key,r]['labels']))
                     for r in range(len(row['rounds']))] for key,row in self.rows.items()}


def sync_directories(directory,root):
    directory,root=directory.resolve(),root.resolve()
    if not directory.is_relative_to(root):
        raise PermissionError('Active-label journal is outside its registered run directory')
    while True:
        fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        if directory==root:
            break
        directory=directory.parent


def broker(spec,grant,registration,journal,root):
    # The learning process supplies an unlabeled, already committed first-round
    # schedule. Only this subprocess has a label reader in its runtime state.
    ledger = QueryLedger(grant,registration)
    fd = os.open(journal,os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'rb+',buffering=0) as log:
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise PermissionError('An active-label broker already owns this unit journal') from error
        if os.fstat(log.fileno()).st_mode & 0o077:
            raise PermissionError('Active-label journal permissions are too broad')
        # The registration is already atomically linked by the caller. Flush
        # its directory together with the first journal link and parent dirs
        # before releasing any label, even when a prior worker lost power.
        os.fsync(fd)
        sync_directories(journal.parent,root)
        for row in load_journal(log):
            ledger.commit(row)
        with LabelFile(spec,grant.allowed) as reader:
            print('READY',flush=True)
            at = 0
            for line in sys.stdin:
                key,r,ids = json.loads(line)
                ledger.verify_request(key,r,ids)
                if at >= len(ledger.schedule) or ledger.schedule[at] != (key,r):
                    raise PermissionError('Query reused, skipped or reordered a transaction')
                row = ledger.entries.get((key,r))
                if row is None:
                    request=dict(query=key,round=r,ids=ids)
                    append_event(log,request,'reserved')
                    row=dict(request,labels=reader.read(ids).tolist())
                    ledger.commit(row)
                    append_event(log,row,'complete')
                elif row['ids'] != ids:
                    raise PermissionError('Query does not match its existing receipt')
                at += 1
                print(json.dumps(row['labels']),flush=True)
            if at != len(ledger.schedule):
                raise PermissionError('Active-query session ended below its registered grid')


class OracleClient:
    """Exact query transactions served by a separate label-only subprocess."""
    def __init__(self,spec,grant,registration,journal,*,root=None):
        self.request = [dict(vars(spec),path=str(spec.path)),[sorted(grant.a),sorted(grant.held),sorted(grant.source)],
                        registration,str(journal),str(root if root is not None else journal.parent)]

    def __enter__(self):
        self.child = subprocess.Popen([sys.executable,'-B',__file__],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      text=True)
        try:
            if self.exchange(self.request) != 'READY':
                raise PermissionError('Active-label broker did not authenticate its archive')
        except BaseException:
            self.child.kill()
            self.child.communicate()
            raise
        return self

    def exchange(self,value):
        try:
            print(json.dumps(value),file=self.child.stdin,flush=True)
            return self.child.stdout.readline().rstrip('\n')
        except (OSError,ValueError) as error:
            raise PermissionError('Active-label broker rejected the transaction') from error

    def query(self,name,round_number,ids):
        raw = self.exchange([name,round_number,ids])
        if not raw:
            raise PermissionError('Active-label broker rejected the exact query grant')
        return np.asarray(json.loads(raw),dtype=np.int8)

    def __exit__(self,*exc):
        self.child.stdin.close()
        self.child.stdout.close()
        if self.child.wait() and exc[0] is None:
            raise PermissionError('Active-label broker did not complete its registered grid')


def entrypoint():
    params,sets,registration,journal,root = json.loads(sys.stdin.readline())
    params['path'] = Path(params['path'])
    if params['registered_identity'] is not None:
        params['registered_identity'] = tuple(params['registered_identity'])
    broker(LabelSpec(**params),Grant(*(frozenset(v) for v in sets)),registration,Path(journal),Path(root))


if __name__ == '__main__':
    entrypoint()
