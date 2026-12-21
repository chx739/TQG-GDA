"""Snapshot construction and fail-closed authorization. No credential issuer."""
from multiprocessing import parent_process
import json
import os
from pathlib import Path
import stat
import sys

from dependencies import dependencies, verify_loaded

from config import Plan, ROOT, require
from data import PINS, paths
from storage import digest, encode, sha


def code_files():
    files = [ROOT / 'README.md', ROOT / 'run_graphcpf_v19.sh', ROOT / 'docs/GraphCPF_V19_Design_CN.md']
    for sub in ('src', 'tests', 'configs', 'datasets'):
        files.extend(p for p in (ROOT / sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def snapshot(plan):
    manifest = code_files()
    deps = dependencies()
    verify_loaded(deps)
    spec = plan.specification()
    inputs = {p.name: PINS[p.name] for unit in plan.units for p in paths(plan, unit).values()}
    return dict(snapshot_sha256=sha(encode([manifest, deps, spec])), code_sha256=sha(encode(manifest)),
                data_index_sha256=sha(encode(inputs)), plan=spec, files=manifest, dependencies=deps,
                inputs=inputs, run_id=plan.run_id)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def validate(obj, plan, snap, actions):
    require(isinstance(obj, dict), 'approval must be an object')
    for key in ('approval_id', 'author_session', 'reviewer_session', 'coordinator_signoff', 'user_run_auth'):
        require(nonempty(obj.get(key)), f'missing {key}')
    require(obj['author_session'].casefold() != obj['reviewer_session'].casefold(), 'self-review')
    require(obj.get('primary_key') == 'v19' and obj.get('verdict') == 'PASS', 'primary key or verdict')
    require(obj.get('run_id') == plan.run_id and plan.run_id, 'run_id mismatch')
    for key in ('snapshot_sha256', 'data_index_sha256'):
        require(obj.get(key) == snap[key], f'{key} mismatch')
    for k in ('dataset_shifts', 'allowed_actions', 'checklist_refs'):
        v = obj.get(k)
        require(isinstance(v, list) and v and all(map(nonempty, v)) and len(set(v)) == len(v), f'invalid {k}')
    require(set(obj['dataset_shifts']) == set(plan.units), 'wrong dataset_shifts')
    require(set(actions) <= set(obj['allowed_actions']) <= {'formal', 'score', 'verify'}, 'unauthorized action')
    require(obj.get('profile', plan.profile) == plan.profile, 'wrong profile')


def unique(pairs):
    require(len(pairs) == len(dict(pairs)), 'duplicate approval field')
    return dict(pairs)


# Fixed by the reviewed source, never supplied by the runner. A read-only mount
# must be provisioned externally for UID 0. No signing or approval creation here.
TRUST = Path('/etc/graphcpf-v19')


def trusted_bytes(path):
    require(path.is_absolute() and path.resolve(strict=True) == path, 'unsafe custody path')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) in (0o444, 0o400)
                and info.st_nlink == 1, 'approval must have mode 0444 or 0400')
        require(not os.access(path, os.W_OK, effective_ids=True)
                and not os.access(path.parent, os.W_OK, effective_ids=True), 'writable approval or parent')
        require(path.parent.parent == TRUST and info.st_uid == 0, 'untrusted approval root or issuer')
        for directory in (TRUST, path.parent):
            st = directory.stat()
            require(st.st_uid == 0 and not st.st_mode & 0o022 and
                    not os.access(directory, os.W_OK, effective_ids=True), 'replaceable trust directory')
        if os.geteuid() == 0:
            # Root cannot remount this tree: single_thread rejects CAP_SYS_ADMIN.
            mounts = Path('/proc/self/mountinfo').read_text().splitlines()
            require(any(line.split()[4] == str(TRUST) and 'ro' in line.split()[5].split(',')
                        for line in mounts) and os.statvfs(path).f_flag & os.ST_RDONLY, 'read-only mount required')
        else:
            require(all(p.stat().st_uid == 0 and not os.access(p, os.W_OK, effective_ids=True)
                        for p in TRUST.parents), 'replaceable custody ancestor')
        raw = stream.read()
        require(os.path.samestat(info, path.stat()), 'changed approval path')
    return raw


def custody(plan, name):
    return TRUST / plan.run_id / name


def identities(obj):
    fields = ('author_session', 'reviewer_session', 'runner_session', 'coordinator_session')
    require(all(nonempty(obj.get(f)) for f in fields), 'missing session identity')
    author, reviewer, runner, coordinator = (obj[k].casefold() for k in fields)
    require(author != reviewer and {author, reviewer}.isdisjoint({runner, coordinator}),
            'independent author, reviewer and operator required')
    require(obj['runner_session'] == os.getenv('RUNNER_SESSION')
            and type(obj.get('runner_uid')) is int and obj['runner_uid'] == os.geteuid(),
            'wrong runner identity')


def approve(plan, snap, actions):
    value = os.getenv('APPROVAL_JSON')
    require(value, 'missing APPROVAL_JSON')
    path = Path(value)
    require(not any(path.is_relative_to(p) for p in (plan.repo, plan.work, plan.receipts, plan.data)),
            'external approval required')
    require(path == custody(plan, 'approval.json'), 'untrusted approval path')
    raw = trusted_bytes(path)
    obj = json.loads(raw, object_pairs_hook=unique)
    validate(obj, plan, snap, actions)
    identities(obj)
    # The independent custodian pins the exact reviewed bytes and evidence references.
    grant = json.loads(trusted_bytes(custody(plan, 'grant.json')), object_pairs_hook=unique)
    fields = ('run_id', 'approval_id', 'author_session', 'reviewer_session', 'runner_session',
              'coordinator_session', 'runner_uid', 'coordinator_signoff', 'user_run_auth', 'checklist_refs')
    expected = {k: obj[k] for k in fields}
    expected.update(approval_sha256=sha(raw), repo=str(plan.repo), data=str(plan.data), out=str(plan.out))
    require(encode(grant) == encode(expected), 'custodian grant mismatch')
    return sha(raw)


def binding(snap, approval):
    return {k: snap[k] for k in ('run_id', 'snapshot_sha256', 'data_index_sha256')} | dict(approval=approval)


def scope(plan, role, unit, source, target):
    require(unit in plan.units, 'unapproved unit')
    require(type(source) is int and type(target) is int, 'domain type')
    if role in ('score', 'verify', 'prepare-graphs'):
        require((source, target) == (-1, -1), 'unexpected domain')
    elif role in ('prepare-source', 'source'):
        require(source in range(4) and target == -1, 'invalid source')
    else:
        require(role == 'adapt' and source in range(4) and target in range(4)
                and source != target, 'invalid role or direction')
    return role if role in ('score', 'verify') else 'formal'


def request(plan, role, unit, source, target, payload):
    action = scope(plan, role, unit, source, target)
    return dict(action=action, role=role, unit=unit, source=source, target=target,
                payload=sha(encode(payload)), run_id=plan.run_id, units=list(plan.units))


def authorize(plan, req, ticket):
    """Consume one parent-only dispatch, revalidate the independent grant before role I/O."""
    from landlock import single_thread
    parent = parent_process()
    require(parent is not None and ticket is not None and parent.is_alive(), 'missing live parent dispatch')
    single_thread()
    with ticket:
        require(ticket.readable and not ticket.writable and ticket.poll(5), 'no role ticket')
        message = json.loads(ticket.recv_bytes(8192), object_pairs_hook=unique)
    require(message['scheduler'] == parent.pid and message['request'] == req, 'wrong role dispatch')
    argv = Path(f'/proc/{parent.pid}/cmdline').read_bytes().split(b'\0')
    require(len(argv) >= 5 and argv[1:4] == [b'-B', b'-s', os.fsencode(ROOT / 'src/cli.py')]
            and Path(f'/proc/{parent.pid}/exe').resolve() == Path(sys.executable).resolve(),
            'untrusted launcher')
    command = argv[4].decode()
    stage = req['action']
    require(command in ('all', 'run' if stage == 'formal' else stage), 'wrong parent action')
    require(type(plan) is Plan and plan == Plan.current(), 'plan differs from launch')
    snap = snapshot(plan)
    actual = binding(snap, approve(plan, snap, [stage]))
    require(message['identity'] == actual, 'changed authorization')
    return snap, actual, command
