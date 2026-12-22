"""Read-only Linux review boundary shared by public and phased entries."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DISK = Path('/root/autodl-tmp')
DEPS = DISK / 'graphcpf-sota-deps'
SHA = re.compile('[0-9a-f]{64}')
NAME = re.compile('[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False,
                      ensure_ascii=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def put(path, obj):
    with path.open('xb') as stream:
        stream.write(encode(obj))


def snapshot(plan):
    need(platform.system() == 'Linux' and platform.machine() == 'x86_64', 'Linux x86_64')
    files = [REPO / 'scripts/experiment.py', ROOT / 'configs/plan.json']
    for folder, pattern in [('src', '*.py'), ('tests', '*.py'), ('scripts', '*.sh')]:
        files.extend((ROOT / folder).rglob(pattern))
    for name in plan['datasets']:
        path = ROOT / 'datasets' / name / 'plan.json'
        files.append(path)
        d = read(path)
        need(d['dataset'] == name and d['seeds'] == plan['seeds'] and d['K'] == 0
             and d['primary_key'] == plan['primary_key'] and d['units'] == 60
             and d['runner'] == 'scripts/pipeline.sh', 'registration')
        for rel, pin in d['pins'].items():
            file = REPO / rel
            need(file.resolve() == file and file.is_relative_to(REPO) and sha(file) == pin,
                 f'pin mismatch {rel}')
            files.append(file)
    manifest = {}
    for path in sorted(set(files)):
        need(path.resolve() == path and path.is_file(), f'bad path {path}')
        if path.suffix != '.npy':
            need(b'\r' not in path.read_bytes(), f'LF required {path}')
        manifest[str(path.relative_to(REPO))] = sha(path)
    versions = {k: importlib.metadata.version(k) for k in
                ('numpy', 'scipy', 'torch', 'scikit-learn', 'joblib', 'threadpoolctl')}
    versions['python'] = platform.python_version()
    return dict(snapshot=digest(encode(manifest)), files=manifest, versions=versions,
                primary_key=plan['primary_key'], datasets=plan['datasets'])


def external(path):
    need(path.is_absolute() and path.resolve() == path and path.is_relative_to(DISK)
         and not path.is_relative_to(REPO), f'unsafe external path {path}')
    return path


def protected(key):
    path = external(Path(os.environ[key]))
    need(path.is_file() and not path.stat().st_mode & 0o222, f'require read-only {key}')
    raw = path.read_bytes()
    need(digest(raw) == os.environ[key + '_SHA256'], f'untrusted {key}')
    return json.loads(raw), digest(raw)


def approved(doc, spec, dataset, action, session):
    for k in ('approval_id', 'run_id', 'reviewer_session', 'coordinator_signoff',
              'user_run_auth', 'runner_session', 'scorer_session', 'review_evidence',
              'synthetic_tests'):
        need(isinstance(doc[k], str) and doc[k].strip(), k)
    need(re.search(r'[^\s]+:\d+', doc['review_evidence']), 'file:line review evidence')
    need(NAME.fullmatch(doc['run_id']) and doc['verdict'] == 'PASS'
         and doc['authorized'] is True, 'approval or run authorization')
    authors = doc['author_sessions']
    need(isinstance(authors, list) and authors and all(isinstance(s, str) and s.strip()
         for s in authors), 'authors')
    ids = [s.strip().casefold() for s in authors + [doc['reviewer_session'],
           doc['runner_session'], doc['scorer_session'], doc['coordinator_signoff']]]
    need(len(ids) == len(set(ids)), 'role conflict')
    for k in ('datasets', 'primary_key', 'snapshot', 'versions'):
        need(doc[k] == spec[k], f'approval {k}')
    need(dataset in doc['datasets'] and isinstance(doc['allowed_actions'], list)
         and action in doc['allowed_actions'], 'action outside approval')
    need(session == doc['scorer_session' if action in ('score', 'verify', 'automatic')
                        else 'runner_session'], 'unauthorized session')


def released(record, binding, datasets, dataset, freeze):
    for k in ('run_id', 'snapshot', 'approval_sha256', 'coordinator_signoff'):
        need(record[k] == binding[k], f'release mismatch {k}')
    seals = record['freezes']
    need(set(seals) == set(datasets) and len(set(seals.values())) == 6
         and all(SHA.fullmatch(v) for v in seals.values()) and seals[dataset] == freeze,
         'require six distinct complete core+grid freezes')
