"""Lightweight out-of-repo approval gate for formal class-weight runs (SOP §3.5.4 & §3.5.6)."""
import os
from pathlib import Path

from v20_config import ARM, PRIMARY, code_sha256, data_index_manifest, encode, need, readj, sha


def verify_approval(cfg, action, approval_path=None, check_data=True):
    """Validate coordinator-signed external approval JSON before live data execution/scoring."""
    raw_path = approval_path or os.environ.get('APPROVAL_JSON', '').strip()
    need(bool(raw_path), 'APPROVAL_JSON is required for formal run/score/verify')
    p = Path(raw_path)
    need(p.is_file() and not p.is_symlink(), f'approval must be a regular non-symlink file: {p}')
    rp = p.resolve(strict=True)
    need(not rp.is_relative_to(cfg.repo) and not rp.is_relative_to(cfg.out),
         f'APPROVAL_JSON must reside outside REPO and OUT: {rp}')

    doc = readj(rp)
    req_str = ('approval_id', 'run_id', 'arm', 'primary_key', 'verdict',
               'author_session', 'reviewer_session', 'coordinator_signoff', 'user_run_auth')
    for k in req_str:
        need(isinstance(doc.get(k), str) and len(doc[k].strip()) > 0, f'missing approval field: {k}')

    need(doc['verdict'] == 'PASS', f"approval verdict is not PASS: {doc['verdict']}")
    need(doc['primary_key'] == PRIMARY, f"approval primary_key mismatch: {doc['primary_key']} != {PRIMARY}")
    need(doc['arm'] == ARM, f"approval arm mismatch: {doc['arm']} != {ARM}")
    need(doc['run_id'] == cfg.run_id, f"approval run_id mismatch: {doc['run_id']} != {cfg.run_id}")
    need(doc['author_session'].strip() != doc['reviewer_session'].strip(),
         'self-review is forbidden (author_session == reviewer_session)')

    allowed = doc.get('allowed_actions', [])
    need(isinstance(allowed, list), 'allowed_actions must be a list')
    needed_actions = ['formal', 'score', 'verify'] if action == 'all' else [('formal' if action == 'run' else action)]
    for act in needed_actions:
        need(act in allowed, f'action {act} not permitted by approval allowed_actions={allowed}')

    shifts = doc.get('dataset_shifts', [])
    need(isinstance(shifts, list) and set(cfg.units).issubset(set(shifts)),
         f'units {cfg.units} not covered by approval dataset_shifts={shifts}')

    expected_code = code_sha256()
    need(doc.get('code_sha256') == expected_code,
         f"approval code_sha256 mismatch: {doc.get('code_sha256')} != {expected_code}")

    declared_data = doc.get('data_index_sha256')
    need(isinstance(declared_data, str) and len(declared_data) == 64,
         f'invalid approval data_index_sha256: {declared_data}')
    if check_data:
        expected_data = sha(encode(data_index_manifest(cfg.repo, cfg.data, cfg.units)))
        need(declared_data == expected_data,
             f'approval data_index_sha256 mismatch: {declared_data} != {expected_data}')
    else:
        expected_data = declared_data

    return dict(
        approval_id=doc['approval_id'],
        arm=ARM,
        run_id=cfg.run_id,
        approval_path=str(rp),
        code_sha256=expected_code,
        data_index_sha256=expected_data,
        reviewer_session=doc['reviewer_session'],
    )
