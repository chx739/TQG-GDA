"""Stage-A orchestrator: verify datasets, train GNN backbones on GPU, fit WL, and seal manifest."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import numpy as np

from s12_datasets import prepare_all_datasets
from s12_io import EXP, TORCH_PYTHON, artifact_writer_lock, digest_file, save_json, units, verify_registered_plan, verify_upstream_pins
from s12_wl import prepare_all_wl


def _run_stage_a_locked(plan: dict, exp_dir: Path, *, gpu: str | None = None, force: bool = False,
                        writer_lock_fd: int) -> dict:
    verify_upstream_pins(plan)
    assets_dir = exp_dir / 'results' / 'assets'
    assets_dir.mkdir(parents=True, exist_ok=True)
    plan_path = exp_dir / 'configs' / 'plan.json'
    if 'gpu_physical_id' not in plan or isinstance(plan['gpu_physical_id'], bool):
        raise PermissionError('A physical GPU ID must be explicitly registered in the plan')
    registered_gpu = str(int(plan['gpu_physical_id']))
    physical_gpu = registered_gpu if gpu is None else str(gpu)
    if physical_gpu != registered_gpu:
        raise PermissionError(f'Stage A is frozen to physical GPU {registered_gpu}')
    smi = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True,
    )
    rows = {}
    for line in smi.stdout.splitlines():
        fields = [v.strip() for v in line.split(',')]
        if len(fields) == 5:
            rows[fields[0]] = fields
    if physical_gpu not in rows:
        raise RuntimeError(f'Registered physical GPU {physical_gpu} is unavailable')
    gpu_row = rows[physical_gpu]
    total, used, utilization = map(float, gpu_row[2:])
    apps = subprocess.run(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True,
    )
    if (total <= 0 or used > 512 or utilization > 0
            or any(line.split(',', 1)[0].strip() == gpu_row[1] for line in apps.stdout.splitlines())):
        raise RuntimeError(f'Registered physical GPU {physical_gpu} is not idle: {gpu_row}')

    print('[Stage A] 1/3 Preparing SHA-256 verified datasets & isolated S/A/H labels...', flush=True)
    ds_receipt = prepare_all_datasets(plan, assets_dir)
    dataset_manifest_path = save_json(assets_dir / 'dataset_manifest.json', ds_receipt)
    dataset_manifest_sha = digest_file(dataset_manifest_path)

    print('[Stage A] 2/3 Training GCN/GIN/GINE backbones + inductive TENT on GPU...', flush=True)
    # Recheck immediately before training: dataset preparation may take long enough
    # for another process to occupy the registered device.
    smi = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True,
    )
    fresh_rows = {v[0]: v for line in smi.stdout.splitlines()
                  if len(v := [x.strip() for x in line.split(',')]) == 5}
    if physical_gpu not in fresh_rows or fresh_rows[physical_gpu][1] != gpu_row[1]:
        raise RuntimeError(f'Registered physical GPU {physical_gpu} changed before training')
    _, _, fresh_total, fresh_used, fresh_util = fresh_rows[physical_gpu]
    apps = subprocess.run(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True,
    )
    if (float(fresh_total) <= 0 or float(fresh_used) > 512 or float(fresh_util) > 0
            or any(line.split(',', 1)[0].strip() == gpu_row[1] for line in apps.stdout.splitlines())):
        raise RuntimeError(f'Registered physical GPU {physical_gpu} became occupied before training')
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['CUDA_VISIBLE_DEVICES'] = fresh_rows[physical_gpu][1]
    cmd = [
        str(TORCH_PYTHON), '-B', '-u',
        str(exp_dir / 'scripts' / 's12_gnn.py'),
        '--plan', str(plan_path),
        '--assets-dir', str(assets_dir),
        '--dataset-manifest', str(dataset_manifest_path),
        '--dataset-manifest-sha256', dataset_manifest_sha,
        '--device', 'cuda',
    ]
    if force:
        cmd.append('--force')
    cmd.extend(['--writer-lock-fd', str(writer_lock_fd)])
    subprocess.run(cmd, env=env, check=True, pass_fds=(writer_lock_fd,))

    print('[Stage A] 3/3 Fitting source-only WL models & depth-2 WL operator caches...', flush=True)
    wl_receipt = prepare_all_wl(plan, assets_dir, ds_receipt)

    unit_receipt = {}
    for u in units(plan):
        gnn_path = assets_dir / 'units' / f'{u.name}_gnn.npz'
        if not gnn_path.is_file():
            raise FileNotFoundError(f'Missing Stage-A GNN artifact: {gnn_path}')
        with np.load(gnn_path, allow_pickle=False) as z:
            unit_receipt[u.name] = dict(
                path=gnn_path.relative_to(assets_dir).as_posix(),
                sha256=digest_file(gnn_path),
                val_auc=float(z['val_auc']),
                best_epoch=int(z['best_epoch']),
            )

    manifest = dict(
        gpu=dict(physical_id=int(physical_gpu), uuid=gpu_row[1], logical_id=0),
        datasets=ds_receipt['datasets'],
        dataset_manifest=dict(path='dataset_manifest.json', sha256=dataset_manifest_sha),
        splits=ds_receipt['splits'],
        labels=ds_receipt['labels'],
        wl=wl_receipt,
        units=unit_receipt,
    )
    m_path = save_json(assets_dir / 'stage_a_manifest.json', manifest)
    print(f'[Stage A] Complete. Manifest: {m_path} (sha256={digest_file(m_path)})', flush=True)
    return manifest


def run_stage_a(plan: dict, exp_dir: Path = EXP, *, gpu: str | None = None, force: bool = False) -> dict:
    with artifact_writer_lock(exp_dir, exclusive=True) as writer_lock_fd:
        if Path(exp_dir).resolve() == EXP.resolve():
            verify_registered_plan(exp_dir / 'configs/plan.json', plan)
        if (exp_dir / 'blind_manifest.json').exists():
            raise PermissionError('Stage A is immutable after BLIND FREEZE')
        return _run_stage_a_locked(plan, exp_dir, gpu=gpu, force=force, writer_lock_fd=writer_lock_fd)
