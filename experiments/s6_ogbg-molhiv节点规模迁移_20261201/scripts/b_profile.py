"""Measure Phase B's actual source epoch and label-free target forward costs."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(ROOT))
from cela.artifacts import digest, read_json
from cela.pipeline import ensemble
from cela.structure import NUM_TOKENS

SEED = 3405
BUDGET_HOURS = 18
K_INFERENCE = 8
K_ADAPT = 4


def atomic(path, writer):
    with NamedTemporaryFile(dir=path.parent, prefix='profile-', suffix=path.suffix, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        writer(name)
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def write_status(path, data):
    def publish(tmp):
        tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    atomic(path, publish)


def target_samples(stage_a, roles):
    with np.load(stage_a / 'data/graphs.npz', allow_pickle=False) as graphs:
        nodes = np.diff(graphs['node_ptr'])
    domains = {f'H{i}': np.load(ROOT / 'data' / f'node_molhiv_{i}.npy', allow_pickle=False).tolist()
               for i in (0, 3)}
    ordered = {}
    for domain, members in domains.items():
        if set(roles[f'{domain}_A']) | set(roles[f'{domain}_H']) != set(members):
            raise ValueError(f'Phase-A target roster does not cover {domain}')
        ordered[domain] = sorted(members, key=lambda gid: (-int(nodes[gid]), gid))
    h0 = domains['H0'][:100]
    largest_h0 = max(domains['H0'], key=lambda gid: int(nodes[gid]))
    if largest_h0 not in h0:
        h0.append(largest_h0)
    largest_h3 = ordered['H3'][:100]
    if nodes[largest_h3[0]] != 222:
        raise ValueError('The largest H3 graph must have 222 nodes')
    samples = {'H3_largest100': largest_h3, 'H0_first100_plus_max': h0}
    for domain in domains:
        for role in ('A', 'H'):
            name = f'{domain}_{role}'
            members = sorted(roles[name], key=lambda gid: (int(nodes[gid]), gid))
            # One median graph in each of eight equal-frequency node-count strata.
            samples[name] = [members[(2 * j + 1) * len(members) // 16] for j in range(8)]
    return samples


def peaks(device):
    return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device))


def start_timer(device):
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def stop_timer(device, start):
    torch.cuda.synchronize(device)
    return dict(seconds=time.perf_counter() - start, **peaks(device))


def summarize(rows):
    seconds = [r['seconds'] for r in rows]
    return dict(graphs=len(rows), mean_seconds=float(np.mean(seconds)),
                median_seconds=float(np.median(seconds)), p95_seconds=float(np.percentile(seconds, 95)),
                max_seconds=max(seconds), min_nodes=min(r['n'] for r in rows), max_nodes=max(r['n'] for r in rows),
                peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows),
                peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in rows))


def format_timing(row):
    return (f"{row['seconds']:.3f}s, peak allocated {row['peak_allocated_bytes'] / 2**20:.1f} MiB, "
            f"reserved {row['peak_reserved_bytes'] / 2**20:.1f} MiB")


def profile(stage_a, out, device):
    from b_model import Dataset, epoch, make_model, traces, validate
    from b_target import forward_graph

    path = out / 'profile.json'
    checkpoint = out / 'epoch1.pt'
    stage_hashes = read_json(stage_a / 'INPUTS.json')
    for entry in ('data/graphs.npz', 'data/roles.json', 'data/source_labels.json'):
        if digest(stage_a / entry) != stage_hashes[entry]:
            raise ValueError(f'Phase-A input changed: {entry}')
    identity = dict(stage_a=str(stage_a), inputs_sha256=digest(stage_a / 'INPUTS.json'),
                    model_sha256=digest(Path(__file__).with_name('b_model.py')),
                    target_forward_sha256=digest(Path(__file__).with_name('b_target.py')), seed=SEED,
                    learning_rate=.001, budget_hours=BUDGET_HOURS, device=str(device))
    if path.exists():
        state = read_json(path)
        if state['identity'] != identity:
            raise ValueError('Profile inputs, model source, device or budget changed')
        if state['status'] == 'complete':
            if digest(checkpoint) != state['epoch1_checkpoint_sha256']:
                raise ValueError('Completed epoch checkpoint has changed')
            print(f'Complete: {path}', flush=True)
            return
    else:
        if checkpoint.exists():
            raise ValueError('Orphaned epoch1.pt has no associated profiling state')
        state = dict(identity=identity, status='running', forwards={}, elapsed_seconds=0.,
            H1_training={'status':'pending'}, H1_validation={'status':'pending'},
            sampling=dict(H3_largest100='descending node count, then ascending graph ID, first 100',
                          H0_first100_plus_max='first 100 in released roster order; append first maximum-node graph if absent',
                          representative='per A/H role, median by (node count,graph ID) of each of eight equal-frequency strata'),
            timing='CUDA-synchronized wall time. Graph loading precedes target timing. Every target graph starts with cleared allocator cache. Peak allocated and reserved are process-local absolute bytes.')
    started = time.perf_counter()
    prior_elapsed = state['elapsed_seconds']
    run_start = out.parent / 'start.json'
    started_unix = read_json(run_start)['started_unix'] if run_start.is_file() else None

    def persist():
        state['elapsed_seconds'] = prior_elapsed + time.perf_counter() - started
        if started_unix is not None:
            state['wall_since_run_start_seconds'] = time.time() - started_unix
        write_status(path, state)

    def progress(stage, **details):
        state.update(status='running', active=dict(stage=stage, **details))
        state.pop('error', None)
        persist()
        if max(state['elapsed_seconds'], state.get('wall_since_run_start_seconds', 0)) >= 3600 * BUDGET_HOURS:
            raise TimeoutError('18-hour profiling and pilot budget reached')

    def report_progress(stage, processed, total, start):
        if processed not in (16, 64, total) and processed % 256:
            return
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        projected = total * elapsed / processed
        progress(stage, processed=processed, total=total, elapsed_seconds=elapsed,
                 projected_full_pass_seconds=projected, **peaks(device))
        print(f'{stage} {processed}/{total}, {elapsed:.1f}s elapsed, projected {projected:.1f}s total', flush=True)

    cuda_started = False
    try:
        progress('device')
        if device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA device is unavailable')
        torch.cuda.set_device(device)
        cuda_started = True
        prop = torch.cuda.get_device_properties(device)
        state['gpu'] = dict(name=prop.name, total_memory_bytes=prop.total_memory,
                            torch_version=str(torch.__version__), cuda=torch.version.cuda)
        ds = Dataset(stage_a)
        samples = target_samples(stage_a, ds.roles)
        state['target_rosters'] = samples
        model = make_model(ds, device).eval()
        types = int(ds.pre['num_edge_types'])
        state['candidate_bond_types'] = types
        # Both requested prediction modes execute on each representative H graph.
        # The zero shift exercises the structural likelihood computation before fitting A.
        timing_fit = ([0.] * NUM_TOKENS, [0] * NUM_TOKENS)
        with torch.inference_mode():
            progress('target_warmup')
            gid = ds.roles['train'][0]
            warm = traces(model, ds.graph(gid), gid, 'predict', 1)
            ensemble(warm, None, None, 0.)
            del warm
            for name, gids in samples.items():
                for count in ((K_INFERENCE, K_ADAPT) if name.endswith('_A') else (K_INFERENCE,)):
                    phase = 'adapt' if count == K_ADAPT else 'predict'
                    key = f'{name}_K{count}'
                    section = state['forwards'].setdefault(key, dict(rows=[], status='running'))
                    fit = timing_fit if name.endswith('_H') else None
                    section['outputs'] = ('adaptation sufficient statistics' if phase == 'adapt' else
                                          'zero and structural (zero shift for timing)' if fit else 'zero')
                    rows = section['rows']
                    if [r['gid'] for r in rows] != gids[:len(rows)]:
                        raise ValueError(f'Resumed target order differs for {key}')
                    for gid in gids[len(rows):]:
                        graph = ds.graph(gid)
                        n = len(graph.x)
                        meta = dict(gid=gid, n=n, m=len(graph.edges), T=types,
                                    initial_typed_candidates=(n * (n - 1) // 2) * types, orders=count)
                        progress('target_forward', subset=key, **meta)
                        start = start_timer(device)
                        result = forward_graph(model, graph, gid, phase, fit)
                        measurement = stop_timer(device, start)
                        if phase == 'adapt' and result[0].shape[0] != count:
                            raise ValueError('Incomplete adaptation statistics')
                        del result, graph
                        rows.append(dict(**meta, **measurement))
                        persist()
                        if len(rows) in (1, len(gids)) or len(rows) % 25 == 0:
                            print(f'{key} {len(rows)}/{len(gids)} gid={gid} n={n}: {format_timing(measurement)}', flush=True)
                    section.update(status='complete', summary=summarize(rows))
                    if name == 'H0_first100_plus_max':
                        section['first100'] = summarize(rows[:100])
                        section['supplemental_max_graph_id'] = rows[100]['gid'] if len(rows) > 100 else None
                    persist()

        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            if saved['identity'] != identity or saved['epoch'] != 1:
                raise ValueError('Unexpected epoch checkpoint for resumed profile')
            model.load_state_dict(saved['model'])
        else:
            progress('H1_training', processed=0, total=len(ds.roles['train']))
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            model.train()
            total = len(ds.roles['train'])
            start = start_timer(device)

            def on_batch(processed):
                report_progress('H1_training', processed, total, start)

            loss = float(epoch(model, ds, opt, 1, on_batch=on_batch))
            train_time = stop_timer(device, start)
            if not math.isfinite(loss):
                raise FloatingPointError('Non-finite H1 epoch loss')
            saved = dict(epoch=1, identity=identity, seed=SEED, model=model.state_dict(), optimizer=opt.state_dict(),
                         loss=loss, preprocessing=ds.pre, epoch_seconds=train_time['seconds'], training=train_time,
                         validation=None, val_seconds=None, validation_roc_auc=None)
            atomic(checkpoint, lambda p: torch.save(saved, p))
            print(f'H1 full training {total} graphs: {format_timing(train_time)}', flush=True)
            del opt
        state['H1_training'] = dict(status='complete', graphs=len(ds.roles['train']), loss=saved['loss'], **saved['training'])
        if saved['validation'] is None:
            progress('H1_validation', total=len(ds.roles['val']))
            model.eval()
            start = start_timer(device)
            def on_graph(processed):
                report_progress('H1_validation', processed, len(ds.roles['val']), start)

            with torch.inference_mode():
                scores, metrics = validate(model, ds, on_graph=on_graph)
            val_time = stop_timer(device, start)
            if len(scores) != len(ds.roles['val']) or not np.isfinite(scores).all():
                raise ValueError('Incomplete or non-finite H1 validation scores')
            saved.update(validation=metrics, validation_scores=scores, validation_roc_auc=float(metrics['roc_auc']),
                         val_seconds=val_time['seconds'], validation_timing=val_time)
            atomic(checkpoint, lambda p: torch.save(saved, p))
            print(f"H1 full validation {len(scores)} graphs: {format_timing(val_time)}", flush=True)
        state['H1_validation'] = dict(status='complete', graphs=len(ds.roles['val']), orders=K_INFERENCE,
                                      metrics=saved['validation'], **saved['validation_timing'])
        estimate = {}
        for name in ('H0_A','H0_H','H3_A','H3_H'):
            k = K_ADAPT if name.endswith('_A') else K_INFERENCE
            mean = state['forwards'][f'{name}_K{k}']['summary']['mean_seconds']
            estimate[name] = dict(graphs=len(ds.roles[name]), orders=k, seconds_per_graph=mean,
                                  projected_seconds=mean * len(ds.roles[name]))
        source_seconds = saved['epoch_seconds'] + saved['val_seconds']
        target_seconds = sum(row['projected_seconds'] for row in estimate.values())
        state['projection'] = dict(targets=estimate, source_training_and_validation_seconds_per_epoch=source_seconds,
            target_trace_and_forward_seconds=target_seconds, earliest_stop_epochs=21, max_epochs=100,
            remaining_seconds_by_total_epoch_count={str(k): (k - 1)*source_seconds + target_seconds for k in (21, 100)},
            excluded='Adaptation fitting, scoring and artifact publication. Each target role estimate uses eight node-count strata. Rare extremes may affect the mean.')
        state.update(status='complete', active=None, epoch1_checkpoint_sha256=digest(checkpoint))
        persist()
        print(f'Completed pressure measurements: {path}', flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        if isinstance(exc, torch.cuda.OutOfMemoryError) or 'out of memory' in str(exc).lower():
            reason = 'oom'
        elif isinstance(exc, TimeoutError):
            reason = 'budget_exhausted'
        elif not cuda_started:
            reason = 'device_unavailable'
        else:
            reason = 'error'
        state.update(status=reason, error=f'{type(exc).__name__}: {exc}')
        active = state['active']
        if cuda_started:
            active.update(**peaks(device))
        if active['stage'] == 'target_forward':
            state['forwards'][active['subset']]['status'] = reason
        elif active['stage'] in ('H1_training', 'H1_validation'):
            state[active['stage']] = dict(active, status=reason)
        persist()
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage-a', type=Path, default=EXP / 'results/a-3405-native')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    source_dir, output_dir = args.stage_a.resolve(strict=True), args.output.resolve()
    if any(output_dir.is_relative_to(p) for p in (source_dir, EXP / 'results/a-3405', EXP / 'results/a-3405-native')):
        raise ValueError('Select a separate Phase-B output directory')
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with (output_dir / 'profile.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        profile(source_dir, output_dir, torch.device(args.device))
