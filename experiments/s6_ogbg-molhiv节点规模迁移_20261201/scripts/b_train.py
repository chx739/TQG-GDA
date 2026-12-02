"""Continue the fully measured first source epoch under the 18-hour S6B budget."""
import argparse
import fcntl
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import torch

from b_model import Dataset, epoch, make_model, validate
from cela.artifacts import digest, read_json, write_json


def cpu_weights(model):
    return {name: param.detach().cpu().clone() for name, param in model.state_dict().items()}


def save_checkpoint(path, value):
    with NamedTemporaryFile(dir=path.parent, prefix="source-", suffix=".pt", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open("wb") as stream:
            torch.save(value, stream)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def train(stage_a, run, device):
    profile = read_json(run / 'profile/profile.json')
    plan_file = Path(__file__).resolve().parents[1] / 'configs/phase_b.json'
    plan = read_json(plan_file)
    start = read_json(run / 'start.json')
    if (start['time_limit_hours'] != plan['time_limit_hours'] or profile['status'] != 'complete'
            or digest(run / 'profile/epoch1.pt') != profile['epoch1_checkpoint_sha256']
            or profile['identity']['model_sha256'] != digest(Path(__file__).with_name('b_model.py'))):
        raise ValueError('A valid completed pressure run matching this model is required')
    deadline = start['started_unix'] + plan['time_limit_hours'] * 3600
    projection = profile['projection']
    # Both domains may run concurrently on distinct GPUs. Use the slower domain
    # plus 25% and 10 minutes for solver, independent validation replay and scoring.
    targets = projection['targets']
    downstream = max(sum(targets[domain+role]['projected_seconds'] for role in ('_A','_H'))
                     for domain in ('H0','H3')) * 1.25 + 600 + profile['H1_validation']['seconds']
    source_seconds = projection['source_training_and_validation_seconds_per_epoch']
    out = run / 'models/cela'
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(plan=digest(plan_file), first_epoch=profile['epoch1_checkpoint_sha256'],
                    device=str(device), training_code=digest(Path(__file__)))
    receipt = out / 'source.json'
    if receipt.exists():
        r = read_json(receipt)
        if r['identity'] != identity or r['checkpoint_sha256'] != digest(out/'selected.pt'):
            raise ValueError('Source receipt or selected checkpoint changed')
        return
    gate_path = run / 'profile/resource-decision.json'
    if not gate_path.exists():
        remaining = deadline - time.time()
        gate = dict(hours=plan['time_limit_hours'], remaining_seconds=remaining,
                    reserve_for_deployment_seconds=downstream, per_source_epoch_seconds=source_seconds,
                    minimum_remaining_seconds=20 * source_seconds + downstream,
                    maximum_remaining_seconds=99 * source_seconds + downstream,
                    eligible=20 * source_seconds + downstream <= remaining)
        write_json(gate_path, gate)
    gate = read_json(gate_path)
    if not gate['eligible']:
        raise TimeoutError('Even the earliest protocol-eligible selection plus deployment exceeds the budget')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    ds = Dataset(stage_a)
    model = make_model(ds, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=plan['source']['lr'])
    latest = out / 'latest.pt'
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError('Incompatible source continuation')
    else:
        first = torch.load(run/'profile/epoch1.pt', map_location='cpu', weights_only=False)
        row = dict(epoch=1, loss=first['loss'], train_seconds=first['epoch_seconds'],
                   validation_seconds=first['val_seconds'], **first['validation'])
        state = dict(identity=identity, epoch=1, model=first['model'], optimizer=first['optimizer'],
                     best_epoch=1, best_model=first['model'], history=[row])
    model.load_state_dict(state.pop('model'))
    optimizer.load_state_dict(state.pop('optimizer'))
    cfg = plan['source']
    for number in range(state['epoch'] + 1, cfg['epochs'] + 1):
        if state['epoch'] - state['best_epoch'] >= cfg['patience']:
            break
        history = state['history']
        recent = history[-3:]
        typical = sum(r['train_seconds']+r['validation_seconds'] for r in recent)/len(recent)
        # A newly improved source epoch restarts patience. Never select a
        # partially trained endpoint just because the wall clock ran out.
        earliest = min(cfg['epochs'], state['best_epoch'] + cfg['patience'])
        if time.time() + max(1, earliest-state['epoch'])*typical + downstream > deadline:
            raise TimeoutError('Insufficient remaining wall time for genuine source selection and both target domains')
        t = time.monotonic()
        loss = epoch(model, ds, optimizer, number)
        trained = time.monotonic()
        _, metrics = validate(model, ds)
        end = time.monotonic()
        if not math.isfinite(loss) or not all(math.isfinite(metrics[k]) for k in ('roc_auc','classification_nll')):
            raise FloatingPointError('Nonfinite H1 training or validation')
        best = history[state['best_epoch']-1]
        history.append(dict(epoch=number, loss=loss, train_seconds=trained-t,
                            validation_seconds=end-trained, **metrics))
        if metrics['roc_auc'] > best['roc_auc']:
            state.update(best_epoch=number, best_model=cpu_weights(model))
        state.update(epoch=number)
        save_checkpoint(latest, dict(state, model=model.state_dict(), optimizer=optimizer.state_dict()))
        print(f"Epoch {number} source validation ROC-AUC {metrics['roc_auc']:.6f} best {state['best_epoch']} train {trained-t:.1f}s val {end-trained:.1f}s", flush=True)
    best = state['history'][state['best_epoch']-1]
    selected = out/'selected.pt'
    save_checkpoint(selected, dict(model=state['best_model'], selected_epoch=state['best_epoch'],
                                   validation_roc_auc=best['roc_auc'], identity=identity))
    write_json(receipt, dict(identity=identity, epochs=state['epoch'], selected_epoch=state['best_epoch'],
                             validation=best, history=state['history'], checkpoint_sha256=digest(selected),
                             train_graphs=len(ds.roles['train']), validation_graphs=len(ds.roles['val'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-a', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.run.resolve().is_relative_to(args.stage_a.resolve()):
        raise ValueError('Phase B needs its own output directory')
    torch.set_num_threads(1)
    with (args.run / 'source.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args.stage_a, args.run, torch.device(args.device))
