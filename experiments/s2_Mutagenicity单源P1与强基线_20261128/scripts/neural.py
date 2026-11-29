"""Independently train and verify the three neural models for one P1 source split."""
from dataclasses import asdict
import fcntl
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from cela import pipeline
from cela.artifacts import digest, read_json, write_json
from cela.data import load_task
from cela.model import make_encoder
from cela.warmup import SourceClassifier, encoder_digest, graph_data
from legacy.s2_20261126.scripts import full_workers, source as trainer


READOUTS = {'gine_sum': 'sum', 'gine_meanmax': 'mean_max_concat'}


def _source_config(cfg, identity):
    opts = pipeline.Settings(**cfg['settings'])
    if opts.backbone != 'pyg_gin_layernorm' or opts.warmup_epochs:
        raise ValueError('P1 requires a randomly initialized per-node LayerNorm GINE backbone')
    if type(cfg['gin_ce_epochs']) is not int or cfg['gin_ce_epochs'] < 1:
        raise ValueError('gin_ce_epochs must be a positive integer')
    manifest = Path(cfg['data']['manifest'])
    roles = read_json(manifest)['roles']
    lineage = dict(source_identity=identity, source_manifest_sha256=digest(manifest),
                   source_training_settings=asdict(opts), gin_ce_epochs=cfg['gin_ce_epochs'])
    return opts, lineage, [str(gid) for role in ('train', 'val') for gid in roles[role]]


def _cela_lineage(lineage, pre, opts):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(opts.seed)
        encoder = make_encoder(opts.backbone, pre['input_dim'], opts.hidden, pre['num_edge_types'], pre['typed_edges'])
    return dict(lineage, method='cela', initialization='random', initial_encoder_sha256=encoder_digest(encoder.state_dict()))


@torch.no_grad()
def _gine_logits(model, data, batch_size):
    model.eval()
    return torch.cat([model(data[start:start + batch_size]).double() for start in range(0, len(data), batch_size)])


def _train_gine(home, opts, epochs, task, method, lineage):
    home.mkdir(exist_ok=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(opts.seed)
        model = SourceClassifier(task.preprocessing, opts.hidden, opts.backbone, READOUTS[method])
    optimizer = torch.optim.Adam(model.parameters(), lr=opts.learning_rate)
    shuffle = torch.Generator().manual_seed(opts.seed)
    state = trainer.resume(home, model, optimizer, shuffle, lineage)
    train, val = ([graph_data(g) for g in task.graphs[r]] for r in ('train', 'val'))
    ys, vy = (task.labels[r] for r in ('train', 'val'))
    for epoch in range(state['epoch'] + 1, epochs + 1):
        started = time.monotonic()
        running = 0.
        model.train()
        for batch in torch.randperm(len(train), generator=shuffle).split(opts.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model([train[i] for i in batch.tolist()]), ys[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite {method} training CE at epoch {epoch}')
            loss.backward()
            if any(p.grad is not None and not p.grad.isfinite().all() for p in model.parameters()):
                raise FloatingPointError(f'nonfinite {method} gradient at epoch {epoch}')
            optimizer.step()
            running += len(batch) * float(loss.detach())
        logits = _gine_logits(model, val, opts.batch_size)
        value = float(F.cross_entropy(logits, vy))
        if not math.isfinite(value):
            raise FloatingPointError(f'nonfinite {method} validation CE at epoch {epoch}')
        record = dict(epoch=epoch, ce=value, train_loss=running / len(train),
                      accuracy=float((logits.argmax(1) == vy).double().mean()), seconds=time.monotonic() - started)
        if value < state['best_ce']:
            state.update(best_ce=value, best_epoch=epoch, best={k: v.detach().clone() for k, v in model.state_dict().items()})
        state['history'].append(record)
        state.update(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     shuffle=shuffle.get_state(), identity=lineage)
        trainer.save(home / 'latest.pt', state, replace=True)
        print(f'{method} EPOCH {record}', flush=True)
    checkpoint = dict(version=1, kind='p1-gine-source', model=state['best'], settings=asdict(opts),
                      preprocessing=task.preprocessing, dataset=task.preprocessing['dataset'],
                      source_ids=[g.id for role in ('train', 'val') for g in task.graphs[role]],
                      best_epoch=state['best_epoch'], validation_ce=[r['ce'] for r in state['history']], **lineage)
    trainer.save(home / 'source.pt', checkpoint)


def _verified(home, opts, epochs, dataset, ids, lineage, *, recover=False):
    path = home / 'source.pt'
    cp = torch.load(path, map_location='cpu', weights_only=True)
    latest = torch.load(home / 'latest.pt', map_location='cpu', weights_only=True)
    if latest['epoch'] != epochs or latest['identity'] != lineage:
        raise ValueError(f'{home.name} optimizer checkpoint has incompatible epoch or identity')
    history = latest['history']
    losses = [row['ce'] for row in history]
    if ([r['epoch'] for r in history] != list(range(1, epochs + 1))
            or not all(math.isfinite(r[k]) for r in history for k in ('ce', 'accuracy', 'seconds', 'train_loss'))):
        raise ValueError(f'invalid {home.name} epoch history')
    best_epoch = 1 + losses.index(min(losses))
    kind = 'cela-source' if home.name == 'cela' else 'p1-gine-source'
    expected = dict(lineage, version=1, kind=kind, settings=asdict(opts), dataset=dataset,
                    best_epoch=best_epoch, validation_ce=losses, source_ids=ids)
    if (latest['best_epoch'] != best_epoch or latest['best_ce'] != min(losses)
            or any(cp.get(k) != v for k, v in expected.items())
            or cp['model'].keys() != latest['best'].keys()
            or any(not torch.equal(t, latest['best'][k]) for k, t in cp['model'].items())):
        raise ValueError(f'{home.name} selected checkpoint differs from source validation selection')
    evidence = dict(lineage, best_epoch=best_epoch, history=history, source_sha256=digest(path))
    history_path = home / 'history.json'
    if recover and not history_path.exists():
        write_json(history_path, evidence)
    if read_json(history_path) != evidence:
        raise ValueError(f'{home.name} history or checkpoint digest differs')
    return cp


def train_neural(cfg, root, identity, workers):
    """Resume each optimizer at an epoch boundary and publish the earliest minimum validation CE."""
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    opts, common, ids = _source_config(cfg, identity)
    dataset = cfg['data']['dataset']
    torch.set_num_threads(1)
    with (root / 'neural.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        task = None
        pre = None
        for method, readout in READOUTS.items():
            home = root / method
            lineage = dict(common, method=method, readout=readout)
            if not (home / 'source.pt').exists():
                if task is None:
                    task = load_task(cfg['data'], roles=('train', 'val'))
                _train_gine(home, opts, cfg['gin_ce_epochs'], task, method, lineage)
            cp = _verified(home, opts, cfg['gin_ce_epochs'], dataset, ids, lineage, recover=True)
            if pre is not None and pre != cp['preprocessing']:
                raise ValueError('GINE source preprocessing differs')
            pre = cp['preprocessing']
        home = root / 'cela'
        lineage = _cela_lineage(common, pre, opts)
        if not (home / 'source.pt').exists():
            try:
                trainer.train(cfg, home, 'cela', None, workers, lineage)
            finally:
                trainer._worker_state = None
        cp = _verified(home, opts, opts.epochs, dataset, ids, lineage, recover=True)
        if pre != cp['preprocessing']:
            raise ValueError('CELA and GINE source preprocessing differs')


def load_neural(cfg, root, identity):
    """Authenticate all three selected checkpoints without opening graph or label sidecars."""
    root = Path(root)
    opts, common, ids = _source_config(cfg, identity)
    dataset = cfg['data']['dataset']
    gines = [_verified(root / method, opts, cfg['gin_ce_epochs'], dataset, ids, dict(common, method=method, readout=readout))
             for method, readout in READOUTS.items()]
    pre = gines[0]['preprocessing']
    cp = _verified(root / 'cela', opts, opts.epochs, dataset, ids, _cela_lineage(common, pre, opts))
    train_ids = read_json(cfg['data']['manifest'])['roles']['train']
    if (pre['fit_ids'] != train_ids or pre != gines[1]['preprocessing'] or pre != cp['preprocessing']
            or not pre['typed_edges']):
        raise ValueError('expected shared typed-edge preprocessing fitted to the registered P1 training IDs')
    model = pipeline.make_model(pre, opts)
    model.load_state_dict(cp['model'], strict=True)
    return cp, model.eval().requires_grad_(False), *gines


@torch.no_grad()
def predict_gine(cp, graphs):
    """Natural log probabilities for complete graphs in caller order, with the selected readout."""
    pre, settings = cp['preprocessing'], cp['settings']
    if ((cp['kind'], cp['version']) != ('p1-gine-source', 1) or cp['method'] not in READOUTS
            or READOUTS[cp['method']] != cp['readout'] or settings['backbone'] != 'pyg_gin_layernorm'):
        raise ValueError('incompatible P1 GINE checkpoint')
    with torch.random.fork_rng(devices=[]):
        model = SourceClassifier(pre, settings['hidden'], settings['backbone'], cp['readout'])
    model.load_state_dict(cp['model'], strict=True)
    if not graphs:
        return torch.empty((0, pre['num_classes']), dtype=torch.float64)
    logits = _gine_logits(model, [graph_data(g) for g in graphs], settings['batch_size'])
    logp = logits.log_softmax(1)
    if not logp.isfinite().all():
        raise FloatingPointError('nonfinite P1 GINE prediction')
    return logp


@torch.no_grad()
def _validation_posterior(index):
    model, graphs, opts = full_workers._state
    graph = graphs[index]
    traces = [model.trace(graph, order) for order in pipeline.orders(graph, opts.seed, 'validation', opts.inference_orders)]
    return pipeline.ensemble(traces, None, None, 0.)[0].tolist()


def predict_cela_validation(model, graphs, settings, workers=1):
    """Evaluate the selected CELA on the same fixed permutations used for checkpoint selection."""
    opts = settings if isinstance(settings, pipeline.Settings) else pipeline.Settings(**settings)
    if not graphs:
        return torch.empty((0, model.num_classes), dtype=torch.float64)
    rows = full_workers.graph_work(_validation_posterior, (model.eval(), graphs, opts), range(len(graphs)), workers)
    return torch.tensor(list(rows), dtype=torch.float64)
