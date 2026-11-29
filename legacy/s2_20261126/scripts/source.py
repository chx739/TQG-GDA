"""Full-role source training with epoch-boundary restart and fixed-order CPU batching."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
import math
import multiprocessing
import os
import resource
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINConv, GINEConv, global_add_pool

from cela import pipeline
from cela.artifacts import digest, output_file, write_json
from cela.data import load_task
from cela.model import source_loss


def save(path, payload, *, replace=False):
    if replace:
        tmp = path.with_suffix('.partial')
        torch.save(payload, tmp)
        os.replace(tmp, path)
    else:
        with output_file(path) as tmp:
            with tmp.open('wb') as stream:
                torch.save(payload, stream)


def val_cela(model, graph, label, cfg):
    traces = [model.trace(graph, o) for o in pipeline.orders(graph, cfg.seed, 'validation', cfg.inference_orders)]
    z, _, _ = pipeline.ensemble(traces, None, None, 0.)
    return -float(z[label]), int(z.argmax() == label)


def graph_grad(model, graph, label, cfg, epoch, mean_edges, denominator):
    mean = 0.
    for order in pipeline.orders(graph, cfg.seed, f'train/{epoch}', cfg.source_orders):
        loss = source_loss(model.trace(graph, order), label, mean_edges, lambda_g=cfg.joint_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'nonfinite source loss on graph {graph.id}')
        (loss / (denominator * cfg.source_orders)).backward()
        mean += float(loss.detach()) / cfg.source_orders
    return mean


_worker_state = None


def _capture_batch_stats(updates, index, layer, args):
    # Prefix tensors have one row per node. PyG bypasses the underlying BN on singletons.
    variance, mean = torch.var_mean(args[0].detach(), dim=0, unbiased=True)
    updates.append((index, mean.numpy(), variance.numpy()))


@torch.no_grad()
def apply_batch_stats(norms, updates):
    for index, mean, variance in updates:
        layer = norms[index]
        layer.num_batches_tracked.add_(1)
        factor = layer.momentum if layer.momentum is not None else 1.0 / int(layer.num_batches_tracked)
        layer.running_mean.lerp_(torch.from_numpy(mean), factor)
        layer.running_var.lerp_(torch.from_numpy(variance), factor)


def worker(job):
    model, task, cfg, mean_edges, grads = _worker_state
    epoch, idx, slot, denominator = job
    if epoch is None:
        model.eval()
        with torch.no_grad():
            return val_cela(model, task.graphs['val'][idx], int(task.labels['val'][idx]), cfg)
    model.train()
    model.zero_grad(set_to_none=True)
    updates = []
    # Workers share parameters and buffers. Use native training BN on each prefix,
    # then let the parent apply the running statistics once in serial graph order.
    norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm1d)]
    with ExitStack() as stack:
        for index, layer in enumerate(norms):
            stack.callback(setattr, layer, 'track_running_stats', layer.track_running_stats)
            layer.track_running_stats = False
            stack.enter_context(layer.register_forward_pre_hook(partial(_capture_batch_stats, updates, index)))
        value = graph_grad(model, task.graphs['train'][idx], int(task.labels['train'][idx]),
                           cfg, epoch, mean_edges, denominator)
    cursor = 0
    for p in model.parameters():
        target = grads[slot, cursor:cursor+p.numel()]
        if p.grad is None:
            target.zero_()
        else:
            target.copy_(p.grad.reshape(-1))
        cursor += p.numel()
    return value, updates


class BudgetGNN(nn.Module):
    def __init__(self, pre, cfg):
        super().__init__()
        hidden = cfg['hidden']
        self.typed = pre['typed_edges']
        self.edges = pre['num_edge_types']
        self.input = nn.Linear(pre['input_dim'], hidden)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(cfg['layers']):
            mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            conv = GINEConv(mlp, train_eps=True, edge_dim=self.edges) if self.typed else GINConv(mlp, train_eps=True)
            self.layers.append(conv)
            self.norms.append(nn.BatchNorm1d(hidden))
        self.head = nn.Linear(hidden*cfg['layers']+3, pre['num_classes'])

    def forward(self, batch):
        h = self.input(batch.x).relu()
        readout = []
        for layer, norm in zip(self.layers,self.norms,strict=True):
            h = layer(h,batch.edge_index,batch.edge_attr) if self.typed else layer(h,batch.edge_index)
            h = norm(h).relu()
            readout.append(global_add_pool(h,batch.batch))
        return self.head(torch.cat((*readout,batch.budget),1))


def pyg_graph(g, pre):
    edges = torch.cat((g.edges,g.edges.flip(1))).T.contiguous()
    n,m = len(g.x),len(g.edges)
    budget = g.x.new_tensor([[math.log1p(n),math.log1p(m),m/max(1,n*(n-1)//2)]])
    x = Data(x=g.x,edge_index=edges,budget=budget)
    if pre['typed_edges']:
        x.edge_attr = F.one_hot(g.edge_type.repeat(2),pre['num_edge_types']).float()
    return x


def preflight(config, dest):
    cfg = pipeline.Settings(**config['settings'])
    torch.manual_seed(cfg.seed)
    task = load_task(config['data'],roles=('train','val'))
    model = pipeline.make_model(task.preprocessing,cfg)
    train = task.graphs['train']
    sizes = sorted(range(len(train)),key=lambda i:(len(train[i].x),len(train[i].edges),int(train[i].id)))
    mean = sum(len(g.edges) for g in train)/len(train)
    rec = []
    for fraction, name in ((.5,'median'),(.95,'p95'),(1.,'max')):
        idx = sizes[round((len(sizes)-1)*fraction)]
        g = train[idx]
        model.zero_grad(set_to_none=True)
        start = time.monotonic()
        value = graph_grad(model,g,int(task.labels['train'][idx]),cfg,0,mean,1)
        if any(p.grad is not None and not p.grad.isfinite().all() for p in model.parameters()):
            raise FloatingPointError('preflight nonfinite gradient')
        row = dict(quantile=name,id=g.id,nodes=len(g.x),edges=len(g.edges),seconds=time.monotonic()-start,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,loss=value)
        rec.append(row)
        print('PREFLIGHT',row,flush=True)
    write_json(dest,rec)


def resume(root, model, optimizer, shuffle, identity):
    last = root/'latest.pt'
    if not last.exists():
        return dict(epoch=0, best=None, best_epoch=0, best_ce=math.inf, history=[])
    state = torch.load(last,map_location='cpu',weights_only=True)
    if state['identity'] != identity:
        raise PermissionError('resume input or training config changed')
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    shuffle.set_state(state['shuffle'])
    return state


def train(config, root, method, baseline, workers, identity, *, warmup_checkpoint=None):
    global _worker_state
    root.mkdir(parents=True,exist_ok=True)
    cfg = pipeline.Settings(**config['settings'])
    torch.manual_seed(cfg.seed)
    task = load_task(config['data'],roles=('train','val'))
    gs, ys = task.graphs['train'], task.labels['train']
    val, vy = task.graphs['val'], task.labels['val']
    pre = task.preprocessing
    cela = method == 'cela'
    model = pipeline.make_model(pre,cfg) if cela else BudgetGNN(pre,baseline)
    lineage = {}
    if identity.get('initialization') == 'random':
        from cela.warmup import encoder_digest
        if (not cela or warmup_checkpoint is not None or cfg.warmup_epochs != 0
                or encoder_digest(model.encoder.state_dict()) != identity['initial_encoder_sha256']):
            raise ValueError('initial CELA encoder differs from the registered random initialization')
        lineage = identity
    elif warmup_checkpoint is not None:
        from cela.warmup import load_warmup_encoder
        if not cela or cfg.warmup_epochs == 0 or warmup_checkpoint['preprocessing'] != pre:
            raise ValueError('incompatible source encoder initialization')
        transferred = load_warmup_encoder(model.encoder, warmup_checkpoint)
        if transferred != identity['initial_encoder_sha256']:
            raise ValueError('initialized encoder differs from the registered warmup')
        lineage = dict(identity, initial_encoder_sha256=transferred)
    opts = asdict(cfg) if cela else baseline
    lr, epochs, batch_size = (opts[k] for k in ('learning_rate','epochs','batch_size'))
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)
    shuffle = torch.Generator().manual_seed(cfg.seed)
    state = resume(root,model,optimizer,shuffle,identity)
    pool = None
    params = list(model.parameters())
    if cela:
        model.share_memory()
        norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm1d)]
        grads = torch.empty(batch_size,sum(p.numel() for p in params)).share_memory_()
        _worker_state = (model,task,cfg,sum(len(g.edges) for g in gs)/len(gs),grads)
        pool = ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork'))
    else:
        train_data = [pyg_graph(g,pre) for g in gs]
        val_data = [pyg_graph(g,pre) for g in val]
    print(f'TRAIN START pid={os.getpid()} method={method} source={len(gs)}/{len(val)} epochs={epochs} resume={state["epoch"]} workers={workers if cela else 1}',flush=True)
    try:
        for epoch in range(state['epoch'],epochs):
            started = time.monotonic()
            model.train()
            running = 0.
            for step,batch in enumerate(torch.randperm(len(gs),generator=shuffle).split(batch_size),1):
                optimizer.zero_grad(set_to_none=True)
                ids = batch.tolist()
                if cela:
                    results = list(pool.map(worker,[(epoch,idx,slot,len(ids)) for slot,idx in enumerate(ids)]))
                    for _, updates in results:
                        apply_batch_stats(norms, updates)
                    # Workers use the same frozen batch weights; aggregate per-graph gradients
                    # in source batch order before the single Adam step.
                    grad = grads[0].clone()
                    for slot in range(1,len(ids)):
                        grad.add_(grads[slot])
                    cursor = 0
                    for p in params:
                        p.grad = grad[cursor:cursor+p.numel()].view_as(p)
                        cursor += p.numel()
                    running += sum(loss for loss, _ in results)
                else:
                    logits = model(Batch.from_data_list([train_data[i] for i in ids]))
                    loss = F.cross_entropy(logits,ys[batch])
                    loss.backward()
                    running += len(ids)*float(loss.detach())
                if any(p.grad is not None and not p.grad.isfinite().all() for p in params):
                    raise FloatingPointError(f'nonfinite gradient at epoch {epoch+1} batch {step}')
                optimizer.step()
                if step==1 or step%10==0:
                    print(f'BATCH epoch={epoch+1} step={step} seconds={time.monotonic()-started:.2f}',flush=True)
            model.eval()
            if cela:
                scores = list(pool.map(worker,[(None,i,0,0) for i in range(len(val))]))
                value = sum(x[0] for x in scores)/len(val)
                accuracy = sum(x[1] for x in scores)/len(val)
            else:
                with torch.no_grad():
                    logits = torch.cat([model(Batch.from_data_list(val_data[i:i+batch_size])).double()
                                        for i in range(0,len(val),batch_size)])
                    value = float(F.cross_entropy(logits,vy))
                    accuracy = float((logits.argmax(1)==vy).double().mean())
            if not math.isfinite(value):
                raise FloatingPointError('nonfinite source validation CE')
            rec = dict(epoch=epoch+1,train_loss=running/len(gs),ce=value,accuracy=accuracy,
                       seconds=time.monotonic()-started)
            state['history'].append(rec)
            state.update(epoch=epoch+1,model=model.state_dict(),optimizer=optimizer.state_dict(),
                         shuffle=shuffle.get_state(),identity=identity)
            if value < state['best_ce']:
                state.update(best_ce=value,best_epoch=epoch+1,best={k:v.detach().clone() for k,v in model.state_dict().items()})
            save(root/'latest.pt',state,replace=True)
            print('EPOCH',rec,flush=True)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    checkpoint = dict(version=1, kind='cela-source' if cela else 's2-full-graph-source',
                      model=state['best'], preprocessing=pre, dataset=config['data']['dataset'],
                      source_ids=[g.id for g in gs+val],best_epoch=state['best_epoch'],
                      settings=opts,validation_ce=[x['ce'] for x in state['history']], **lineage)
    save(root/'source.pt',checkpoint)
    write_json(root/'history.json',dict(history=state['history'],best_epoch=state['best_epoch'],
                                      source_sha256=digest(root/'source.pt'), **lineage))
    print(f'TRAIN DONE {method} best_epoch={state["best_epoch"]} val_ce={state["best_ce"]}',flush=True)
