"""Cache exact A traces and freeze all six H predictions before independent scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing
from pathlib import Path
import subprocess
import time

from cela import pipeline
from cela.adaptation import fit_modes
from cela.artifacts import digest, read_json, write_json
from cela.data import load_task
from cela.model import Trace, shifted_prior_logits
import torch
from torch_geometric.data import Batch

from . import inputs
from .source import BudgetGNN, pyg_graph, save


MODES = ('full_graph','zero','structural_only','prior_only','prior_calibrated','v2_global')
_state = None


@torch.no_grad()
def save_trace(index):
    model, cfg, cache, graphs = _state
    graph = graphs[index]
    path = cache/f'{graph.id}.pt'
    if not path.exists():
        traces = [vars(model.trace(graph,o)) for o in pipeline.orders(graph,cfg.seed,'adapt',cfg.adapt_orders)]
        save(path,traces)
    return graph.id


def adapt(config, source, out, workers):
    global _state
    cp, model, cfg = pipeline.source_model(source,config)
    task = load_task(config['data'],roles=('A',),preprocessing=cp['preprocessing'])
    graphs = task.graphs['A']
    ids = [g.id for g in graphs]
    if set(ids)&set(cp['source_ids']):
        raise PermissionError('A overlaps fitted source')
    src = digest(source)
    cache = out/'traces'
    cache.mkdir(exist_ok=True)
    identity = dict(source_sha256=src,manifest_sha256=digest(config['data']['manifest']),ids=ids, script_sha256=digest(__file__))
    identity_path = cache/'identity.json'
    if identity_path.exists():
        if read_json(identity_path)!=identity:
            raise PermissionError('cached A does not match this checkpoint or direction')
    else:
        write_json(identity_path,identity)
    _state = model,cfg,cache,graphs
    start = time.monotonic()
    print(f'ADAPT TRACE START A={len(ids)} workers={workers}',flush=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for i,(expected, actual) in enumerate(zip(ids,pool.map(save_trace,range(len(graphs))),strict=True),1):
            if expected!=actual:
                raise PermissionError('A trace order differs')
            if i%100==0 or i==len(ids):
                print(f'A TRACE {i}/{len(ids)} seconds={time.monotonic()-start:.1f}',flush=True)

    def replay():
        for g in ids:
            entries = torch.load(cache/f'{g}.pt',weights_only=True,map_location='cpu',mmap=True)
            if len(entries)!=cfg.adapt_orders:
                raise PermissionError('A trace order count differs')
            yield [Trace(**e) for e in entries]

    print('FIT A STRUCTURE AND PRIOR',flush=True)
    modes, diagnostics = fit_modes(replay,ridge=cfg.ridge,max_iter=cfg.max_iter,tol=cfg.tolerance,
        calibrate_prior=cfg.calibrate_prior,bootstrap_samples=cfg.bootstrap_samples,seed=cfg.seed)
    with torch.no_grad():
        priors = torch.stack([model.prior_logits(g).double() for g in graphs])
    fitted = {}
    for name,(eta,groups,nu) in modes.items():
        fitted[name] = dict(eta=eta.tolist(),components=groups.tolist(),nu=nu.tolist(),
                            class_prior=shifted_prior_logits(priors, nu).softmax(1).mean(0).tolist())
    value = dict(kind='cela-adaptation',version=1,source_sha256=src,ids=ids,modes=fitted,diagnostics=diagnostics)
    write_json(out/'adaptation.json',value)
    print('ADAPT DONE',list(fitted),flush=True)
    return value


@torch.no_grad()
def graph_predict(index, *, sensitivity=False):
    model,cfg,parameters,graphs,cache = _state
    graph = graphs[index]
    part = cache/f'{graph.id}.json'
    if part.exists():
        return graph.id,read_json(part)
    traces = [model.trace(graph,o) for o in pipeline.orders(graph,cfg.seed,'predict',cfg.inference_orders)]
    result = {}
    for name,(eta,c,nu) in parameters.items():
        logp, weighted, sd = pipeline.ensemble(traces,eta,c,nu)
        result[name] = (dict(log_probability=logp.tolist(), order_sd=sd.tolist(),
                             likelihood_weighted_log_probability=weighted.tolist(),
                             likelihood_weighted_probability=weighted.exp().tolist())
                        if sensitivity else logp.tolist())
    write_json(part,result)
    return graph.id,result


@torch.no_grad()
def predict(config, sources, out, state, workers):
    global _state
    cp, model, cfg = pipeline.source_model(sources['cela'],config)
    base = torch.load(sources['full_graph'],map_location='cpu',weights_only=True)
    if (state['source_sha256']!=digest(sources['cela']) or base['dataset']!=cp['dataset']
            or base['preprocessing']!=cp['preprocessing'] or base['source_ids']!=cp['source_ids']):
        raise PermissionError('source checkpoints or A source digest differ')
    manifest = read_json(config['data']['manifest'])
    if state['ids']!=list(map(str,manifest['roles']['A'])):
        raise PermissionError('adaptation has wrong A cohort or order')
    h = load_task(config['data'],roles=('H',),preprocessing=cp['preprocessing']).graphs['H']
    ids = [g.id for g in h]
    if set(ids)&(set(state['ids'])|set(cp['source_ids'])):
        raise PermissionError('H overlaps a fitted role')
    model_base = BudgetGNN(cp['preprocessing'],base['settings'])
    model_base.load_state_dict(base['model'])
    model_base.eval()
    samples = [pyg_graph(g,cp['preprocessing']) for g in h]
    batch_size = base['settings']['batch_size']
    z = torch.cat([model_base(Batch.from_data_list(samples[i:i+batch_size])).double().log_softmax(1)
                   for i in range(0,len(h),batch_size)])
    parameters = {name:(torch.tensor(m['eta'],dtype=torch.float64),torch.tensor(m['components'],dtype=torch.long),
                        torch.tensor(m['nu'],dtype=torch.float64)) for name,m in state['modes'].items()}
    cache = out/'prediction-parts'
    cache.mkdir(exist_ok=True)
    cache_key = cache/'identity.json'
    identity = dict(cela_sha256=digest(sources['cela']), adapt_sha256=digest(out/'adaptation.json'),
                    ids=ids, script_sha256=digest(__file__))
    if cache_key.exists():
        if read_json(cache_key)!=identity:
            raise PermissionError('cached H parts do not match this checkpoint or direction')
    else:
        write_json(cache_key,identity)
    _state = model,cfg,parameters,h,cache
    records = []
    start = time.monotonic()
    print(f'PREDICT START H={len(h)}',flush=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for i,((gid,values),expected) in enumerate(zip(pool.map(graph_predict,range(len(h))),ids,strict=True)):
            if gid!=expected:
                raise PermissionError('H prediction order differs')
            logp = {'full_graph':z[i].tolist()}|values
            if set(logp)!=set(MODES):
                raise ValueError('incomplete six-row deployment')
            records.append(dict(id=gid,log_probability=logp,
                                decisions={name:int(v[1]>v[0]) for name,v in logp.items()}))
            if (i+1)%50==0 or i==len(h)-1:
                print(f'H PREDICT {i+1}/{len(h)} seconds={time.monotonic()-start:.1f}',flush=True)
    c = state['modes']['structural_only']['components']
    logp = torch.tensor([[r['log_probability'][m] for m in ('structural_only','v2_global')] for r in records],
                        dtype=torch.float64)
    max_difference = float((logp[:,0]-logp[:,1]).abs().max())
    if len(set(c))==1 and max_difference>1e-10:
        raise ArithmeticError('connected support: component/global probabilities differ')
    if not logp.isfinite().all():
        raise ArithmeticError('nonfinite structural prediction')
    write_json(out/'predictions.json',dict(class_values=cp['preprocessing']['class_values'],records=records,
        sources={k:digest(v) for k,v in sources.items()},adaptation_sha256=digest(out/'adaptation.json'),
        role_sha256=digest(config['data']['manifest']),connected=len(set(c))==1,
        structural_global_max_logp_difference=max_difference))
    print('PREDICT DONE',digest(out/'predictions.json'),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--setting',required=True)
    p.add_argument('--workers',type=int,default=16)
    p.add_argument('--target',required=True,type=int)
    a = p.parse_args()
    if subprocess.check_output(['git','branch','--show-current'],text=True).strip()!='cela-v3':
        p.error('S2 runs on the cela-v3 branch')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = read_json(a.config)
    receipt = read_json(a.output/'inputs'/'inputs.json')
    if a.target not in plan['targets'] or a.setting not in plan['datasets'] or a.workers<1:
        p.error('invalid S2 task or workers')
    cfg = inputs.task_config(a.output/'inputs',plan,a.setting,a.target,receipt)
    home = a.output/a.setting
    sources = {m:home/m/'source.pt' for m in ('cela','full_graph')}
    out = home/f'M{a.target}'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'predictions.json').exists():
            raise FileExistsError(out/'predictions.json')
        state = read_json(out/'adaptation.json') if (out/'adaptation.json').exists() else adapt(cfg,sources['cela'],out,a.workers)
        predict(cfg,sources,out,state,a.workers)


if __name__=='__main__':
    main()
