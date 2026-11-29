"""P1 source training and fixed-A deployment. Target loaders never return labels."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cela import pipeline
from cela.artifacts import digest, read_json, write_json
from cela.data import load_task
from cela.metrics import metrics
from legacy.s2_20261126.scripts import fixed_run, full_run, full_workers, native_diagnostics, warm_run
from . import inputs, neural, probe, wl
from .protocol import BASELINES, lock

SOURCE_FILES = [f'{m}/{f}' for m in ('cela','gine_sum','gine_meanmax')
                for f in ('source.pt','latest.pt','history.json')] + [
                    'wl/wl_model.json','wl/wl_audit.json','validation.json','probe.json']

def source_dir(run, setting, seed):
    return run/'sources'/setting/f'P1-seed{seed}'

def direction_dir(run, setting, seed, target):
    return run/'directions'/setting/f'P1-P{target}'/f'seed{seed}'

def source_identity(run, cfg, setting, seed):
    manifest = Path(cfg['data']['manifest'])
    data = read_json(manifest)
    return dict(setting=setting, source=1, seed=seed, config_sha256=digest(run/'config.json'),
                protocol_sha256=digest(run/'protocol.json'), inputs_sha256=digest(run/'inputs/inputs.json'),
                source_manifest_sha256=digest(manifest), class_values=data['class_values'],
                train_ids=list(map(str,data['roles']['train'])), val_ids=list(map(str,data['roles']['val'])))

def source_seal(root, identity):
    return dict(identity=identity, files={f:digest(root/f) for f in SOURCE_FILES})

def verified_source(run, plan, setting, seed):
    cfg = inputs.source(run,plan,setting,seed,labels=False)
    identity = source_identity(run,cfg,setting,seed)
    root = source_dir(run,setting,seed)
    seal = source_seal(root,identity)
    if read_json(root/'SOURCE.json') != seal:
        raise ValueError('Incorrect source unit or file checksum')
    return cfg, identity, root

def size(graph, setting):
    return len(graph.x) if setting == 'mutagenicity_node' else len(graph.edges)

def validation(model, sum_cp, mean_cp, svm, task, opts, setting, workers):
    graphs, y = task.graphs['val'], task.labels['val'].numpy()
    n = np.array([size(g,setting) for g in graphs])
    cuts = np.quantile([size(g,setting) for g in task.graphs['train']], [.25,.5,.75])
    groups = np.searchsorted(cuts,n,side='left')
    scores = dict(zero=neural.predict_cela_validation(model, graphs, opts, workers),
                  gine_sum=neural.predict_gine(sum_cp, graphs), gine_meanmax=neural.predict_gine(mean_cp, graphs),
                  wl_svm=wl.predict_wl(svm, graphs))
    def measured(z, mask):
        if not mask.any():
            return dict(n=0, class_counts=[0,0], accuracy=None, balanced_accuracy=None, auroc=None, nll=None)
        return metrics(np.exp(z[mask]), y[mask], log_probabilities=z[mask])
    return dict(ids=[g.id for g in graphs], size_cuts=cuts.tolist(), size_order='right_closed',
                methods={m:dict(overall=measured(np.asarray(z),np.ones(len(y),bool)),
                                quartiles=[measured(np.asarray(z),groups==i) for i in range(4)])
                         for m,z in scores.items()})

def train(run, plan, setting, seed, workers):
    full_run._enable_run(run,workers)
    root = source_dir(run,setting,seed)
    with lock(root/'train.lock'):
        if (root/'SOURCE.json').exists():
            verified_source(run, plan, setting, seed)
            return
        cfg = inputs.source(run,plan,setting,seed,labels=True)
        identity = source_identity(run,cfg,setting,seed)
        warm_run.publish(root/'identity.json',identity)
        neural.train_neural(cfg,root,identity,workers)
        cp, model, sum_cp, mean_cp = neural.load_neural(cfg,root,identity)
        opts = pipeline.Settings(**cfg['settings'])
        task = load_task(cfg['data'],roles=('train','val'))
        if cp['preprocessing'] != task.preprocessing:
            raise ValueError('Source preprocessing differs')
        if not (root/'wl').exists():
            with TemporaryDirectory(dir=root,prefix='.wl-') as tmp:
                target = Path(tmp)/'wl'
                target.mkdir()
                wl.train_wl(task,plan['wl_svm'],target,seed)
                target.rename(root/'wl')
        audit = read_json(root/'wl/wl_audit.json')
        warm_run.check_fields(audit, dict(seed=seed, config=plan['wl_svm'], train_ids=identity['train_ids'],
                              validation_ids=identity['val_ids'], class_values=identity['class_values'],
                              checkpoint_sha256=digest(root/'wl/wl_model.json')), root / 'wl')
        svm = wl.load_wl(root/'wl')
        if svm.preprocessing != task.preprocessing:
            raise ValueError('WL and neural source preprocessing differ')
        if not (root/'validation.json').exists():
            write_json(root/'validation.json', validation(model,sum_cp,mean_cp,svm,
                                                         task,opts,setting,workers))
        if not (root/'probe.json').exists():
            write_json(root/'probe.json',probe.run_probe(model,task,opts,plan['probe']))
        write_json(root/'SOURCE.json',source_seal(root,identity))

def deployment_identity(run, plan, setting, seed, domain, identity, root):
    cfg = inputs.target(run,plan,setting,domain)
    path = Path(cfg['data']['manifest'])
    roles = read_json(path)['roles']
    a, h = (list(map(str,roles[k])) for k in ('A','H'))
    if set(identity['train_ids']+identity['val_ids']).intersection(a+h) or len(set(a+h)) != len(a+h):
        raise ValueError('Source, A and H graph roles overlap')
    result = dict(identity, dataset='Mutagenicity', target=domain, role_sha256=digest(path),
                  source_sha256=digest(root/'SOURCE.json'), fit_id=f'{setting}/P1-P{domain}/seed{seed}',
                  protocol=plan['protocol'], ids=a, prediction_ids=h, adapt_orders=plan['cela']['adapt_orders'],
                  inference_orders=plan['cela']['inference_orders'], graph_bootstrap_samples=plan['cela']['bootstrap_samples'])
    return cfg, result

@torch.no_grad()
def predict_graph(gid):
    model, opts, graphs, params, direct, cache = full_workers._state
    path = cache/f'{gid}.json'
    if path.exists():
        return read_json(path)
    g = graphs[gid]
    orders = list(pipeline.orders(g,opts.seed,'predict',opts.inference_orders))
    traces = [model.trace(g,order) for order in orders]
    logp = dict(direct[gid])
    sensitivity = {k:{} for k in native_diagnostics.SENSITIVITIES}
    for mode, args in params.items():
        uniform, weighted, sd = pipeline.ensemble(traces,*args)
        logp[mode] = uniform.tolist()
        for k,val in zip(sensitivity,(sd,weighted,weighted.exp()),strict=True):
            sensitivity[k][mode] = val.tolist()
    native = pipeline.ensemble(traces,None,None,0.)[0].numpy()
    row = dict(id=gid, log_probability=logp, **sensitivity,
               zero_error=float(np.max(np.abs(native-logp['zero']))),
               order_sha256=sha256(torch.stack(orders).numpy().astype('<i8',copy=False).tobytes()).hexdigest())
    write_json(path,row)
    return row

def prediction_arrays(records, identity, fit, opts):
    modes = full_run.available_modes(fit,opts)
    methods = set(modes) | set(BASELINES)
    if 'structural_only' in modes:
        response = fit['diagnostics']['prediction_response']['0/1']
        odds = np.asarray(response['graph_log_odds_change_by_graph'])
        flips = np.asarray(response['decision_flipped_by_graph'])
        if (odds.shape != (len(identity['ids']),) or not np.isfinite(odds).all()
                or flips.shape != odds.shape or flips.dtype != np.bool_
                or flips.mean() != response['decision_flip_rate']):
            raise ValueError('Per-graph A responses must match the sealed A roster')
        for component in response['component_audit']:
            if not 0 <= component['max_abs_mass_error'] <= 1e-10:
                raise ArithmeticError('Source and fitted component masses differ on A')
    if [row['id'] for row in records] != identity['prediction_ids']:
        raise ValueError('H prediction IDs or order differ')
    for row in records:
        if (set(row['log_probability']) != methods or not 0 <= row['zero_error'] <= 1e-10
                or len(row['order_sha256']) != 64):
            raise ValueError('Incorrect method roster, permutations or native zero')
        native_diagnostics.validate_sensitivity(row,modes,len(identity['class_values']))
    arrays = {m:np.array([row['log_probability'][m] for row in records],dtype=float) for m in methods}
    for z in arrays.values():
        if z.shape != (len(records),2) or not np.isfinite(z).all() or np.max(np.abs(np.logaddexp.reduce(z,axis=1))) > 1e-8:
            raise ValueError('Invalid binary log-posterior')
    gap = None
    if 'structural_only' in modes:
        gap = float(np.max(np.abs(arrays['structural_only']-arrays['v2_global'])))
        if len(fit['diagnostics']['structure']['components']) == 1 and gap > 1e-10:
            raise ArithmeticError('Connected v2/v3 posteriors differ')
    return arrays,gap

@torch.no_grad()
def deploy(run,plan,setting,seed,domain,workers):
    full_run._enable_run(run,workers)
    cfg, identity, root = verified_source(run,plan,setting,seed)
    target_cfg, expected = deployment_identity(run,plan,setting,seed,domain,identity,root)
    out = direction_dir(run,setting,seed,domain)
    with lock(out/'direction.lock'):
        opts = pipeline.Settings(**cfg['settings'])
        if (out/'DIRECTION.json').exists():
            verified_direction(out,expected,opts)
            return
        if ((out/'.predict').exists() or (out/'predictions.json').exists()) and not (out/'adaptation-freeze.json').exists():
            raise ValueError('H prediction precedes fit seal')
        cp,model,gs,gm = neural.load_neural(cfg,root,identity)
        fit, fit_sha = fixed_run._adapt(out,expected,target_cfg,cp,model,opts,workers)
        path = out/'predictions.json'
        pred_id = dict(fit_sha256=fit_sha, fit_id=expected['fit_id'], source_sha256=expected['source_sha256'])
        if not path.exists():
            ids = expected['prediction_ids']
            graphs = fixed_run._load_role(target_cfg,'H',cp,ids)
            batch = list(graphs.values())
            zs = (neural.predict_gine(gs,batch),neural.predict_gine(gm,batch),wl.predict_wl(wl.load_wl(root/'wl'),batch))
            direct = {gid:{m:z[i].tolist() for m,z in zip(BASELINES,zs,strict=True)} for i,gid in enumerate(ids)}
            cache = warm_run.work_dir(out/'.predict',pred_id)
            params = full_workers.parameters(fit)
            records = list(full_workers.graph_work(predict_graph,(model,opts,graphs,params,direct,cache),ids,workers))
            _,gap = prediction_arrays(records,expected,fit,opts)
            write_json(path,dict(pred_id,records=records,v2_v3_max_abs_logp=gap))
        receipt = direction_seal(out,expected)
        validate_prediction(out,expected,opts)
        write_json(out/'DIRECTION.json',receipt)
        warm_run.discard_parts(out/'.predict')

def direction_seal(out, identity):
    return dict(identity=identity, files={f:digest(out/f) for f in ('adaptation.json','adaptation-freeze.json','predictions.json')})

def validate_prediction(out, identity, opts):
    fit = read_json(out/'adaptation.json')
    warm_run.check_fields(fit, dict(identity,kind='s2-fixed-adaptation'), out)
    fit_sha = digest(out/'adaptation.json')
    if read_json(out/'adaptation-freeze.json') != dict(kind='s2-fixed-fit-freeze',version=1,
            fit_id=identity['fit_id'],role_sha256=identity['role_sha256'],adaptation_sha256=fit_sha):
        raise ValueError('A seal differs from fitted parameters')
    pred = read_json(out/'predictions.json')
    warm_run.check_fields(pred,dict(fit_sha256=fit_sha,fit_id=identity['fit_id'],source_sha256=identity['source_sha256']),out)
    arrays,gap = prediction_arrays(pred['records'],identity,fit,opts)
    if pred['v2_v3_max_abs_logp'] != gap:
        raise ValueError('v2/v3 diagnostic mismatch')
    return arrays,fit

def verified_direction(out, identity, opts):
    if read_json(out/'DIRECTION.json') != direction_seal(out,identity):
        raise ValueError('Fixed target deployment changed')
    return validate_prediction(out,identity,opts)
