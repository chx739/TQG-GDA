"""bfn4jet-only, two-pass CPU replay. Export graph pools, never node matrices."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from s10_assets import Assets, indices
from s10_io import PLAN, load, model_units, node_file, rng_for, save_npz
from s10_node_math import density_fit, pooled, weights
from s10_stats import halves
from s8c_io import max_error

NODE_NAMES = ('node_dr_all','node_dr_neg')


def streams_mut(assets, first, ids):
    import torch
    from torch_geometric.data import Batch
    from torch_geometric.nn import global_mean_pool, global_max_pool
    from cela.data import _encode
    from cela.warmup import SourceClassifier, graph_data
    from features import Inputs, load_models, raw_graphs

    f = assets.base.mut
    a = f.archive
    _, frozen = a.s7_model('B',first.backbone,first.seed)
    inputs = Inputs(a)
    ck,_,_ = load_models(a,inputs,first.backbone,first.seed,'B',frozen['roles'])
    model = SourceClassifier(ck['preprocessing'],64,ck['settings']['backbone'],ck['readout'])
    model.load_state_dict(ck['model'],strict=True)
    model.eval().requires_grad_(False)
    archived = f.features(first.backbone,first.seed)
    size = ck['settings']['batch_size']
    archived_ids = archived.ids.tolist()
    keep = set(ids)
    batches = [archived_ids[start:start+size] for start in range(0,len(archived_ids),size)]
    batches = [batch for batch in batches if keep.intersection(batch)]
    raw = raw_graphs(a,inputs,first.backbone,first.seed,[gid for batch in batches for gid in batch])
    graphs = [[graph_data(_encode(gid,raw[gid],ck['preprocessing'])) for gid in batch] for batch in batches]

    def stream(required):
        required = set(required)
        with torch.inference_mode():
            for gids, part in zip(batches,graphs,strict=True):
                if not required.intersection(gids):
                    continue
                batch = Batch.from_data_list(part)
                x = batch.x.to(model.head.weight)
                edges = batch.edge_index.T
                degree = torch.bincount(edges.reshape(-1),minlength=len(x))
                l0,l1 = model.encoder.layer_nodes(x,degree,edges,batch.edge_type)
                feat = torch.cat([pool(h,batch.batch,size=batch.num_graphs) for h in (l0,l1)
                                  for pool in (global_mean_pool,global_max_pool)],dim=1)
                logits = model.head(feat).double()
                yield np.asarray(gids),np.diff(batch.ptr.numpy()),l1.numpy(),(logits[:,1]-logits[:,0]).numpy()
    return stream


def streams_mol(assets, first, roles):
    import torch
    import neural
    from b_gine import GINE, ProjectedGraphs

    mol = assets.base.mol
    is_full = first.backbone == 'full_gine'
    model = neural.Classifier('gine') if is_full else GINE()
    graph = neural.GraphStore(mol.graph_path,True,'cpu') if is_full else ProjectedGraphs(mol.graph_path,'cpu')
    cp = torch.load(mol.checkpoints[first.backbone],map_location='cpu',weights_only=True)
    if cp['identity']['seed'] != first.seed or cp['identity']['batch_size'] != neural.BATCH:
        raise ValueError('S6 checkpoint replay identity differs')
    model.load_state_dict(cp['model'],strict=True)
    model.eval().requires_grad_(False)
    batches = [r.ids[start:start+neural.BATCH] for r in roles for start in range(0,len(r.ids),neural.BATCH)]

    def stream(required):
        required = set(required)
        captured = []
        def capture(_module,_args,out):
            captured.append(out.relu())
        handle = model.norms[-1].register_forward_hook(capture)
        try:
            with torch.inference_mode():
                for ids in batches:
                    if not required.intersection(ids):
                        continue
                    batch = graph.batch(ids)
                    logits = model(*batch).double()
                    yield ids,batch[-1].numpy(),captured.pop().numpy(),(logits[:,1]-logits[:,0]).numpy()
        finally:
            handle.remove()
    return stream


class Sample:
    """Preselect uniformly from the flattened nodes of the eligible graph roster."""
    def __init__(self, role, ix, cap, rng):
        sizes, ids = role.sizes[ix], role.ids[ix]
        counts = np.r_[0,np.cumsum(sizes)]
        choices = np.sort(rng.choice(counts[-1],min(counts[-1],cap),replace=False))
        which = np.searchsorted(counts[1:],choices,side='right')
        starts = np.r_[0,np.flatnonzero(np.diff(which))+1]
        self.select = {int(ids[k]):choices[i:j]-counts[k]
                       for i,j,k in zip(starts,np.r_[starts[1:],len(choices)],which[starts])} if len(choices) else {}
        self.parts = []

    def collect(self, gids, sizes, nodes):
        ptr = np.r_[0,np.cumsum(sizes)]
        chosen = [self.select[int(g)] + ptr[i] for i,g in enumerate(gids) if int(g) in self.select]
        if chosen:
            self.parts.append(nodes[np.concatenate(chosen)])

    def values(self):
        return np.concatenate(self.parts)


def node_job(folder, assets, roster, plan):
    import torch

    first = roster[0]
    cfg = plan['node']
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(first.seed)
    rows = [(u,assets.data(u)) for u in roster]
    source,cal = rows[0][1].roles[:2]
    for _,data in rows:
        if not np.array_equal(data.roles[0].ids,source.ids) or not np.array_equal(data.roles[1].ids,cal.ids):
            raise ValueError('Shared node replay has differing source roles')
    cap = cfg['sample_cap']
    s_idx = np.arange(len(source.ids))
    source_samples = [Sample(source,idx,cap,rng_for(plan,first.backbone,first.seed,'source-node',i))
                      for i,idx in enumerate((s_idx,s_idx[rows[0][1].y == 0]))]
    sample_by_case = {}
    for u,data in rows:
        a = data.roles[2]
        for i,ix in enumerate((np.arange(len(a.ids)),*halves(len(a.ids),rng_for(plan,u.name,'half')))):
            sample_by_case[u.case,i] = Sample(a,ix,cap,rng_for(plan,u.name,'target-node',i))
    unique_roles = [source,cal]+[r for _,d in rows for r in d.roles[2:]]
    full_ids = set(np.concatenate([r.ids for r in unique_roles]).tolist())
    fit_ids = set(np.concatenate([source.ids]+[data.roles[2].ids for _,data in rows]).tolist())
    stream = streams_mut(assets,first,full_ids) if first.dataset == 'mut' else streams_mol(assets,first,unique_roles)
    samples = source_samples+list(sample_by_case.values())
    for gids,sizes,x,_ in stream(fit_ids):
        for sample in samples:
            sample.collect(gids,sizes,x)
    s_values = [sample.values() for sample in source_samples]
    print('NODE SAMPLES',first.backbone, f'{perf_counter()-start:.3f}',flush=True)
    models = {}
    for (case,i),sample in sample_by_case.items():
        target = sample.values()
        for name,samp in zip(NODE_NAMES,s_values,strict=True):
            models[case,name,i] = density_fit(samp,target,cfg['ridge'])
    print('NODE RATIOS',first.backbone, f'{perf_counter()-start:.3f}',flush=True)
    scores, output = {}, {u.case:{} for u,_ in rows}
    # Second pass writes only per-graph mean vectors and tracks frozen logits.
    recipients = {u.case:set(np.concatenate([r.ids for r in data.roles[1:]]).tolist()) for u,data in rows}
    for gids,sizes,x,scores_batch in stream(full_ids):
        scores.update(zip(gids.tolist(),scores_batch.tolist(),strict=True))
        for case in output:
            keep = np.array([g in recipients[case] for g in gids])
            if not keep.any():
                continue
            mask = np.repeat(keep,sizes)
            us = x[mask].astype(float)
            for name in NODE_NAMES:
                for i in range(3):
                    omega = weights(us,models[case,name,i],cfg['bounds'])
                    p = pooled(us,sizes[keep],omega)
                    block = output[case].setdefault((name,i),{})
                    block.update(zip(gids[keep].tolist(),p,strict=True))
    for u,data in rows:
        out = {}
        for tag,r in zip(('source','cal','A','H'),data.roles,strict=True):
            out['ids_'+tag]=r.ids
            out['replay_'+tag]=np.array([scores[i] for i in r.ids])
            out['error_'+tag]=np.array(max_error(u.name+'/'+tag,out['replay_'+tag],r.gine,1e-5))
        for (mode,i),mapping in output[u.case].items():
            for tag,r in zip(('cal','A','H'),data.roles[1:],strict=True):
                out[f'{mode}_{i}_{tag}'] = np.stack([mapping[k] for k in r.ids])
            out[f'{mode}_{i}_converged'] = np.array(models[u.case,mode,i][1].converged)
        out['source_sample_n'] = np.array([len(x) for x in s_values])
        out['target_sample_n'] = np.array([sum(len(x) for x in sample_by_case[u.case,i].parts) for i in range(3)])
        save_npz(node_file(folder,u),out)
        print('NODE REPLAY',u.name,{tag:float(out['error_'+tag]) for tag in ('source','cal','A','H')},flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--job',required=True)
    cli.add_argument('--case')
    args = cli.parse_args()
    plan = load(PLAN)
    # Mol structure source IDs are shared but the two frozen backbones are distinct.
    roster = [u for u in model_units(plan,args.job) if not args.case or u.case==args.case]
    if '/' in args.job:
        key,backbone = args.job.split('/')
        roster = [u for u in model_units(plan,key) if u.backbone==backbone and (not args.case or u.case==args.case)]
    if not roster:
        cli.error('Unknown node replay job')
    start = perf_counter()
    assets = Assets.open(plan,verify_all=False,restrict=roster)
    node_job(args.output,assets,roster,plan)
    print('NODE REPLAY SECONDS',f'{perf_counter()-start:.3f}',flush=True)


if __name__ == '__main__':
    main()
