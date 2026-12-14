"""Read-only GraphCPF archive bridge. Call paths before Landlock, extract after it."""
from functools import lru_cache
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys
import os
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
EXP = ROOT / 'experiments'
POOL = EXP / 'GraphCPF-pool-readout'
V6 = EXP / 'GraphCPF-v6'
M, N, P = 'Mutagenicity', 'NCI1', 'PROTEINS'
SEALS = {
    M: (POOL / 'reports/stage1b/blind_manifest.json',
        '5d2c6c8c0407a5c7d77eae676f03d653587ffdc5e429b228fb2e70a6695a35e4'),
    N: (EXP / 'GraphCPF-NCI1/reports/blind_manifest.json',
        'db9b3361e3ed566143b82ab3b281c766200b89e837bc1d0a5fe0475efea0cf1a'),
    P: (EXP / 'GraphCPF-v8/reports/PROTEINS-LP1/blind_manifest.json',
        '090ae6d579aa10a7408b4527ca8c1aadfdafc53db9021fee192c980864e454a2'),
}


def _need(condition, note):
    if not condition:
        raise ValueError(note)


def _read(path, digest):
    _need(path.resolve(strict=True) == path and path.is_file(), path)
    data = path.read_bytes()
    _need(hashlib.sha256(data).hexdigest() == digest, f'archive digest mismatch: {path}')
    return data


@lru_cache(None)
def _meta(dataset):
    seal, sha = SEALS[dataset]
    doc = json.loads(_read(seal, sha))
    if dataset == M:
        work = Path(os.environ["GRAPHCPF_M_WORK"])
        hist = json.loads(_read(work/'history_files.json', doc['history_files_sha256']))['files']
        code = {str((POOL / k).relative_to(ROOT)): v for k, v in doc['code'].items()}
        pins = json.loads(_read(POOL/'configs/plan.json', doc['code']['configs/plan.json']))['pins']
        graph = [work / f'target_graphs/M{t}.pt' for t in range(4)]
        digests = {p: doc['assets']['hashes'][str(t)] for t,p in enumerate(graph)}
        roster = None
    elif dataset == N:
        work = Path(os.environ["GRAPHCPF_N_WORK"])
        prep = json.loads(_read(Path(os.environ["GRAPHCPF_NCI1_RECEIPT"]), doc['prepared']))
        _need(doc['work'] == prep['work'] == str(work) and doc['mode'] == prep['mode'] == 'formal', dataset)
        code, pins = doc['code'], doc['assets']['pins']
        graph = [work/f'graph/N{t}/data.json' for t in range(4)]
        digests = {p: prep['files'][str(p.relative_to(work))] for p in graph}
        roster = prep['rosters']
    else:
        work = Path(os.environ["GRAPHCPF_P_WORK"])
        run = doc['run']
        _need((run['dataset'],run['work'],run['mode']) == ('PROTEINS-LP1',str(work),'formal'), dataset)
        key = 'datasets/PROTEINS-LP1/plan.json'
        pins = code = json.loads(_read(EXP/'GraphCPF-v8'/key,run['snapshot'][key]))['pins']
        graph = [work/f'target{t}/graphs.pt' for t in range(4)]
        digests = {p: doc['files'][str(p.relative_to(work))] for p in graph}
        roster = doc['ids']
    ids = []
    weights = {}
    for s in range(4):
        idx = f'data/idx_{dataset}_{s}.npy'
        order = np.load(io.BytesIO(_read(ROOT/idx,pins[idx])), allow_pickle=False)
        _need(order.ndim == 1 and order.dtype.kind in 'iu' and order.min() >= 0, idx)
        _need(roster is None or np.array_equal(order, roster[s]), idx)
        ids.append(order.astype(np.int64))
        for i in range(3):
            if dataset == M:
                ck = EXP / f'GraphCPF-v1/results/blind/checkpoint-seed{i}-M{s}.pt'
                ref = work / f'private/M{s}/ref-U0-R1-seed{i}.pt'
                digests[ck] = hist[str(ck.relative_to(EXP))]
                digests[ref] = doc['source_artifacts'][str(ref.relative_to(work))]
                weights[s,i] = (ck,ref)
            else:
                k = f'source/N{s}/seed{i}.pt' if dataset == N else f'source{s}.{i}/{i}-P{s}.base'
                digests[work/k] = doc['files'][k]
                weights[s,i] = (work/k,)
    all_ids = np.concatenate(ids)
    _need(len(np.unique(all_ids)) == len(all_ids), 'repeated graph identity')
    modules = {name: POOL / f'src/{name}.py' for name in
               ('graphcpf_entry','graphcpf_data','graphcpf_model','graphcpf_context',
                'graphcpf_train','pool_heads','graphcpf_protection')}
    if dataset != M:
        modules['graph'] = V6 / 'src/graph.py'
    for file in modules.values():
        _read(file, code[str(file.relative_to(ROOT))])
    return SimpleNamespace(work=work, digests=digests, weights=weights, graph=graph,
                           ids=ids, modules=modules)


@lru_cache(None)
def _runtime(dataset):
    meta = _meta(dataset)
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old_path = sys.path[:]
    try:
        sys.path[:0] = [str(POOL/'src'),str(V6/'src')]
        deps = {}
        for name,file in meta.modules.items():
            module = importlib.import_module(name)
            _need(Path(module.__file__).resolve() == file, f'incorrect module origin {name}')
            deps[name] = module
    finally:
        sys.path[:] = old_path
    return SimpleNamespace(torch=torch, **deps)


def paths(dataset,s):
    _need(s in range(4), 'source')
    _runtime(dataset)
    meta = _meta(dataset)
    return [p for i in range(3) for p in meta.weights[s,i]], meta.graph.copy()


def extra(dataset):
    _need(dataset in SEALS, dataset)
    return []


def check(dataset):
    meta = _meta(dataset)
    for path,digest in meta.digests.items():
        _read(path,digest)
    return dict(dataset=dataset, blind_sha256=SEALS[dataset][1], counts=list(map(len,meta.ids)),
                files={str(p):h for p,h in meta.digests.items()})


def _load(torch,data):
    return torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)


def _graphs(dataset,t):
    lib,meta = _runtime(dataset),_meta(dataset)
    torch = lib.torch
    path = meta.graph[t]
    data = _read(path,meta.digests[path])
    attrs = lib.graphcpf_data.EdgeAttributes
    if dataset == N:
        row = json.loads(data)
        graphs = [lib.graph.Graph.from_records(torch.tensor(x,dtype=torch.long),
                 torch.tensor(e,dtype=torch.long),attrs()) for x,e in row['graphs']]
    else:
        row = _load(torch,data)
        if dataset == M:
            _need(row['source'] == t, 'incorrect Mutagenicity domain')
        Graph = lib.graphcpf_data.Graph if dataset == M else lib.graph.Graph
        graphs = [Graph(x,e,attrs(d,c)) for x,e,d,c in row['rows']]
    _need(np.array_equal(row['ids'],meta.ids[t]) and len(graphs) == len(meta.ids[t]), path)
    return graphs


def _models(dataset,s,i):
    lib,meta = _runtime(dataset),_meta(dataset)
    torch = lib.torch
    rows = [_load(torch,_read(p,meta.digests[p])) for p in meta.weights[s,i]]
    ck,ref = rows[0],rows[-1]
    _need((ck['source'],ck['seed']) == (s,i),'checkpoint identity')
    if dataset == M:
        _need(ref['key'] == ('U0','R1',s,i) and ref['scales']['R1'] == 1, 'wrong reference')
        state,coord = ck['model'],ref['coordinates']
    else:
        _need(ck['width'] == 64 and np.array_equal(ck['ids'],meta.ids[s]),'source roster')
        state,coord = ck['backbone'],ck['coords']
    def sizes(kind):
        return [len(v) for k,v in state.items() if k.startswith(kind+'.embeddings.')]
    GINE = lib.graphcpf_model.SourceGINE
    if dataset == P:
        # datasets/inputs.py Backbone, restoring source moments without any
        # source graphs at target inference. Never compute target moments.
        class ProteinGINE(GINE):
            def encode_inputs(self,graph):
                v = self.nodes(graph.x[:,:1].long(),None)
                z = (graph.x[:,1:2] - self.moments[0]) / self.moments[1]
                return v + self.projection(z.float())
        model = ProteinGINE(sizes('nodes'),[],64)
        model.register_buffer('moments',torch.empty_like(state['moments']))
        model.projection = torch.nn.Linear(1,64,bias=False)
    else:
        model = GINE(sizes('nodes'),sizes('edges'),64)
    model.load_state_dict(state,strict=True)
    tr = lib.graphcpf_train
    psi = tr.Conditioner(dict(d=64, hidden=len(ref['psi']['w1.weight'])))
    psi.load_state_dict(ref['psi'],strict=True)
    center = tr.Coordinates(coord['replacement'],coord['mu'].numpy(),coord['sigma'])
    _need(center.mu2.shape == center.replacement.shape == (64,) and center.sigma2 > 0, 'coordinates')
    return model.freeze(),psi.eval().requires_grad_(False),center,ref


def _features(dataset,s,seed,t):
    lib = _runtime(dataset)
    ctx,tr,torch = lib.graphcpf_context, lib.graphcpf_train, lib.torch
    model,psi,coord,ref = _models(dataset,s,seed)
    graphs = _graphs(dataset,t)
    frozen = ctx.freeze_graphs(model,graphs,64,'cpu')
    masked = ctx.contexts(model,frozen,coord.replacement,'cpu',64)
    if dataset != M:
        # Follow v6 training.make_pool for parallel edges and self loops.
        for j,g in enumerate(frozen):
            u,v = g.edges
            if len(torch.unique(u*len(g.inputs)+v)) != len(u) or torch.any(u == v):
                masked[j] = lib.graph.general_center(model,g.inputs,g.edges,g.attrs,coord.replacement)
    rows = [g.full.numpy().astype(np.float64) for g in frozen]
    mean = np.stack([h.mean(0) for h in rows])
    head = ref['head'].numpy()
    pool = tr.Pool(ctx.cache_no_edge(frozen,masked,coord),mean@head[:-1]+head[-1],'cpu')
    c0 = []
    for ix in ctx.chunks(np.arange(len(pool)),64):
        b = pool.batch(ix)
        c0.append(tr.covariance(b,b.z+psi(b.z)).double().numpy())
    out = dict(ids=_meta(dataset).ids[t].copy(),mean=mean,
               maximum=np.stack([h.max(0) for h in rows]),std=np.stack([h.std(0,ddof=0) for h in rows]),
               n=np.array(list(map(len,rows)),dtype=np.int64),c0=np.concatenate(c0),
               r0=lib.pool_heads.native_margins(model,graphs,'cpu'))
    for k,a in out.items():
        shape = (len(graphs),) if k in ('ids','n','r0') else (len(graphs),64)
        _need(a.shape == shape and np.isfinite(a).all(), k)
    return out,model,psi,ref,pool


def extract(dataset,s,seed,t):
    _need(s in range(4) and seed in range(3) and t in range(4),'invalid task')
    with _runtime(dataset).torch.no_grad():
        return _features(dataset,s,seed,t)[0]
