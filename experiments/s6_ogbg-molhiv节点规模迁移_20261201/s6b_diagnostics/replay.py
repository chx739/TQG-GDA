"""DIAGNOSTIC ONLY - NOT FOR UDA REPORTING OR MODEL SELECTION

Replay eight fixed orders using the exact native model implementation. Store per-step
class conditional token probabilities as sufficient statistics for L=1 tilts.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

D = Path(__file__).resolve().parent
E = D.parent
A = E / 'results/a-3405-native'
B = E / 'results/b-3405-native'
CACHE = D / 'cache'
ORIGINAL = 'cfc2c3e024ab202d8ba030ea7845a844332986919a40263f50cfc58ceec29bf5'
ROLES = ('H0_H','H3_H','val')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def write_npz(path, values):
    tmp = path.with_suffix('.npz.tmp')
    with tmp.open('xb') as handle:
        np.savez(handle, **values)
    os.replace(tmp,path)


def worker(rank):
    import torch
    sys.path.insert(0, str(E/'scripts'))
    from b_model import Dataset, make_model, iter_traces
    from cela.model import edge_log_probs

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(rank)
    if sha(B/'FROZEN.json') != ORIGINAL:
        raise ValueError('Wrong joint freeze')
    frozen = read(B/'FROZEN.json')['files']
    ck_path = B/'models/cela/selected.pt'
    if sha(ck_path) != frozen['cela_checkpoint']:
        raise ValueError('Wrong checkpoint')
    ds = Dataset(A)
    model = make_model(ds, f'cuda:{rank}').eval().requires_grad_(False)
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    if ck['selected_epoch'] != 67:
        raise ValueError('Wrong epoch')
    model.load_state_dict(ck['model'])
    with torch.inference_mode():
        for role in ROLES:
            ids = ds.roles[role][rank::4]
            out = CACHE / f'{role}-{rank}.npz'
            if out.exists():
                raise FileExistsError(out)
            ns, ms, priors, evidence, probs = [], [], [], [], []
            for gid in ids:
                graph = ds.graph(gid)
                seq = 'validation' if role=='val' else 'predict'
                prior, ell, rho = [], [], []
                for tr in iter_traces(model, graph, gid, seq, 8):
                    logits = tr.prior_logits.double()
                    prior.append(logits[1] - logits[0])
                    cls_edges = edge_log_probs(tr).sum(0)
                    ell.append(cls_edges[1] - cls_edges[0])
                    # Matching numerical centering of the reference edge probability.
                    ar = torch.arange(len(tr.true_k),device=tr.a.device)
                    a = tr.a.double()
                    a = a - a[ar,tr.true_k,None,:]
                    logmass = (a[:,:,None,:] + tr.log_w.double()[:,:,:,None]).logsumexp(1)
                    rho.append(logmass.softmax(1).transpose(1,2))
                ns.append(len(graph.x))
                ms.append(len(graph.edges))
                priors.append(torch.stack(prior).cpu().numpy())
                evidence.append(torch.stack(ell).cpu().numpy())
                probs.append(torch.cat(rho,dim=0).cpu().numpy())
            payload = dict(gid=np.array(ids),n=np.array(ns),m=np.array(ms),
                           g=np.stack(priors),ell=np.stack(evidence),rho=np.concatenate(probs))
            if not all(np.isfinite(values).all() for values in payload.values()):
                raise ValueError('Nonfinite replay')
            write_npz(out,payload)
            print(time.time(),rank,role,len(ids),'COMPLETE',flush=True)


def merge(role, ids):
    parts = [dict(np.load(CACHE / f'{role}-{r}.npz')) for r in range(4)]
    rho = [np.split(p.pop('rho'), 8 * p['m'].cumsum()[:-1]) for p in parts]
    out = {k:np.stack([parts[i%4][k][i//4] for i in range(len(ids))]) for k in parts[0]}
    if out['gid'].tolist()!=ids:
        raise ValueError('Order mismatch')
    out['rho'] = np.concatenate([rho[i%4][i//4] for i in range(len(ids))])
    if out['rho'].shape != (int(8*out['m'].sum()),2,10):
        raise ValueError('Trace mismatch')
    if np.max(np.abs(out['rho'].sum(-1)-1)) > 1e-12:
        raise ValueError('Invalid rho')
    z = out['g']+out['ell']
    pos = -np.logaddexp(0.,-z)
    neg = -np.logaddexp(0.,z)
    def mean_odds():
        return np.logaddexp.reduce(pos,axis=1)-np.logaddexp.reduce(neg,axis=1)
    expected = read(B/'models/cela/zero/predictions.json')['scores'][role]
    diff = np.max(np.abs(mean_odds()-np.array(expected['score'])))
    if expected['ids']!=ids or diff>1e-8:
        raise ValueError(f'Zero replay differs on {role} by {diff}')
    print(role,'max |frozen vs replay zero|',diff,flush=True)
    write_npz(CACHE/(role+'.npz'),out)


def parallel():
    processes = [subprocess.Popen([sys.executable,'-B',__file__,'--rank',str(rank)]) for rank in range(4)]
    roles = read(A/'data/roles.json')
    try:
        for role in ROLES:
            while not all((CACHE/f'{role}-{i}.npz').is_file() for i in range(4)):
                if any(p.poll() not in (0,None) for p in processes):
                    raise RuntimeError('GPU worker failed')
                time.sleep(.5)
            merge(role, roles[role])
        if any(p.wait() for p in processes):
            raise RuntimeError('GPU worker failed')
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
                p.wait()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--rank',type=int)
    args=ap.parse_args()
    parallel() if args.rank is None else worker(args.rank)
