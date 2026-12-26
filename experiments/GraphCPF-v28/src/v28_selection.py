"""Post-verification selection, using only the six registered ACC tables."""
import csv
import numpy as np

from v28_protocol import CFG, IDS, need, put, read, sha
from v28_score import GRID, DIRECTIONS


def pick(means):
    """Six separate ranks; compare the worst rank first, and use candidate ID last."""
    need(means.ndim == 2 and means.shape[0] == len(IDS) and np.isfinite(means).all(),
         "incomplete ACC matrix")
    ranks = np.stack([len(row)+1-np.searchsorted(np.sort(row), row+CFG['verdict']['tie_pp'],
                                                side='right') for row in means])
    # np.lexsort takes its last key as primary. Input order breaks exact ties.
    winner = int(np.lexsort(np.sort(ranks, axis=0))[0])
    return winner, ranks


def parameters(index):
    config = dict(CFG['defaults'])
    need(0 <= index < CFG['exploratory_selection']['candidates'], 'candidate')
    family = 'G' if index < GRID else 'S'
    i = index if family == 'G' else index-GRID + int(index-GRID >= 121)
    axes = CFG['grids'][family]['axes']
    values = np.unravel_index(i, tuple(map(len, axes.values())))
    config.update({field: axes[field][j] for field,j in zip(axes, values, strict=True)})
    return ('R0.G%06d+S121' % i if family == 'G' else 'R0.G102088+S%03d' % i), config


def aggregate(run, dest, freeze, receipt_pins):
    """Require the controller's original six independent verification receipts."""
    need(set(receipt_pins) == set(IDS), 'six receipts required')
    candidates, external = [], []
    for d in IDS:
        verify = run/d/'verify'
        score = run/d/'score'
        need(sha(verify/'receipt.json') == receipt_pins[d], 'verification pin')
        a, b = (read(p/'receipt.json') for p in (score,verify))
        need(a['action']=='score' and b['action']=='verify' and
             a['dataset']==b['dataset']==d and a['global_freeze']==b['global_freeze']==freeze
             and a['label_pin']==b['label_pin'] and a['files']==b['files'], 'unverified unit')
        for name in ('candidates.npz','disrfm.csv'):
            need(all(sha(p/'tables'/name)==b['files'][name] for p in (score,verify)),
                 'changed selection input')
        with np.load(verify/'tables'/'candidates.npz',allow_pickle=False) as f:
            x=f['ACC']
        need(x.shape==(194642,2,13) and np.isfinite(x).all() and
             np.allclose(x[:,:,0],x[:,:,1:].mean(2),rtol=0,atol=1e-10), 'candidate shape')
        candidates.append(x)
        with (verify/'tables'/'disrfm.csv').open() as f:
            external.append({(r['source'],r['target']):float(r['DisRFM-H'])
                             for r in csv.DictReader(f)})
    winner,ranks=pick(np.stack([x[:,0,0] for x in candidates]))
    default=102088
    key,config=parameters(winner)
    with (dest/'uniform.csv').open('x', newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['dataset','source','target','key','ACC','direct','default','H',
                         'vs_direct_pp','vs_default_pp','vs_H_pp','rank','default_rank'])
        for i,d in enumerate(IDS):
            x=candidates[i]
            for j,(s,t) in enumerate([('Avg','Avg'),*DIRECTIONS]):
                ref=external[i][str(s),str(t)]
                acc,direct=x[winner,:,j]
                base=x[default,0,j]
                writer.writerow([d,s,t,key,acc,direct,base,ref,acc-direct,acc-base,acc-ref,
                                 ranks[i,winner] if j==0 else '', ranks[i,default] if j==0 else ''])
    return put(dest/'uniform.json',dict(freeze=freeze,receipts=receipt_pins,selection=key,
               config=config,candidate_index=winner,ranks=dict(zip(IDS,ranks[:,winner].tolist())),
               table_sha256=sha(dest/'uniform.csv'),population='development',post_hoc=True))
