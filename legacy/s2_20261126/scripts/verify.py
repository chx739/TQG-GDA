"""Verify the completed S2 archive without parsing any label records."""
import argparse
import ast
import csv
import math
from pathlib import Path

from cela.artifacts import digest, read_json, write_json
import torch

from .score import MODES


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def expect(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(run, config):
    fr, final = (read_json(run/name) for name in ('FROZEN.json','FINAL.json'))
    fr_sha = digest(run/'FROZEN.json')
    receipt = read_json(run/'score/receipt.json')
    expect(final['freeze_sha256']==fr_sha==receipt['freeze_sha256'], 'freeze identity differs')
    for layer in (fr,final):
        for name,h in layer['members'].items():
            expect(digest(run/name)==h, f'changed artifact {name}')
    expect(fr['plan_sha256']==digest(config),'plan differs')
    expect(fr['inputs_sha256']==digest(run/'inputs/inputs.json'),'input receipt differs')
    points,pairs = rows(run/'score/metrics.csv'),rows(run/'score/paired.csv')
    expect(len(points)==36 and len(pairs)==48,'unexpected score coverage')
    all_inputs = read_json(run/'inputs/inputs.json')
    plan = read_json(config)
    history_root = Path(plan['tsba'])/plan['historical']
    evidence = {}
    for setting,info in all_inputs.items():
        evidence[setting] = {}
        for arm in ('full_graph','cela'):
            home = run/setting/arm
            h = read_json(home/'history.json')
            best = min(h['history'],key=lambda x:(x['ce'],x['epoch']))
            state,cp = (torch.load(home/name,weights_only=True,map_location='cpu')
                        for name in ('latest.pt','source.pt'))
            expect(h['source_sha256']==digest(home/'source.pt') and h['best_epoch']==best['epoch']
                   and state['epoch']==100 and cp['best_epoch']==best['epoch']
                   and [x['epoch'] for x in h['history']]==list(range(1,101))
                   and cp['validation_ce']==[x['ce'] for x in h['history']]
                   and all(torch.equal(v,state['best'][k]) for k,v in cp['model'].items()),
                   f'inconsistent source checkpoint {setting}/{arm}')
            evidence[setting][arm] = dict(best_epoch=best['epoch'],ce=best['ce'],accuracy=best['accuracy'])
        evidence[setting]['directions'] = {}
        for target in plan['targets']:
            t = f'M{target}'
            local = run/'inputs'/setting
            d = info['directions'][str(target)]
            path = local/f'{t}.json'
            histor = history_root/d['historical_path']
            expect(digest(path)==d['manifest_sha256'] and digest(local/f'{t}-index.json')==d['index_sha256']
                   and digest(histor)==d['historical_sha256'], f'inconsistent manifests {setting}/{t}')
            roles = read_json(path)['roles']
            old = read_json(histor)['ids']
            expect([roles[k] for k in ('train','val','A','H')]==[old[k] for k in ('source','validation','adapt','holdout')],
                   f'inconsistent IDs {setting}/{t}')
            a,z = (read_json(run/setting/t/name) for name in ('adaptation.json','predictions.json'))
            expect(roles['H']==receipt['H'][f'{setting}/{t}']==[int(x['id']) for x in z['records']]
                   and roles['A']==list(map(int,a['ids'])),f'inconsistent A/H receipt {setting}/{t}')
            seen = {x['method']:x for x in points if x['setting']==setting and int(x['target'])==target}
            expect(set(seen)==set(MODES),f'incomplete score roster {setting}/{t}')
            for method,x in seen.items():
                tn,fp,miss,tp = [v for line in ast.literal_eval(x['confusion']) for v in line]
                expect(tn+fp+miss+tp==len(roles['H']) and
                    fp+tp==int(x['positives'])==sum(g['decisions'][method] for g in z['records']) and
                    miss+tp==int(x['actual_positives']) and math.isclose((tn+tp)/len(roles['H']),float(x['accuracy']),abs_tol=1e-15),
                    f'scoring counts differ {setting}/{t}/{method}')
            for x in (q for q in pairs if q['setting']==setting and int(q['target'])==target):
                expect(math.isclose(int(x['net'])/len(roles['H']),float(seen[x['left']]['accuracy'])-float(seen[x['right']]['accuracy']),
                                    abs_tol=1e-15),f'paired counts differ {setting}/{t}')
            if z['connected']:
                expect(z['structural_global_max_logp_difference']<=1e-10,f'normalization mismatch {setting}/{t}')
            diag = {m:a['diagnostics'][m] for m in ('prior_only','prior_calibrated')}
            evidence[setting]['directions'][t] = dict(A=len(roles['A']),H=len(roles['H']),connected=z['connected'],
                max_global_logp_difference=z['structural_global_max_logp_difference'],
                moment_target={m:v['moment_target'] for m,v in diag.items()},
                moment_residual={m:v['moment_residual'] for m,v in diag.items()})
    return dict(frozen_sha256=fr_sha,final_sha256=digest(run/'FINAL.json'),
        sealed_prediction_members=len(fr['members']),score_members=len(final['members']),metrics_rows=len(points),paired_rows=len(pairs),
        H_ids=sum(map(len,receipt['H'].values())),per_dataset=evidence)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',required=True,type=Path)
    ap.add_argument('--config',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    args = ap.parse_args()
    evidence = verify(args.run,args.config)
    write_json(args.output,evidence)
    print(f"Verified {evidence['metrics_rows']} metrics, {evidence['paired_rows']} contrasts, {evidence['H_ids']} H IDs")


if __name__=='__main__':
    main()
