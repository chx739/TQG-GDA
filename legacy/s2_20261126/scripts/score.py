"""Seal six label-free prediction sets, then score once from historical H offsets."""
import argparse
import csv
import io
from pathlib import Path
import subprocess

import numpy as np

from cela.artifacts import digest, output_file, read_json, write_json
from cela.metrics import equal_positive_corrections, metrics
from . import inputs


MODES = ('full_graph','zero','structural_only','prior_only','prior_calibrated','v2_global')
PAIRS = (('structural_only','zero'),('prior_only','zero'),('prior_calibrated','prior_only'),
         ('prior_calibrated','structural_only'),('prior_calibrated','full_graph'),('zero','full_graph'),
         ('prior_calibrated','zero'),('v2_global','structural_only'))


def collect(run, plan, receipt):
    predictions, members = {}, {}
    for setting in plan['datasets']:
        for domain in plan['targets']:
            target = f'M{domain}'
            prefix = run/setting/target
            cfg = inputs.task_config(run/'inputs',plan,setting,domain,receipt)
            roles = read_json(cfg['data']['manifest'])['roles']
            path = prefix/'predictions.json'
            blob = read_json(path)
            sources = {name:run/setting/name/'source.pt' for name in ('cela','full_graph')}
            if (blob['sources'] != {n:digest(p) for n,p in sources.items()}
                    or blob['role_sha256']!=digest(cfg['data']['manifest'])
                    or blob['adaptation_sha256']!=digest(prefix/'adaptation.json')
                    or [int(row['id']) for row in blob['records']]!=roles['H']):
                raise PermissionError(f'deployment artifact differs: {setting}/{target}')
            if any(set(r['log_probability'])!=set(MODES) or set(r['decisions'])!=set(MODES)
                   for r in blob['records']):
                raise PermissionError('unexpected method roster')
            matrix = {m: np.asarray([row['log_probability'][m] for row in blob['records']]) for m in MODES}
            actions = {m:np.asarray([r['decisions'][m] for r in blob['records']]) for m in MODES}
            for m,z in matrix.items():
                if (z.shape != (len(roles['H']),2) or not np.isfinite(z).all()
                        or not np.allclose(np.logaddexp(z[:,0],z[:,1]),0.,rtol=0.,atol=1e-8)
                        or not np.array_equal(actions[m],z.argmax(1))):
                    raise ValueError(f'invalid natural posterior or decision: {setting}/{target}/{m}')
            predictions[setting,domain] = (roles['H'],matrix,actions,blob['class_values'])
            for member in (path, prefix/'adaptation.json',*sources.values()):
                members[str(member.relative_to(run))] = digest(member)
    return predictions, members


def paired(y, a, b, draws):
    ok_a, ok_b = a==y,b==y
    corrected = int((ok_a&~ok_b).sum())
    harmed = int((~ok_a&ok_b).sum())
    diff = ok_a.astype(np.int64)-ok_b.astype(np.int64)
    interval = np.quantile(diff[draws].mean(1),[.025,.975])
    return dict(corrected=corrected,harmed=harmed,net=corrected-harmed,
                accuracy_pp=100*float(diff.mean()),ci_low_pp=100*float(interval[0]),
                ci_high_pp=100*float(interval[1]))


def write_csv(path, rows):
    stream = io.StringIO()
    w = csv.DictWriter(stream,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    with output_file(path) as tmp:
        tmp.write_text(stream.getvalue(),encoding='utf-8')


def evaluate(run, plan, prepared, predictions, freeze_sha):
    # This is the only opening of historical graph class records outside S/V.
    metrics_rows, contrast_rows, access = [], [], {}
    for (setting, target),(ids,logp,actions,class_values) in predictions.items():
        y = np.asarray(inputs.score_labels(prepared[setting],ids))
        ident = dict(setting=setting,source=0,target=target,seed=plan['seed'],n=len(ids))
        if class_values!=[int(v) for v in ([0,1] if setting=='mutagenicity_edge' else [1,2])]:
            raise PermissionError('unexpected historical class orientation')
        access[f'{setting}/M{target}'] = ids
        probs = {m:np.exp(z) for m,z in logp.items()}
        for method in MODES:
            values = metrics(probs[method],y,decisions=actions[method],log_probabilities=logp[method])
            metrics_rows.append(ident|dict(method=method,accuracy=values['accuracy'],
                ba=values['balanced_accuracy'],auroc=values['auroc'],nll=values['nll'],
                macro_f1=values['macro_f1'],positives=values['predicted_counts'][1],actual_positives=values['class_counts'][1],
                confusion=values['confusion_matrix']))
        draws = np.random.default_rng(plan['seed']).integers(len(ids),size=(plan['bootstrap_samples'],len(ids)))
        for left,right in PAIRS:
            p = paired(y,actions[left],actions[right],draws)
            equal = equal_positive_corrections(probs[right],probs[left],y,ids=ids,
                    reference_log_probabilities=logp[right],candidate_log_probabilities=logp[left])
            contrast_rows.append(ident|dict(left=left,right=right,**p,
                same_n_positive=equal['positive_count'],same_corrected=equal['corrected'],
                same_harmed=equal['harmed'],same_net=equal['net_corrections'],
                same_accuracy_pp=100*equal['net_correction_rate']))
        print(f'SCORED {setting}/M{target} H={len(ids)} methods={len(MODES)}',flush=True)
    return metrics_rows,contrast_rows,dict(freeze_sha256=freeze_sha,H=access)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('freeze','score'))
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--freeze-sha256')
    a = p.parse_args()
    if (a.phase=='score')!=(a.freeze_sha256 is not None):
        p.error('provide --freeze-sha256 only for score')
    if subprocess.check_output(['git','branch','--show-current'],text=True).strip() != 'cela-v3':
        p.error('S2 runs on the cela-v3 branch')
    run,plan = a.output.resolve(),read_json(a.config)
    receipt = read_json(run/'inputs/inputs.json')
    lock = run/'FROZEN.json'
    if a.phase=='score' and digest(lock)!=a.freeze_sha256:
        raise PermissionError('unrecognized frozen prediction manifest')
    predictions,members = collect(run,plan,receipt)
    expected = dict(members=members,plan_sha256=digest(a.config),inputs_sha256=digest(run/'inputs/inputs.json'))
    if a.phase=='freeze':
        write_json(lock,expected)
        print(f'FROZEN {digest(lock)} directions={len(predictions)}',flush=True)
        return
    if read_json(lock)!=expected or digest(lock)!=a.freeze_sha256:
        raise PermissionError('scope or predicted results changed after freeze')
    if (run/'FINAL.json').exists():
        raise FileExistsError(run/'FINAL.json')
    from tempfile import TemporaryDirectory
    from os import rename
    score_path = run/'score'
    if score_path.exists():
        # Recover the score archive when publication was interrupted after directory rename.
        receipt_path = score_path/'receipt.json'
        if read_json(receipt_path)['freeze_sha256']!=a.freeze_sha256:
            raise PermissionError('incomplete score belongs to another freeze')
    else:
        with TemporaryDirectory(dir=run,prefix='.score-') as tmp:
            scratch = Path(tmp)
            rows,pairs,access = evaluate(run,plan,receipt,predictions,a.freeze_sha256)
            write_csv(scratch/'metrics.csv',rows)
            write_csv(scratch/'paired.csv',pairs)
            write_json(scratch/'receipt.json',access)
            rename(scratch,score_path)
    result = {f'score/{name}':digest(score_path/name) for name in ('metrics.csv','paired.csv','receipt.json')}
    write_json(run/'FINAL.json',dict(freeze_sha256=a.freeze_sha256,members=result))
    print('FINAL',digest(run/'FINAL.json'),flush=True)


if __name__ == '__main__':
    main()
