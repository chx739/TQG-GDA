"""Blind target decisions and separately authorized diagnostic Oracle selection."""
from folds import reference_fold
from pathlib import Path
import numpy as np
from access import EXP, archive, permitted_oracle_ids, read_oracle
from seal import load, save, model_path, unit_paths
import ranking
import selector
import ce_baseline

PLAN = load(EXP/'configs/plan.json')
LAM = (0.,0.5,1.)
FIXED = ('gine','mid','wl')

def batch(model, ids, labels=None):
    rows = [model['scores'][str(i)] for i in ids]
    data = {k:np.asarray([r[k] for r in rows]) for k in ('s','t','w','size')}
    data['ids'] = list(ids)
    if labels is not None:
        data['y'] = np.asarray(labels,int)
    return data

def make_ref(b):
    return ranking.fit_reference(b['ids'],b['s'],b['t'])

def choose_supervised(b, ref, y):
    if not len(y):
        return dict(selected_lambda=0., delta_tp=[0,0,0],tp=[0,0,0],in_sample_ceiling=None,k=0,n=0)
    k = int((b['s']>0).sum())
    truth = np.asarray(y,int)
    tps = []
    for lam in LAM:
        scores,_ = ranking.predict(ref,b['ids'],b['s'],b['t'],lam)
        mask = ranking.topk(b['ids'],scores,k,secondary=b['s'] if lam==0.5 else None)
        tps.append(int(truth[np.asarray(mask,bool)].sum()))
    gains = [v-tps[0] for v in tps]
    return dict(selected_lambda=0. if ref['k_r'] in (0,ref['n']) else LAM[int(np.argmax(tps))],delta_tp=gains,tp=tps,
                in_sample_ceiling=max(gains),k=k,n=len(y))

def make_decision(model, split, seed, track, case):
    roster = model['roles']['targets']['S3' if case.startswith('S3') else case]
    dev = archive()[1]['roles']
    base = archive()[0]
    expected = {'A':dev['fit'],'H':dev['eval']} if case.startswith('S3') else {
        key:base[key][f'mutagenicity_{split}/t{case[1:]}'] for key in ('A','H')}
    if any(list(roster[key])!=list(expected[key]) for key in ('A','H')):
        raise ValueError('Target roster differs from registration')
    salt = PLAN['reference']['sensitivity' if case=='S3_alt' else 'primary']
    ar, aj = reference_fold(roster['A'],salt)
    if set(ar)&set(aj) or set(roster['H'])&set(roster['A']) or min(len(ar),len(aj))<1:
        raise ValueError('Invalid target partition')
    calids = model['roles']['cal']
    cal = batch(model,calids,[model['cal_labels'][str(i)] for i in calids])
    ref = make_ref(batch(model,ar))
    judge = batch(model,aj)
    hold = batch(model,roster['H'])
    source_fixed = choose_supervised(cal,make_ref(cal),cal['y'])
    struct = selector.select(ref,cal,judge,seed=PLAN['selection']['seed'],n_boot=PLAN['selection']['bootstrap'])
    ce = ce_baseline.fit_ce(cal,cal['y'],judge,independent=track=='B',seed=seed)
    scores, actions = {}, {}
    for lam,key in zip(LAM,FIXED):
        s,d = ranking.predict(ref,hold['ids'],hold['s'],hold['t'],lam)
        scores[key] = np.asarray(s,float).tolist()
        actions[key] = np.asarray(d,int).tolist()
    s,d = ce_baseline.apply_ce(ce,hold)
    scores['ce'] = np.asarray(s,float).tolist()
    actions['ce'] = np.asarray(d,int).tolist()
    if not all(np.isfinite(vals).all() for vals in scores.values()):
        raise ValueError('Nonfinite prediction')
    return dict(track=track,split=split,seed=seed,case=case,reference_ids=ar,judge_ids=aj,
        H=hold['ids'],reference=ref,source_fixed=source_fixed,structure=struct,ce=ce,scores=scores,
        actions=actions,W=hold['w'].tolist(),size=hold['size'].tolist(),
        H_raw={'s':hold['s'].tolist(),'t':hold['t'].tolist()})

def blind():
    for split, seed, track, case, path in unit_paths():
        model = load(model_path(split,seed,track))
        save(path,make_decision(model,split,seed,track,case))
        print('BLIND',split,seed,track,case,flush=True)

def oracle():
    for split, seed, track, case, path in unit_paths():
        d = load(path)
        ids = permitted_oracle_ids(split,case,d['judge_ids'])
        y = read_oracle(split,case,ids)
        b = batch(load(model_path(split,seed,track)),ids)
        choice = choose_supervised(b,d['reference'],[y[i] for i in ids])
        save(path.with_suffix('.oracle.json'),dict(choice,ids=ids,heldout_excluded=True,
            diagnostic_only=True,reference_salt=PLAN['reference']['sensitivity' if case=='S3_alt' else 'primary'],
            frozen_holdout_score=d['scores'][FIXED[LAM.index(choice['selected_lambda'])]],
            frozen_holdout_action=d['actions'][FIXED[LAM.index(choice['selected_lambda'])]]))

