"""Post-seal scoring, paired graph bootstrap and isolated target-label oracles."""
import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from s10_blind import rank_pairs
from s10_io import rng_for
from s10_linear import Scaler, logistic_head, nll
from s10_stats import bootstrap_delta, bootstrap_weights, interval, metrics, sampled_ap, sampled_budget_accuracy

ORACLE = '[DIAGNOSTIC-ORACLE]'


def normalized_influence(graph_gradient, hessian, target_gradient):
    influence = graph_gradient @ np.linalg.solve(hessian,target_gradient)
    return influence-influence.mean()


def _spans(unit, frozen):
    out = {'all':np.arange(len(frozen['h_ids']))}
    if unit.dataset == 'mol' and unit.case == 'H3':
        out['Q5'] = frozen['h_q5']
    return out


def weighted_source_oracle(source,y_s,target,y_h,folds,cfg):
    scaler = Scaler.fit(source)
    source,target = scaler(source),scaler(target)
    rho = cfg['rho']
    base = logistic_head(source,y_s,rho)
    xs = np.column_stack((source,np.ones(len(source))))
    xh = np.column_stack((target,np.ones(len(target))))
    ps = expit(base(source))
    hessian = xs.T @ (xs*(ps*(1-ps))[:,None]) / len(source)
    hessian += np.diag(np.r_[np.full(source.shape[1],rho),1e-10])
    held = np.zeros(len(y_h))
    proofs = []
    for tr,te in folds:
        gradient = xh[tr].T @ (expit(base(target[tr]))-y_h[tr]) / len(tr)
        influence = normalized_influence(xs*(ps-y_s)[:,None],hessian,gradient)
        # Positive influence gives a first-order decrease of train-fold H NLL.
        positives = np.maximum(influence,0.)
        if positives.any() and set(y_s[positives>0]) == {0,1}:
            weights = np.minimum(cfg['max_weight'], positives/positives.mean())
        else:
            weights = np.ones(len(source))
        fit = logistic_head(source,y_s,rho,weights=weights)
        held[te] = fit(target[te])
        proofs.append(dict(min=float(weights.min()), max=float(weights.max()),
                           active=int(np.count_nonzero(weights)), converged=fit.converged))
    return held,proofs,base(target)


def oracle_rows(unit,data,y,spans,cfg):
    if len(np.unique(y)) != 2 or min(np.bincount(y))<cfg['folds']:
        return dict(label=ORACLE,methods={},reason='评价折类别计数不足')
    folds = list(StratifiedKFold(cfg['folds'],shuffle=True,random_state=cfg['seed']).split(y,y))
    size = data['h_sizes']
    result = {}
    def summarize(name,logit,proof):
        result[name] = dict(metrics={key:metrics(y[ix],size[ix],logit[ix],logit[ix],
                            logit[ix] >= 0,0.,data['h_ids'][ix]) for key,ix in spans.items()},proof=proof)

    for kind in ('exposure','bridge'):
        x = data['oracle_'+kind]
        pred,states = np.zeros(len(y)),[]
        for tr,te in folds:
            scale = Scaler.fit(x[tr])
            head = logistic_head(scale(x[tr]),y[tr],cfg['rho'])
            pred[te] = head(scale(x[te]))
            states.append(head.converged)
        summarize('oracle_'+kind,pred,states)
    if unit.case in ('H3','P3'):
        pred,stats,source = weighted_source_oracle(data['oracle_source'],data['oracle_sy'],
                                                  data['oracle_h'],y,folds,cfg)
        summarize('oracle_source_reweight',pred,stats)
        summarize('source_ridge_reference',source,[])
    return dict(label=ORACLE,methods=result,test_ids=[data['h_ids'][te] for _,te in folds])


def score_unit(unit, meta, frozen, y, plan):
    scores, comparisons, draws = {},{},{}
    spans = _spans(unit,frozen)
    ids, sizes = frozen['h_ids'],frozen['h_sizes']
    for sub, ix in spans.items():
        sy,sv = y[ix],sizes[ix]
        scores[sub] = {}
        comparisons[sub] = {}
        draws[sub] = {}
        # Draw once per sample and use canonical graph ID order. Seeds sharing
        # a Mutagenicity direction use the same multiplicities even if order differs.
        sort = np.argsort(ids[ix],kind='stable')
        weight = bootstrap_weights(len(ix),plan['bootstrap'],
                                   rng_for(plan,unit.dataset,unit.backbone if unit.dataset=='mut' else unit.case,
                                           unit.case,sub,'paired-bootstrap'))[:,np.argsort(sort)]
        for name,params in meta['methods'].items():
            score, log, call = (frozen[name+'__'+k][ix] for k in ('H','H_logit','H_call'))
            cut = params['cut']
            if unit.dataset == 'mut' and sub!='all':
                cut = int(np.count_nonzero(frozen['gine_raw__H'][ix] > 0))
            tie = frozen.get(name+'__tie')
            scores[sub][name] = metrics(sy,sv,score,log if params['calibrated'] else None,
                                       call,cut,ids[ix],tie[ix] if tie is not None else None)
        rates = weight.sum(axis=1)
        budget = weight @ (frozen['gine_raw__H'][ix] > 0)
        weight_float = weight.astype(np.float64)

        def boot_scores(name):
            score,log,call = (frozen[name+'__'+k][ix] for k in ('H','H_logit','H_call'))
            tie = frozen.get(name+'__tie')
            if unit.dataset=='mut':
                eq = sampled_budget_accuracy(sy,score,weight,ids[ix],budget,tie[ix] if tie is not None else None)
            else:
                eq = (weight_float @ ((score>=meta['methods'][name]['cut'])==sy)) / rates
            return dict(ap=sampled_ap(sy,score,weight),nll=(weight_float @ nll(sy,log))/rates,
                        brier=(weight_float @ (expit(log)-sy)**2)/rates,
                        natural_acc=(weight_float @ (call==sy))/rates,equal_acc=eq)

        for family,view,at,st in rank_pairs(plan):
            names = {'auc':None,'same_v':0,'near_v':2}
            row, raw = {},{}
            for metric,radius in names.items():
                target, control = scores[sub][at][metric],scores[sub][st][metric]
                if radius is not None:
                    target, control = target['auc'],control['auc']
                diff = bootstrap_delta(sy,sv,frozen[at+'__H'][ix],frozen[st+'__H'][ix],weight,radius)
                row[metric] = dict(delta=float(target-control) if target is not None and control is not None else None,
                                   **interval(diff))
                raw[metric] = [float(v) if np.isfinite(v) else None for v in diff]
            a_aux,s_aux=boot_scores(at),boot_scores(st)
            for metric in a_aux:
                target,control = scores[sub][at][metric],scores[sub][st][metric]
                diff = a_aux[metric]-s_aux[metric]
                row[metric] = dict(delta=float(target-control) if target is not None and control is not None else None,
                                   **interval(diff))
                raw[metric] = [float(v) if np.isfinite(v) else None for v in diff]
            comparisons[sub][f'{family}|{view}'] = row
            draws[sub][f'{family}|{view}'] = raw
    return dict(unit=vars(unit),scores=scores,paired_delta=comparisons,bootstrap_draws=draws,
                diagnostic_oracle=oracle_rows(unit,frozen,y,spans,plan['oracle']))
