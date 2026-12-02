"""S6B read-only size, normalization, ranking and first-order response diagnostics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit, log_expit, logsumexp
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from b_score import A, B, CELA, SPLITS, pair_change, prediction, ranking_metrics, read, seal, sha, target_labels

WARNING = "DIAGNOSTIC ONLY - NOT FOR UDA REPORTING OR MODEL SELECTION"
ALPHAS = (-5, -2, -1, -.5, 0, .5, 1, 2, 5)
ROLE_TITLES = {"val":"H1 验证", "H0_H":"H0 留出", "H3_H":"H3 留出"}
SCORE_TITLES = {"g":"仅先验", "ell":"仅结构", "z":"原始总分", "g+ell/m":"先验＋结构/m",
                "ell/m":"仅结构/m", "g+ell/sqrt(m)":"先验＋结构/√m"}
KEYS = ["roc_auc", "average_precision", "pr_auc_trapezoid"]


def ensemble_log_odds(z):
    return logsumexp(log_expit(z), axis=1) - logsumexp(log_expit(-z), axis=1)


def response(rho, lengths, zs, eta):
    """Apply local class normalizers in the single connected component."""
    n = len(lengths)
    gradient = np.zeros((n, 8, 10), dtype=np.float64)
    shifted = np.zeros((n, 8, len(ALPHAS)), dtype=np.float64)
    typed = np.asarray(ALPHAS)[:, None] * np.asarray(eta)
    weight = np.exp(typed - typed.max(axis=1, keepdims=True)).T
    positions = np.r_[0, np.cumsum(lengths) * 8]
    if rho.shape != (positions[-1], 2, 10):
        raise ValueError("Candidate statistic shape mismatch")
    for first in range(0, n, 96):
        end = min(n, first + 96)
        mass = rho[positions[first]:positions[end]]
        if not np.isfinite(mass).all() or (mass<0).any() or not np.allclose(mass.sum(axis=2),1,atol=1e-9,rtol=0):
            raise ValueError("Invalid source class-conditional token mass")
        step_lens = np.repeat(lengths[first:end], 8)
        starts = np.r_[0,np.cumsum(step_lens)[:-1]]
        ok = step_lens>0
        if ok.any():
            tangent = mass[:, 0] - mass[:, 1]
            norm = np.log((mass.reshape(-1,10) @ weight).reshape(len(mass),2,-1))
            per_step = norm[:,0] - norm[:,1]
            grad = gradient[first:end].reshape(-1,10)
            grad[ok] = np.add.reduceat(tangent, starts[ok], axis=0)
            shift = shifted[first:end].reshape(-1,len(ALPHAS))
            shift[ok] = np.add.reduceat(per_step, starts[ok], axis=0)
    # The graph-wise zero endpoint is shared by all alpha.
    scores = np.column_stack([ensemble_log_odds(zs+shifted[:,:,k]) for k in range(len(ALPHAS))])
    # Chain rule for logit(mean(sigmoid(z_p))): weighted signed order tangents.
    lp = log_expit(zs)
    ln = log_expit(-zs)
    w = np.exp(lp+ln+np.log(8.)-logsumexp(lp,axis=1,keepdims=True)-logsumexp(ln,axis=1,keepdims=True))
    return scores, gradient.mean(axis=1), np.einsum('ij,ijk->ik',w,gradient)


def gradient_stats(b):
    norms = np.linalg.norm(b, axis=1)
    singular = np.linalg.svd(np.cov(b, rowvar=False), compute_uv=False)
    return {"mean_norm":float(norms.mean()), "median_norm":float(np.median(norms)), "p95_norm":float(np.quantile(norms,.95)),
            "covariance_singular_values":singular.tolist(),"first_share":float(singular[0]/singular.sum()),
            "first_two_share":float(singular[:2].sum()/singular.sum())}


def absolute_stats(x):
    return dict(zip(("p50","p95","max"),np.quantile(np.abs(x), [.5,.95,1.]).tolist()))


def evaluate_role(role, ids, labels, frozen, cache, outfile):
    gid = cache["gid"]
    if not np.array_equal(gid, ids):
        raise ValueError("Replay and registered role IDs differ")
    g, ell, n, m = [cache[k] for k in ("g","ell","n","m")]
    if (g.shape!=(len(gid),8) or ell.shape!=g.shape or not np.isfinite(g+ell).all()
            or not (np.asarray(m)>=0).all()):
        raise ValueError("Invalid orderwise source decomposition")
    y = np.array([labels[int(i)] for i in gid])
    z = g+ell
    denom = np.maximum(1,m[:,None])
    base = frozen["zero"]
    mixed = ensemble_log_odds(z)
    diff = float(np.max(np.abs(mixed-base)))
    if diff>1e-7:
        raise ValueError(f"Replay differs from frozen zero: {role}, {diff}")
    x = dict(g=g,ell=ell,z=z)
    x["g+ell/m"] = g+ell/denom
    x["ell/m"] = ell/denom
    x["g+ell/sqrt(m)"] = g+ell/np.sqrt(denom)
    out = dict(graphs=len(gid),positives=int(y.sum()),max_abs_zero_replay_error=diff,
               max_abs_prior_order_spread=float(np.ptp(g,axis=1).max()))
    out["spearman"]={name:{dim:float(spearmanr(value,size).statistic) for dim,size in (("n",n),("m",m))}
                     for name,value in (("g",g.mean(1)),("ell",ell.mean(1)),("z",z.mean(1)),("y",y))}
    def metrics(scores):
        ret=ranking_metrics(y.tolist(),scores)
        return {k:ret[k] for k in KEYS}
    out["ablation"]={key:{"raw_mean_log_odds":metrics(values.mean(1)),
                          "posterior_average":metrics(base if key=="z" else ensemble_log_odds(values))}
                     for key,values in x.items()}
    fields={"gid":gid,"n":n,"m":m,"y":y,"prior_mean":g.mean(1),"structural_mean":ell.mean(1),
            "raw_total_mean":z.mean(1),"frozen_zero_log_odds":base}
    if role!="val":
        diag = read(CELA/"adaptation"/(role.removesuffix("_H")+".json"))
        assert diag["metrics"]["L"]==1 and abs(sum(diag["eta"]))<1e-8
        scored,b,b_official = response(cache["rho"],m,z,np.asarray(diag["eta"]))
        err1 = float(max(abs(scored[:,ALPHAS.index(1)] - frozen["structural_only"])))
        if err1>1e-7:
            raise ValueError(f"Alpha +1 does not match frozen endpoint: {role} {err1}")
        out["max_abs_structural_replay_error"]=err1
        # Use exact published scores at the two official endpoints once the replay has been checked.
        scored[:,ALPHAS.index(0)] = base
        scored[:,ALPHAS.index(1)] = frozen["structural_only"]
        out["alpha"]=[]
        for j,a in enumerate(ALPHAS):
            pc=pair_change(y,base,scored[:,j])
            met=metrics(scored[:,j])
            if abs(met["roc_auc"]-out["ablation"]["z"]["posterior_average"]["roc_auc"]-pc["delta_roc_auc"])>1e-12:
                raise ValueError("Pair count gain is inconsistent with AUC")
            out["alpha"].append(dict(alpha=a, **met, **pc))
        out["gradient"]=gradient_stats(b)
        out["posterior_average_gradient"]=gradient_stats(b_official)
        out["abs_structural_change"]=absolute_stats(frozen["structural_only"] - base)
        out["abs_zero"]=absolute_stats(base)
        fields["frozen_structural_log_odds"]=frozen["structural_only"]
        for j in range(10):
            fields[f"b_{j}"]=b[:,j]
            fields[f"ensemble_b_{j}"]=b_official[:,j]
    if role=="H3_H":
        out["m_slices"]=[]
        comparisons={"CELA zero":base, "仅结构/m":x["ell/m"].mean(1), "普通 GIN":frozen["gin"],
                     "同输入 GINE":frozen["gine_same"],"WL-SVM":frozen["wl"]}
        for k,idx in enumerate(np.array_split(np.lexsort((gid,m)),5),1):
            yi = y[idx]
            auc={name:ranking_metrics(yi.tolist(),sc[idx])["roc_auc"] if len(np.unique(yi))==2 else None
                 for name,sc in comparisons.items()}
            out["m_slices"].append(dict(bin=k,m_min=int(m[idx].min()),m_max=int(m[idx].max()),graphs=len(idx),
                                        positives=int(yi.sum()),prevalence=float(yi.mean()),auc=auc))
        # AUC decomposes exactly into concordance on within- and across-bin positive-negative pairs.
        # A tie contributes one half, as in the original unified evaluation.
        split=out["m_slices"]
        within_pairs=sum(item["positives"]*(item["graphs"]-item["positives"]) for item in split)
        total_pairs=int(y.sum()*(len(y)-y.sum()))
        out["H3_pair_decomposition"]={}
        for name,sc in comparisons.items():
            credit=sum(item["auc"][name]*item["positives"]*(item["graphs"]-item["positives"])
                       for item in split if item["auc"][name] is not None)
            total_credit=metrics(sc)["roc_auc"]*total_pairs
            out["H3_pair_decomposition"][name]=dict(within_pairs=within_pairs,cross_pairs=total_pairs-within_pairs,
                                                     within_bin_auc=credit/within_pairs,
                                                     across_bin_auc=(total_credit-credit)/(total_pairs-within_pairs))
    with outfile.open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(fields)
        writer.writerows(zip(*fields.values()))
    out["per_graph_csv"]={"filename":outfile.name,"sha256":sha(outfile)}
    return out


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers),
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def triplet(v):
    return "/".join(f"{v[k]:.4f}" for k in KEYS)


def markdown(result):
    r=result["roles"]; roles=list(SPLITS); domains=roles[1:]
    lines=["<!-- "+WARNING+" -->", "", "## 1　尺寸与源结构总分","",
        "每图取八个固定排列。原始总分是八个 log-odds 的算术均值。正式 zero 是八个后验概率的均值再转 log-odds。表中指标顺序为 ROC-AUC / AP / 梯形 PR-AUC。","",
        table(["Spearman，与 n / m","H1 验证","H0 留出","H3 留出"],
              [[name,*[f"{r[d]['spearman'][key]['n']:+.3f} / {r[d]['spearman'][key]['m']:+.3f}" for d in roles]]
               for key,name in (("g","先验"),("ell","结构"),("z","原始总分"),("y","真实标签"))]),"",
        table(["打分器","H1 验证","H0 留出","H3 留出"],
              [[SCORE_TITLES[key],*[triplet(r[d]["ablation"][key]["raw_mean_log_odds"]) for d in roles]] for key in SCORE_TITLES]
              +[["正式 zero（冻结）",*[triplet(r[d]["ablation"]["z"]["posterior_average"]) for d in roles]]]),"",
        "H3 按 (m, 图 ID) 排序等分，相同边数可落在相邻桶。表内为桶内 ROC-AUC，四个已训练模型直接使用冻结预测。",""]
    slices=r["H3_H"]["m_slices"]
    lines += [table(["桶","m","图数","阳性（占比）",*slices[0]["auc"]],
                    [[f"Q{item['bin']}",f"{item['m_min']}–{item['m_max']}",item["graphs"],
                      f"{item['positives']}（{item['prevalence']:.2%}）",*[f"{v:.4f}" if v is not None else "—" for v in item["auc"].values()]]
                     for item in slices]),"",
        "## 3　方向翻转与梯度","",
        table(["α","H0 ROC/AP/PR","H0 净正负对","H3 ROC/AP/PR","H3 净正负对"],
              [[f"{alpha:+g}",*[v for d in domains for v in
                   (triplet(r[d]['alpha'][i]),f"{r[d]['alpha'][i]['net_credit']:+g}")]]
               for i,alpha in enumerate(ALPHAS)]),"",
        "逐图 b 对八个排列的结构 log-odds 梯度取算术均值。下表的实际分数变化用正式的后验平均定义。","",
        table(["域","‖b‖ 均值/中位/p95","协方差首1/首2占比","|更新量| 中位/p95/max","|zero| 中位/p95/max"],
              [[ROLE_TITLES[d],"/".join(f"{r[d]['gradient'][k]:.3g}" for k in ("mean_norm","median_norm","p95_norm")),
                f"{r[d]['gradient']['first_share']:.1%}/{r[d]['gradient']['first_two_share']:.1%}",
                *["/".join(f"{r[d][v][k]:.3g}" for k in ("p50","p95","max")) for v in ("abs_structural_change","abs_zero")]] for d in domains]),"",
        table(["域","b 的 10 个协方差奇异值（降序）"],[[d," / ".join(f"{s:.2g}" for s in r[d]["gradient"]["covariance_singular_values"])] for d in domains]),""]
    return "\n".join(lines).replace("|更新量|","更新量绝对值").replace("|zero|","zero 绝对值")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',type=int,default=0)
    args=parser.parse_args()
    if sha(B/'FROZEN.json')!="cfc2c3e024ab202d8ba030ea7845a844332986919a40263f50cfc58ceec29bf5" or read(B/'FROZEN.json')!=seal():
        raise ValueError("Invalid original joint seal")
    roles=read(A/"data/roles.json")
    labels={int(k):v for k,v in read(A/"data/source_labels.json").items()}
    labels.update(target_labels(roles))
    frozen={name:read(prediction(name))['scores'] for name in ('zero','structural_only','gin','gine_same','wl')}
    result=dict(notice=WARNING,description="All tags and seeds fixed. raw_mean_log_odds is the arithmetic mean of eight log-odds, posterior_average is logit of mean posterior.",
                roles={})
    start=time.monotonic()
    remaining=list(SPLITS)
    while remaining:
        for role in list(remaining):
            file=HERE/"cache"/(role+".npz")
            if file.exists():
                with np.load(file,allow_pickle=False) as cache:
                    by_name={name:np.asarray(obj[role]['score']) for name,obj in frozen.items()}
                    result['roles'][role]=evaluate_role(role,roles[role],labels,by_name,cache,HERE/f'{role}-per-graph.csv')
                remaining.remove(role)
                print(f"Completed {role}",flush=True)
        if remaining:
            if time.monotonic()-start>args.wait:
                raise TimeoutError(f"Waiting for {remaining}")
            time.sleep(1)
    (HERE/"diag13.json").write_text(json.dumps(result,allow_nan=False,ensure_ascii=False,indent=2)+"\n")
    (HERE/"diag13.md").write_text(markdown(result)+"\n")
    print("Complete",flush=True)


if __name__=="__main__":
    main()
