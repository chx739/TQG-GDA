"""Render compact experiment tables from the verified JSON."""
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

R = json.loads(Path("results_aggregate.json").read_text())
U = R["units"]
BLOCKS = ("W_cls", "W_L")
HS = ("1", "2")
KEYS = ("nll", "acc", "auc")
ERRS = ("unseen", "label", "readout", "single_class_support")
METHODS = ("source_ce", "graph_reweight", "local_recombine_h1", "local_recombine_h2",
           "shuffled_recombine_h1", "shuffled_recombine_h2", "target_oracle")
REFS = ("gine_raw", "wl_raw", "fixed_fusion", "size_weighted_wl")
RMS = (0.05, 0.10, 0.20, 0.40)
TASKS = {f"M{s}→M{t}": [u for u in U if u["source"] == s and u["target"] == t]
         for s in range(4) for t in range(4) if s != t}
GROUPS = {
    "全部": U,
    "升规模": [u for u in U if u["source"] > u["target"]],
    "降规模": [u for u in U if u["source"] < u["target"]],
}
ALL = TASKS | GROUPS


def av(items):
    return mean(numbers) if (numbers := [x for x in items if x is not None]) else None


def dnum(x, fmt=".3f"):
    return "—" if x is None else format(x, fmt)


def frow(*cols):
    return "| " + " | ".join(str(c) for c in cols) + " |"


def table(cols, rows):
    return "\n".join([frow(*cols), frow(*(["---"] * len(cols))), *(frow(*r) for r in rows)])


def grad(b, h, u):
    return u["decomposition"][b][h]


def gradient_table(b, h, groups):
    rows = []
    for name, units in groups.items():
        d = [grad(b, h, u) for u in units]
        r = [x["raw"] for x in d]
        n = [x["normalized"] for x in d]
        raw = lambda k: av(y[k] for y in r)
        norm = lambda k: av(y[k] for y in n)
        dec = lambda k: av(x["decomposition"][k] for x in r)
        p = av(x["decomposition"]["projection"]["frequency"] for x in r)
        c = av(x["decomposition"]["cosine"]["frequency__remainder"] for x in r)
        rows.append((name, dnum(100*av(x["coverage"] for x in d), ".2f"),
                     dnum(raw("cosine_source")), dnum(raw("cosine_candidate")),
                     "/".join(dnum(v) for v in (raw("cosine_correction"), norm("cosine_correction"))),
                     "/".join(dnum(v) for v in (raw("squared_error_ratio"), norm("squared_error_ratio"))),
                     "/".join(dnum(v, "+.4f") for v in (raw("descent_projection_gain"), norm("descent_projection_gain"))),
                     dnum(dec("total_norm")), f"{100*p:+.1f}/{100*(1-p):+.1f}", dnum(c)))
    return table(("方向","覆盖 %","cos 源","cos 重组","cos 修正 raw/norm","残差平方比 raw/norm",
                  "下降投影增量 raw/norm","偏移范数","有符号投影 F/E %","cos(F,E)"),rows)


def error_table(b, h, groups):
    rows = []
    for name, units in groups.items():
        ds = [grad(b, h, u)["error"] for u in units]
        pr = [dnum(100*av(d["projection"][k] for d in ds), "+.1f") for k in ERRS]
        ns = [dnum(av(d["norms"][k] for d in ds)) for k in ERRS]
        cs = [dnum(av(d["cosine"][f"{a}__{b}"] for d in ds), "+.2f")
              for a,b in combinations(ERRS, 2)]
        rows.append((name,dnum(av(d["total_norm"] for d in ds)), "/".join(ns),"/".join(pr),"/".join(cs)))
    return table(("方向","残差范数","U/L/R/S 范数","U/L/R/S 有符号投影 %","两两余弦 UL/UR/US/LR/LS/RS"), rows)


def cond_table(b, h, groups):
    rows = []
    for name, units in groups.items():
        ds = [grad(b, h, u) for u in units]
        c = lambda family, k: av(d[family][k] for d in ds)
        co = "conditional"
        sm = "conditional_same_label"
        cross = "conditional_cross_label"
        rows.append((name,dnum(c(co,"cosine")),dnum(c(co,"rel_bias")),
                     dnum(100*c(co,"flip"),".2f"),dnum(100*c(co,"anti_aligned"),".2f"),
                     dnum(c(sm,"cosine")),dnum(c(sm,"rel_bias")),dnum(100*c(sm,"flip"),".2f"),
                     dnum(c(cross,"cosine")), dnum(100*c(cross,"flip"),".2f"),
                     dnum(100*av(d["support_mismatch_mass"] for d in ds),".3f")))
    return table(("方向","混合 cos","混合相对偏差","混合翻转 %","负 cos 质量 %","同标签 cos",
                  "同标签相对偏差","同标签翻转 %","跨标签 cos","跨标签翻转 %","缺类质量 %"),rows)


def update(b, method, i, group):
    return [mean(u["updates"][b][method][i]["delta"][k] for u in group) for k in KEYS]


def ds(vals):
    return "/".join(f"{v:+.4f}" if i == 0 else f"{v:+.2f}" for i,v in enumerate(vals))


def update_table(b, groups, js=range(4), methods=METHODS):
    rows = []
    for i in js:
        for method in methods:
            rows.append((f"{RMS[i]:.2f}", method, *(ds(update(b, method, i, g)) for g in groups.values())))
    return table(("RMS","方法",*groups),rows)


def local_table(b):
    rows = []
    for i in range(4):
        for h in HS:
            rows.append((f"{RMS[i]:.2f}",h,*(ds(update(b, "local_raw_h"+h, i, g)) for g in GROUPS.values())))
    return table(("RMS","WL 深度",*GROUPS),rows)


def reference_table(groups):
    def ext(name, g):
        if name in TASKS:
            return [f"{v:.1f}±{s:.1f}" for v,s in R["disrfm_table22_acc_mean_sd"][name].values()]
        keys = {f"M{u['source']}→M{u['target']}" for u in g}
        return [f"{mean(R['disrfm_table22_acc_mean_sd'][k][v][0] for k in keys):.2f}" for v in ("E","S","H")]
    rows = []
    for name, g in groups.items():
        refs = []
        for method in REFS:
            refs.append("/".join(f"{mean(u['references'][method][k] for u in g):.{4 if k=='nll' else 2}f}"
                                 for k in KEYS))
        rows.append((name,*refs,*ext(name,g)))
    return table(("方向","GINE","WL","fixed_fusion","size_weighted_wl","DisRFM-E","DisRFM-S","DisRFM-H"),rows)


def top_table(b,h):
    reports = defaultdict(list)
    for u in U:
        for v in grad(b,h,u)["top20"]:
            reports[v["color"]].append(v)
    top = sorted(reports.values(), key=lambda samples: -sum(v["target_mass"] for v in samples))[:20]
    rows = []
    for rs in top:
        def central(k):
            use = [(r[k], r["target_mass"]) for r in rs if r[k] is not None]
            return sum(v*w for v,w in use)/sum(w for v,w in use) if use else None
        a = rs[0]
        rows.append((a["color"], len(rs), dnum(100*sum(r["target_mass"] for r in rs)/36,".3f"),
                     dnum(central("cosine")),dnum(central("rel_bias")),
                     dnum(100*central("flip"),".2f") if central("flip") is not None else "—",
                     "`"+json.dumps(a["signature"],separators=(",",":"))+"`"))
    return table(("颜色","进入 Top-20 单元数","目标质量 %","cos","相对偏差","翻转 %","颜色签名"), rows)


def notes():
    print(R["domains"])
    print("wall seconds", *(R[n+"_seconds"] for n in ("train","blind","score")))
    print("graph_weights ESS", min(u["graph_weights"]["ess_fraction"] for u in U),
          max(u["graph_weights"]["ess_fraction"] for u in U))
    print("ridge converged", sum(u["reference_fit"]["ridge_converged"] for u in U))
    print("checks", max(max(grad(b,h,u)["checks"].values()) for b in BLOCKS for h in HS for u in U),
          max(grad(b,h,u)["error"]["closure"] for b in BLOCKS for h in HS for u in U))
    print("rms maxerr", max(abs(x["rms"] - value["target_rms"]) for u in U for b in BLOCKS
          for vs in u["updates"][b].values() for value in vs for x in value["trials"]))
    for b in BLOCKS:
        for h in HS:
            for group, units in GROUPS.items():
                d = [grad(b,h,u) for u in units]
                r = [x["raw"] for x in d]
                print(b,h,group,"alignment improves",sum(x["cosine_candidate"]>x["cosine_source"] for x in r),
                      "error improves",sum(x["squared_error_ratio"]<1 for x in r),
                      "neg F-E",sum(x["decomposition"]["cosine"]["frequency__remainder"]<0 for x in r),
                      "pos oracle cosine",sum(x["cosine_candidate"]>0 for x in r),
                      "mean projections src cand", av(x["descent_source_projection"] for x in r),
                      av(x["descent_candidate_projection"] for x in r))
            for i in (1,2):
                for alt in ("source_ce","graph_reweight","shuffled_recombine_h"+h):
                    wins = [sum(u["updates"][b]["local_recombine_h"+h][i]["delta"][k] * sign >
                                u["updates"][b][alt][i]["delta"][k]*sign for u in U)
                            for k,sign in zip(KEYS,(-1,1,1))]
                    print(b,h,RMS[i],alt,"wins",wins)
        for m in METHODS:
            print(b,m,"NLL wins", [sum(u["updates"][b][m][i]["delta"]["nll"]<0 for u in U)
                                      for i in range(4)])


def ledger():
    blocks = ["# S15 数据台账",
              "NLL 原尺度，准确率和 AUC 的绝对值使用百分比，变化量使用百分点。向量结果先逐单元计算，后按方向及种子等权平均。U/L/R/S 分别为未见、标签组成、同标签响应及缺类支持。F/E 分别为频率修正和剩余。"]
    for b in BLOCKS:
        for h in HS:
            blocks.extend([f"## {b}，h={h}", gradient_table(b,h,ALL),
                           error_table(b,h,ALL), cond_table(b,h,ALL)])
            blocks.extend(["按进入各单元 Top-20 时的目标质量累计排序。完整逐单元列表见 JSON。",
                           top_table(b,h)])
    blocks.extend(["## 更新全网格", "每格为 ΔNLL / ΔACC / ΔAUC。",])
    for b in BLOCKS:
        blocks.extend([f"### {b}，全量与规模分组",update_table(b,GROUPS),local_table(b)])
        for name, g in TASKS.items():
            blocks.extend([f"#### {b}，{name}",update_table(b,{name:g})])
    blocks.extend(["## 固定参考", "本地每格为 NLL / ACC / AUC。DisRFM 单方向为论文 ACC 均值 ± 标准差，分组为各方向均值的宏平均。",
                   reference_table(ALL), "论文数据见 [DisRFM arXiv v2，Table 22](https://arxiv.org/pdf/2602.00656#page=42)。"])
    Path("REPORT.md").write_text("\n\n".join(blocks)+"\n")


if __name__ == "__main__":
    notes()
    ledger()
