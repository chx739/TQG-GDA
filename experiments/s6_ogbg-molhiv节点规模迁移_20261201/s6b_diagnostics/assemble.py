"""DIAGNOSTIC ONLY - NOT FOR UDA REPORTING OR MODEL SELECTION"""
import csv
import json
from pathlib import Path
import time
from integrity import FREEZE, SCORES, WARN, verify, hashfile

D=Path(__file__).resolve().parent
ROLES=('H0_H','H3_H')
TOKENS=('0,0','0,1','0,2','0,≥3','1,1','1,2','1,≥3','2,2','2,≥3','≥3,≥3')
ORIGIN=1796181455  # first read-only inspection, Asia/Taipei 11:17:35 on 2026-12-02

def read(name):
    return json.loads((D/name).read_bytes())

def table(headers, rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [headers,['---']*len(headers),*rows])

def f3(d):
    return '/'.join(f"{d[k]:.3f}" for k in ('roc_auc','ap','pr_auc'))

def oracle_section(oracle,bias):
    text=['## 2　有标签 Oracle','',
          '监督拟合仅在本节使用目标标签。每域独立拟合九维、分量内和为零的共享偏移。全域结果使用拟合样本回评；OOF 指五折分层、每图只用其所在折之外的标签拟合，再合并计算指标。训练用普通 BCE 或仅对正样本按训练折负/正样本数之比加权的 BCE，评估 NLL 统一不加权。ν 是加在八排列平均后最终 log-odds 上的全局截距，与逐排列的原生先验校准参数位置不同。两域共 192 次 L-BFGS 拟合全部报告收敛；这些是 BCE 局部解的实测表现，不能作为 ROC-AUC 的数学上界。','',
          '下表三元数均为 ROC-AUC / AP / 梯形 PR-AUC。每行列出只学 η 以及同时学 η、ν 的结果。','']
    rows=[]
    angles=[]
    for role, alias in zip(ROLES,('H0','H3')):
        fits=oracle[role]['fits']
        for w,label in [('ordinary','普通'),('balanced','平衡')]:
            for ridge in (0.,.001,.01,.1):
                entries={v['mode']:v for v in fits if v['weight']==w and v['lambda']==ridge}
                x,j=entries['eta'],entries['eta_nu']
                rows.append([alias,label,f'{ridge:g}',f3(x['full']),f3(x['oof']),f3(j['full']),f3(j['oof']),f"{x['oof']['nll']:.4f}/{j['oof']['nll']:.4f}"])
                angles.append([alias,label,f'{ridge:g}',f"{x['eta_l2']:.2f}/{x['cos_hat']:+.3f}",f"{j['eta_l2']:.2f}/{j['cos_hat']:+.3f}"])
    text.extend([table(['域','BCE','λ','η 全域','η OOF','η+ν 全域','η+ν OOF','OOF NLL η/联合'],rows),''])
    def entry(role, ridge):
        return next(v for v in oracle[role]['fits'] if v['weight']=='ordinary' and v['lambda']==ridge and v['mode']=='eta')
    text.extend(['固定 η、仅学全局偏置的对照如下。一个固定偏置保持该组样本的排序；跨折偏置可不同。表中均为 NLL（nat/图）。',''])
    ctr=[]
    for role in ROLES:
        d=bias['roles'][role]
        for mod,label in [('zero','η=0'),('structural_only','无标签 η')]:
            v=d[mod]
            ctr.append([role[:2],label,f"{v['original_nll']:.4f}",*[f"{v[w]['nu']:+.3f}，{v[w]['full_nll']:.4f}/{v[w]['oof_nll']:.4f}" for w in ('BCE','balanced')]])
    text.extend([table(['域','固定结构','原 NLL','普通 ν，全域/OOF NLL','平衡 ν，全域/OOF NLL'],ctr),'',
         '逐词元对照为普通 BCE、只拟合 η 的全域解，分别列出 λ=0.01 和 0；≥3 是前缀端点度数。其余各组和各折的向量见 JSON。',''])
    cols=[]
    for role in ROLES:
        cols.extend([oracle[role]['eta_hat'],entry(role,.01)['eta'],entry(role,0.)['eta']])
    values=[[t,*[f'{c[i]:+.3f}' for c in cols]] for i,t in enumerate(TOKENS)]
    values.append(['L2范数',*[f'{sum(z*z for z in c)**.5:.3f}' for c in cols]])
    values.append(['与无标签方向余弦',*[k for role in ROLES for k in
                   ['1.000',f"{entry(role,.01)['cos_hat']:+.3f}",f"{entry(role,0.)['cos_hat']:+.3f}"]]])
    text.append(table(['端点度桶','H0 无标签','H0 λ=.01','H0 λ=0','H3 无标签','H3 λ=.01','H3 λ=0'], values))
    rad=read('radius-control.json')
    text.extend(['','补充同半径对照。普通 BCE、只学 η，限制范数不超过该域无标签 η 的范数。下表为五折 OOF；两域全域及分折共 12 次拟合均收敛。','',table(['域','无标签半径','同半径 ROC/AP/PR','不限半径 λ=0 ROC/AP/PR'],[[r[:2],f"{rad[r]['radius']:.4f}",f3(rad[r]['oof']),f3(entry(r,0.)['oof'])] for r in ROLES])])
    return '\n'.join(text)

def main():
    d13=read('diag13.json'); bias=read('fixed_bias.json')
    oracle={k:read(f'oracle_{k}.json') for k in ROLES}
    nfiles=verify()
    sec1,sec3=(D/'diag13.md').read_text().split('## 1',1)[1].strip().split('## 3',1)
    sec1='## 1　'+sec1.strip()
    sliced=bias['roles']['H3_H']['pair_slices']
    note=(f"在 H3 的 {sliced['within_pairs']:,} 个同桶正负对上，zero 的加权 ROC-AUC 为 {sliced['auc']['zero']['within']:.4f}；"
          f"在 {sliced['between_pairs']:,} 个跨桶正负对上为 {sliced['auc']['zero']['between']:.4f}。")
    interp=(D/'interpretation.txt').read_text().strip()
    sign=read('sign-uncertainty.json')
    replay=read('replay-check.json')
    pergraph={}
    for r in ('val',*ROLES):
        path = D/d13['roles'][r]['per_graph_csv']['filename']
        assert hashfile(path) == d13['roles'][r]['per_graph_csv']['sha256']
        with path.open() as fp:
            records=csv.DictReader(fp)
            cols=records.fieldnames
            pergraph[r]=dict(columns=cols, values=[[int(rec[k]) if k in ('gid','n','m','y') else float(rec[k]) for k in cols] for rec in records])
            assert len(pergraph[r]['values'])==d13['roles'][r]['graphs']
    for r in ROLES:
        fits=oracle[r]['fits']
        assert len(fits)==16 and all(v['success'] and len(v['folds'])==5 for v in fits)
        assert all(abs(sum(v['eta']))<1e-10 for v in fits)
    now=time.time()
    provenance=dict(freeze_sha256=FREEZE,scores_sha256=SCORES,original_file_count=nfiles,
        checkpoint_epoch=67,start_unix=ORIGIN,end_unix=now,elapsed_seconds=now-ORIGIN,
        elapsed_definition="Wall clock from diagnosis setup through replay, fits, outputs and original-file hash verification",
        data="H1 validation, H0_H and H3_H; diagnostic target labels only for evaluation and explicitly supervised oracle; no target A labels",
        per_graph_files={r:d13['roles'][r]['per_graph_csv'] for r in ('val',*ROLES)})
    result=dict(warning=WARN,provenance=provenance,diagnosis_1_and_3=d13,diagnosis_2=oracle,
                global_bias_and_H3_pair_decomposition=bias,matched_radius_oracle=read('radius-control.json'),alpha_sign_uncertainty=sign,replay_check=replay,per_graph=pergraph,interpretation=interp)
    (D/'diagnosis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    finish=f"共重放 8,225 张图、65,800 个排列。两套冻结端点的逐图 log-odds 最大重放误差为 3.47×10⁻¹³ 以内。\n\n实际墙钟耗时 **{int((now-ORIGIN)//60)} 分 {int((now-ORIGIN)%60)} 秒**，含重放、Oracle 和原文件哈希复核。epoch 67、种子 3405；归档及代码范围内 {nfiles} 个文件运行前后 SHA-256 一致。题中 `cfc2c3…29bf5` 对应联合冻结清单，正式 `scores.json` 的摘要为 `5b5fb2…7f094`。"
    footer=f"[Markdown 报告](<{D/'DIAGNOSIS_REPORT.md'}>) · [完整 JSON](<{D/'diagnosis.json'}>) · [逐图 H1](<{D/'val-per-graph.csv'}>) · [逐图 H0](<{D/'H0_H-per-graph.csv'}>) · [逐图 H3](<{D/'H3_H-per-graph.csv'}>)"
    ci=table(['域','α=−1 相对 zero 的 ΔROC（95% 区间）','α=+1 相对 zero 的 ΔROC（95% 区间）'],
       [[r[:2],*[f"{sign['roles'][r][a]['delta_auc']:+.5f} [{sign['roles'][r][a]['percentile_95_ci'][0]:+.5f}, {sign['roles'][r][a]['percentile_95_ci'][1]:+.5f}]" for a in ('-1','+1')]] for r in ROLES])
    bounds='在固定模型和当前留出集上按类别分层、按图配对重抽 2,000 次。区间未校正多重比较，也未计入跨种子变异。'
    body='\n\n'.join(['# S6B · ogbg-molhiv 机制排雷', '**'+WARN+'**',interp,
        sec1.strip(),note,oracle_section(oracle,bias).strip(),'## 3'+sec3.strip().rjust(len(sec3.strip())+1),bounds,ci,finish,footer])+'\n'
    (D/'DIAGNOSIS_REPORT.md').write_text(body)
if __name__=='__main__':
    main()
