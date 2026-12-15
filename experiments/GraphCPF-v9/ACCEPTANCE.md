# GraphCPF-v9 阶段 3 实现交接

基线为 GraphCPF `fc83f7557a39bdd7acb1858f4781b057d82e9b9d`。只修改本方法目录。原稿、设计、共享算法配置、frozen-readout 和既有资产保持原样。两集为 full 验收，ready 只表示可执行。独立复核、终审、正式授权和正式结果另行登记。

## 快照与边界

两集锁定同一批实现，包含两份数据集计划。审核 SHA-256 为 `c67048559280afbcf6dd2ff582faf1af6c66f2e74276bae5a34575714f14e0ab`。见[快照及日志索引](reports/acceptance.json)。按方法根展开 snapshot，路径排序，UTF-8 JSON 无空白。方法外的公共调度、历史图实现、来源清单、公开基准及评分证据由两份计划的 pins 绑定。公共调度只做文件摘要检查。V8 评分台账的解析、对照复算仅在正式 score 和 verify 执行。阶段 3 没有读取真实图类别或历史标签分片。

- [资产](src/assets9.py)从绑定字节解析索引、TU 原始输入、图包与 36 个历史单元。本源独立提取冻结权重。编码器与条件器在 CPU 以 64 张图分块回放，简单图用精确快速式，平行边和自环逐中心重算。无跨单元图缓存。
- [条件层](src/core.py)对有效节点按图分段，在 GPU 做整域更新。SourceOnly 合并两个相同上下文，Full 共享两套源查询行的标准化统计。保留 `first`、`stop`、`perm` 参数供 §7 独立登记后接入。首轮无扩展臂。没有启动骨干对照。
- [运行时](src/runtime9.py)和[流程](src/flow.py)使用单线程洁净父进程 fork。按源分批，每个盲进程只接触一对域、同源三个种子。本源状态和诊断分离，源屏障及封存前分源检查承诺。历史导入单独执行。评分写入私有暂存目录，发布后另起 verify，比较每份评分文件的全部字节。正式闭环成功时另写 archive.json。
- [评分](src/ledger9.py)保留 19 层、共同概率口径、26 项配对比较及分层差值，先按方向平均。表中损失差仍为左减右，胜负按损失降低判定。条件函数轨迹仅在封存后汇总。真实类别上的 V8 逐单元一致性与最终判据留到正式评分。独立分析由后续会话完成。

## 独立复核命令

从本方法目录启动。复核日志重定向到新的仓库外私有目录。使用 bfn4jet 内 Python，测试脚本只在导入 pytest 7.4.4 时附加本机 base 包路径，随后移除。默认原始路径在脚本中，可由计划指定的环境变量覆盖。卡号为 nvidia-smi 物理序号，执行前检查各自空闲状态和 UUID。

```bash
set -euo pipefail
umask 077
export PATH=/home/hxchen/anaconda3/envs/bfn4jet/bin:$PATH
export V9_GPUS=0,3
evidence=$(mktemp -d /tmp/v9-review.XXXXXXXX)
echo "$evidence"
bash scripts/run.sh check --all
GRAPHCPF_DATASET=Mutagenicity bash scripts/test.sh tests/test_math.py tests/test_statistics.py >"$evidence/shared.log" 2>&1
for d in Mutagenicity NCI1
do
  export GRAPHCPF_DATASET="$d"
  bash scripts/run.sh preflight --dataset "$d" >"$evidence/$d.preflight" 2>&1
  bash scripts/pipeline.sh bench >"$evidence/$d.bench" 2>&1
  bash scripts/test.sh tests/test_inputs.py tests/test_isolation.py tests/test_closure.py >"$evidence/$d.tests" 2>&1
done
```

## 正式执行交接

仅供主控终审通过且授权后派发。按[公共接口](../_template/datasets/README.md)在仓库外准备审核记录，两集各写入上面的已审核值和独占的新绝对 digest_dir。使用不同的收据目录名，工作区为 results/数据集/收据目录名。首次执行前两集一并锁定。首次执行、评估、复算自动串联。若某集工程故障则保留全部现场，排查影响范围后按 SOP 处理未完成集。独立重验需原工作区、原收据及从外部 freeze 收据取得的 blind_sha256。

```bash
export PATH=/home/hxchen/anaconda3/envs/bfn4jet/bin:$PATH
export V9_GPUS=0,3
bash scripts/formal.sh --datasets Mutagenicity,NCI1 --review "$REVIEW_JSON"
# 仅在需要独立重验时执行下行
bash scripts/run.sh verify --datasets Mutagenicity,NCI1 --review "$VERIFY_JSON"
```

## 工程故障与处理

早期模拟监督计时出现 PyTorch 惰性初始化写入系统临时目录被拒，改用独占临时目录。CPU 夹具对评分写权限的反向检查发现盲目录可写，改为单独的 score 暂存目录。空上下文测试曾错传源留一批次，已改为全源回退。测试环境的 base 模块搜索路径曾使子进程尝试读取被拒绝的依赖，现只在导入 pytest 时使用。保留早期现场，验收以最终快照和下列日志为准。

## 证据与排期

共享的[数学及统计测试](logs/shared.log)共 17 项。各集独立执行输入回放、权限与篡改检查、CPU 和 CUDA 闭环。另将 CPU 夹具复制到仓库外新临时目录，用公共 check_archive 核验合成归档，再从收据目录恢复状态独立复算。所有合成盲摘要仅用于验收。

| 集合 | 无类别预检 | 历史载荷 | 最慢 SourceOnly / Full 毫秒每步 | CUDA 峰值 MiB | 证据 |
|---|---:|---:|---:|---:|---|
| [Mutagenicity](logs/Mutagenicity/preflight.log) | 4337 图 | 68 | 21.30 / 25.92 | 1065.14 | [计时](logs/Mutagenicity/bench.log) · [闭环](logs/Mutagenicity/unit_tests.log) · [重载](logs/Mutagenicity/reload.log) |
| [NCI1](logs/NCI1/preflight.log) | 4110 图 | 56 | 21.27 / 26.12 | 973.62 | [计时](logs/NCI1/bench.log) · [闭环](logs/NCI1/unit_tests.log) · [重载](logs/NCI1/reload.log) |

计时使用各源种子 0 的冻结表示，源 0 配目标 1，其余配目标 0，交替合成监督，每臂 5 步预热、20 步 CUDA 同步计时，含 Adam 更新。双卡理想均分，按两臂各自最慢源外推 800 步，核心计算两集分别约 7.92 和 7.97 分钟。小夹具评分和复算各约 3–4 秒，真实规模耗时尚待正式记录。计入进程启动、CPU 图重算、线性头、归档与复算，建议两集顺序预留 30–45 分钟，不含排队与历史资产重建。只有已封存历史资产可复用，未测从零构建成本。

最终快照下共享 17 项、每集 8 项，共 33 项通过，零跳过。四次合成闭环各 36 单元、432 组预测，均有 rescored=True。最大相对求解残差为 1.165 × 10⁻¹⁶。两集 CPU 合成归档均通过公共检查和收据重载复算。
