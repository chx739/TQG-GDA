# GraphCPF-v1-diag: GraphCPF-v1 机制验证与成分归因实验

本目录是 **GraphCPF-v1 验证与机制归因实验** 的独立仓库，严格按 [`docs/DIAGNOSTIC_PLAN.md`](docs/DIAGNOSTIC_PLAN.md) 执行，以**只读方式**复用 [`experiments/GraphCPF-v1/`](../GraphCPF-v1/README.md)（commit `c4585cc` / `BLIND FREEZE 94488ff1...`）已封存的 12 个源检查点 A 与 36 个 B/C 适配器，检验四个核心假设：

- **H1（零空间吸收）**：D1（冻结 $C_0$ 决策子空间 vs 62 维零空间能量分解）+ 条件触发 E3（决策子空间投影恢复）
- **H2（局部恢复同构）**：D2（同口径固定遮蔽 B vs C 目标恢复评测）+ E2（大 $\lambda$ 压测与梯度余弦探针）
- **H3（池化尺度漂移）**：D3a/D3b/D3c（`Mean`/`Max` 尺度漂移、`source_M3` 分桶与温度校准拆解、冻结表征 5 种池化探针）
- **H4（B−A 收益归因）**：E1（`B0_ce_only`、`B_edge_only`、`B_node_mlp` 正交消融）

## 目录结构

```text
GraphCPF-v1-diag/
├── README.md
├── .gitignore
├── docs/DIAGNOSTIC_PLAN.md       # 预注册诊断实验计划（原样归档）
├── configs/diag_plan.json        # 封存资产引用、SHA-256 锚点与 Phase 1/2 计划配置
├── src/                          # 核心诊断、盲训、独立评分与 Landlock 隔离代码
├── scripts/                      # run_phase1.sh、run_phase2_pilot.sh
├── tests/test_diag.py            # 正交投影、遮蔽防泄漏、零初始化/探针无副作用与 Landlock 单测
├── logs/                         # unit_tests.log、run_phase1.log、run_phase2_pilot.log
├── reports/                      # phase1_summary.json、phase2_pilot_summary.json、DIAGNOSTIC_REPORT.md
└── results/                      # .gitignore 忽略：Phase 2 盲预测与中间产物
```

## 测试与运行

在 `experiments/GraphCPF-v1-diag/` 目录下执行（需先用 `nvidia-smi` 选择空闲 GPU）：

```bash
set -o pipefail
# 1. 运行必选单元测试（零目标标签访问）
PYTHONPATH=/home/hxchen/anaconda3/lib/python3.12/site-packages \
  /home/hxchen/anaconda3/envs/bfn4jet/bin/python -m pytest -p no:cacheprovider -v tests/test_diag.py | tee logs/unit_tests.log

# 2. Phase 1 零重训只读诊断（全 36 单元）
CUDA_VISIBLE_DEVICES=0 bash scripts/run_phase1.sh 2>&1 | tee logs/run_phase1.log

# 3. Phase 2-Pilot 最小受控消融（4 方向 × 3 种子 = 12 单元）
phase1_sha256=$(awk '$1=="PHASE1" && $2=="READONLY" && $3=="SEAL" && NF==4 {print $4}' logs/run_phase1.log)
CUDA_VISIBLE_DEVICES=0 bash scripts/run_phase2_pilot.sh --phase1-sha256 "$phase1_sha256" 2>&1 | tee logs/run_phase2_pilot.log
```

## 封存、独立评分与门控

正式运行需通过独立代码审查。测试用例仅在临时目录构建合成数据和封存资产。设置 `GRAPHCPF_TEST_CUDA=1` 时，设备相关用例会同时覆盖 CPU 和 CUDA，包括两个盲跑进程的真实 Landlock 检查。

- 盲跑阶段先核对 v1 manifest、8 个无标签数据 pin、12 个源检查点、36 个预测文件和 36 个 B/C 适配器。Phase 1 主进程不读标签分片。D3c 和 Phase 2 的源域进程在 Landlock 下只读各自的源标签分片。
- D3c 源域进程为每个源检查点和读出组合拟合一次逻辑回归，将目标图 margin 纳入 Phase 1 封存。评分进程用已封存的预测计算目标指标。
- 评分发布摘要及对应的 `*_summary.replay.json`。两个启动脚本随后执行 `--verify`，先根据回放清单核验已发布摘要的 SHA-256，再读取目标标签重新评分并逐字节比较报告。评分输出已存在时使用 `--verify`。Phase 1 核验通过后生成 `reports/phase1_d1_gate.json`，记录 Phase 1 封存摘要、评分摘要和 D1 指标。
- Phase 2 盲训使用外部传入的 `PHASE1 READONLY SEAL` 摘要核验 `results/phase1_readonly.json`，E3 门控只从该无标签封存读取 D1 的 `eta_dec`。封存缺失或 SHA-256 不匹配时终止盲训。该指标是全量目标图 B/C 的节点加权决策能量均值，仅当 `eta_dec < 0.10` 时纳入 E3。可用 `--variants NAME ...` 在门控允许的变体中选取子集。每个 E2 探针使用独立前向计算，记录首步三路梯度。
- Phase 2 评分阶段需要 Phase 1 的评分报告和独立核验凭据。
- Pilot 评分后，`reports/DIAGNOSTIC_REPORT.md` 按 §5 输出定量表格和解释。若 Pilot 中某变体的宏平均 C−B 绝对 ACC 差至少为 0.40 pp 且方向一致，可使用 `--full --pilot-sha256 DIGEST --variants NAME ...` 确认。明确需要全量判定 B0 时，在该命令中加入 `--confirm-b0 --variants B0_ce_only`，要求 Pilot 已包含 B0。全量确认使用独立封存和评分文件。

结果中的 ACC 和 AUC 以百分数报告，其配对差以百分点报告。NLL 以 nat 报告。聚类 bootstrap 在同一源域内重抽检查点种子，同一检查点的所有目标方向共享抽样索引。零分母的节点余弦和范数比，以及缺失某一类别时的 AUC，以 JSON `null` 表示。
