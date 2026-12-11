# GraphCPF-v4

GraphCPF-v4 在冻结 GINE 与共享 V3 源参考上，按图等权估计源条件修正与等权源目标条件修正。两者的差分通过图内共变形成固定的 64 维表示，再用源标签拟合无截距的 offset logistic 读出。预注册的唯一主模型为 `V4`，取 τ=0.001、C=1，并保留 `w_ref` 分类偏置。Mutagenicity Edge Shift 的预算为 4 域、12 个有向任务、3 种子及每单元 0 个目标训练标签。

## 正式结果

四卡正式闭环耗时 95 秒，36 单元与四份评分产物通过独立逐字节复算。V4 宏 ACC / AUC / NLL 为 **73.469617% / 79.602336% / 0.696111 nat**。相对 M_ref 和 S_corr，宏 ACC 分别提升 0.1819 和 0.3997 pp，95% CI 均排除零。机制门槛通过，性能推进门槛未通过。

以下为预注册 V4 与 DisRFM-H Table 22 公开均值的跨协议 ACC 对照。胜表示该分层的 V4 点估计较高。

| 分层 | V4 ACC | DisRFM-H ACC | 差值（pp） |
| --- | ---: | ---: | ---: |
| macro | 73.4696% | 74.3167% | -0.8471 |
| upscale | 74.2159% | 75.6500% | -1.4341 |
| downscale | 72.7234% | 72.9833% | -0.2600 |
| source_M0 | **73.1545%（胜）** | 72.4333% | +0.7212 |
| source_M1 | 73.6979% | 74.5333% | -0.8354 |
| source_M2 | 76.6488% | 77.5667% | -0.9179 |
| source_M3 | 70.3772% | 72.7333% | -2.3561 |
| M0→M1 | 77.9520% | 78.3000% | -0.3480 |
| M0→M2 | **73.4317%（胜）** | 71.3000% | +2.1317 |
| M0→M3 | **68.0799%（胜）** | 67.7000% | +0.3799 |
| M1→M0 | 75.6458% | 76.3000% | -0.6542 |
| M1→M2 | 77.7368% | 79.0000% | -1.2632 |
| M1→M3 | 67.7112% | 68.3000% | -0.5888 |
| M2→M0 | 75.8303% | 76.1000% | -0.2697 |
| M2→M1 | 82.6876% | 83.3000% | -0.6124 |
| M2→M3 | 71.4286% | 73.3000% | -1.8714 |
| M3→M0 | 67.1279% | 69.2000% | -2.0721 |
| M3→M1 | 68.2657% | 73.0000% | -4.7343 |
| M3→M2 | 75.7380% | 76.0000% | -0.2620 |

[独立分析](reports/ANALYSIS.md) · [评分报告](reports/REPORT.md) · [运行日志](logs/run.log) · [预注册](docs/EXPERIMENT_DESIGN.md) · [原设计](docs/GraphCPF_v4_Design_CN.md)

## 无标签标定

`preflight` 核对 8 项数据、10 份固定历史报告、全部 468 个引用预测及模型文件、12 组冻结 GINE／Mean 与坐标／源参考，以及每套历史归档的 36 个种子方向与目标图 ID。历史静态键在配置中锁定，其中 `hist_v3_reg_gamma_0p01_C` 取自 `gamma_0.01_C`。[实验配置](configs/plan.json)

四个 Landlock worker 按 PCI 顺序将 M0–M3 固定到 RTX 3090 的 GPU 0–3。标定 worker 的原始类别标签和全部源类别标签分片均不可读。历史分类通路重用 V3 的 FP32 GINE／条件参考前向和归档 Mean 通路。统计在单线程 CPU 上使用 FP64 与精确 erf GELU，并通过独立的一般线性求解器验证 Cholesky 差分恒等式。

36 个真实单元的 `A_mu` 与 `M_ref` 最大回放误差均为 0。共测量 108 个带键的矩实例，各实例保留四种条件数与最小特征值，以及源、混合、独立残差路径的正规方程残差。[完整测量记录](reports/moment_calibration.json)

| 数值量 | 实测最小值 | 实测最大值 | 最大值单元与 τ |
| --- | ---: | ---: | --- |
| 恒等式误差 | 1.5604921868583865e−15 | 8.529288386682765e−14 | seed2 M1→M3，1e−3 |
| 三条正规方程残差的逐例最大值 | 2.833306585695813e−17 | 3.596552944788304e−17 | seed0 M1→M0，1e−1 |
| 源矩条件数 | 2910.664935548052 | 10137.41221513486 | seed0 M1，所有 τ 及目标共享 |
| 加岭源矩条件数 | 225.45614215885578 | 8200.359557366834 | seed0 M1，1e−3 |
| 混合矩条件数 | 2076.561576991107 | 8778.767247840686 | seed0 M1→M2，所有 τ 共享 |
| 加岭混合矩条件数 | 195.41258673466533 | 7224.211699001642 | seed0 M1→M2，1e−3 |

冻结的恒等式误差限为 **5e−13**，归一化正规方程残差限为 **2e−16**。阈值从实测最大值的五倍向上舍入。恒等式阈值低于双精度机器 epsilon 乘以观测到的最大加岭条件数（约 1.82e−12），归一化残差阈值低于一个双精度机器 epsilon。每条正规方程单独应用同一残差阈值。阈值、输入身份、数值代码哈希和无标签标定摘要在盲封存和独立复算中核验。完整的盲封存清单还纳入脚本、计算代码、配置、设计和测试的 SHA-256。

## 审核复现

在本目录运行。默认解释器为本机 `bfn4jet` 环境，可通过 `GRAPHCPF_PYTHON` 选择路径。测试环境需要 Linux Landlock ABI ≥ 3、四张空闲 RTX 3090、NumPy、SciPy、PyTorch 及 pytest。结构输入中的节点和边类别与用于分类的图类别标签分别存储。

```bash
scripts/run.sh preflight
scripts/run.sh formal --dry-run
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || exit 1
scripts/run.sh calibrate --check
```

`calibrate --check` 执行生产代码的矩估计和冻结分类回放，要求复算结果与已归档的无标签证据逐字节一致。以下 pytest 命令也执行此复算，并验证 CPU／CUDA 独立评分、篡改先于标签访问的拒绝路径和 GPU 0 串行相对四 GPU 并行的全部盲产物逐字节等价。14 项测试全部通过，耗时 178.64 秒。[测试日志](logs/unit_tests.log)

```bash
mkdir -p results
set -o pipefail
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 \
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  /home/hxchen/anaconda3/envs/bfn4jet/bin/python -B -c \
  'import runpy, sys, tempfile; sys.path.append("/home/hxchen/anaconda3/lib/python3.12/site-packages"); tmp = tempfile.TemporaryDirectory(dir="results"); sys.argv += ["--basetemp", tmp.name + "/pytest"]; runpy.run_module("pytest", run_name="__main__")' \
  -v -s -p no:cacheprovider tests/test_graphcpf_v4.py |& tee logs/unit_tests.log
```

## 正式入口

独立审核完成并取得用户明确批准后，使用仓库外尚未创建的规范绝对路径记录盲摘要。

```bash
scripts/run.sh formal --approved --digest-dir /absolute/external/graphcpf-v4
```

正式入口先预检，再分别调用四次 `prepare-graphs --source N` 和四次 `prepare-source --source N --approved`。图分片准备进程实测类别标签读取被拒，源类别标签分片以 `0600` 保存。盲协调器仅读取经过验证的资产摘要及 worker 输出。每个 worker 仅读本源标签分片与只读图和历史资产，并在自己的目录中原子写入。盲阶段输出 `BLIND FREEZE <sha256>` 后，正式入口将该摘要写入外部目录。

`score --approved --blind-sha256 <sha256>` 核对外部摘要与全部输入和盲产物后，按固定图 ID 用目标类别标签生成四项报告。`verify --approved --blind-sha256 <sha256>` 在独立新进程中重新核验、评分并逐字节比对四项报告。正式验收行是 `INDEPENDENT VERIFY <sha256> units=36 rescored=True`。

正式报告涵盖 19 个分层和预注册的六笔对比账。方向与单元胜平负同时提供，95% 区间按源检查点对目标进行配对抽样（2,000 次，种子 81011），宏 ACC 是两道裁决的唯一主指标。DisRFM 差距使用 Table 22 公开均值。正式里程碑存放于 `logs/run.log`，大体积产物存放于 `results/`，可追踪的证据及报告位于 `reports/`。
