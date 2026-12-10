# GraphCPF-v2-noedge

Mutagenicity Edge Shift 全 36 单元无边路由目标配对与 GraphCPF-v2 封存模型的零重训机理分解。

- [实验设计与验收门禁](docs/EXPERIMENT_DESIGN.md)
- [门控记录](reports/gate_record.json)
- [实验配置](configs/plan.json)

## 正式结果

- 36 单元均通过独立复算（`rescored=True`）。历史 Aμ、B₂、C₂ 回放与 12 次新训练试点 B 的最大 logits 误差均为 `0`。[运行日志](logs/run.log)
- 无边目标模型的宏 ACC / AUC / NLL 为 `72.9520% / 79.1631% / 0.672736`。相对 C₂，ACC 提升 `+0.2024 pp`（95% CI `[+0.0897, +0.3100]`），AUC 提升 `+0.1594 pp`，NLL 差值的区间跨零。边路由对目标 ACC 增量的差中差区间也跨零。[评分台账](reports/REPORT.md)
- `M3→M0` 和 `M3→M1` 的交叉替换显示，固定 B₂ 权重只替换关系向量，ACC 均提升 `+1.8143 pp`。固定 B₂ 关系向量只替换权重，ACC 分别下降 `0.3383` 和 `0.6458 pp`。[独立分析](reports/ANALYSIS.md)

## Stage 3 复核

从本目录运行。正式数据仅用于原 CUDA 批形、源坐标和无标签 logits 的只读复算。合成测试会在临时目录创建自己的标签、旧封存、Landlock 子进程和评分产物。

```bash
./scripts/run.sh preflight
./scripts/run.sh formal --dry-run
nvidia-smi -i 0
set -o pipefail
env CUDA_VISIBLE_DEVICES=0 GRAPHCPF_TEST_CUDA=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  /home/hxchen/anaconda3/envs/bfn4jet/bin/python -B -m pytest -v -s -p no:cacheprovider tests \
  | tee logs/unit_tests.log
```

若运行环境缺少 pytest，可将同版本 Python 的 pytest 安装路径加入 `PYTHONPATH`。本机测试在 bfn4jet Python 中用 `PYTHONPATH=/home/hxchen/anaconda3/lib/python3.12/site-packages PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 加载 pytest。CUDA 测试须等 GPU 0 空闲后运行。仅审计 CPU 合成路径时可省略 `GRAPHCPF_TEST_CUDA`。

## 正式入口

取得用户审核通过后，使用 GPU 0 与原 v2 的 CUDA 数值路径。指定一个仓库外且尚未创建的文件保存盲封存摘要。脚本记录环境与退出码、发布盲封存、独立评分并启动独立复算。

```bash
./scripts/run.sh formal --approved --blind-sha256-file /absolute/external/graphcpf-v2-noedge.sha256
```

各阶段也可用 `scripts/run.sh` 单独执行。先调用 `preflight` 核验历史盲封存、评分报告与精确门控值，再为每个源域调用 `prepare-source --source N`，最后调用 `blind --device cuda`。每次准备源分片时都会先复查历史锚点。在目录外记录输出中的 `BLIND FREEZE` SHA-256，再分别调用 `score --blind-sha256 SHA256` 与 `verify --blind-sha256 SHA256`。独立验证以 `INDEPENDENT VERIFY … rescored=True` 为准。

## 盲载荷和评分产物

- `results/blind/unit-*.json` 包含目标图 ID、历史与新预测、反事实 logits、配对诊断和回放误差。
- `results/blind/adapter-*.pt` 包含新 B/C 适配器、冻结 Mean 头与源坐标、两域图 ID 和图级分量分布。旧 B₂/C₂ 权重通过 v2 外部摘要和单文件哈希绑定。
- `reports/blind_manifest.json` 绑定新代码、注册配置、无标签输入、历史参考与全部新盲载荷。
- `reports/results_aggregate.json`、`reports/diagnostic_summary.json`、`reports/REPORT.md` 由独立评分产出。 `reports/diagnostic_manifest.json` 绑定可逐字节复算的评分产物。
