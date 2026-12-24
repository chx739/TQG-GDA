# V25.1 实现与独立复核记录

2026-12-24，开发实验。本文不代替外部批准或正式实验的复算收据。

- 运行标识为 `v251-dev-20261224-01`，仅限 24369 的两张 RTX 4080 SUPER。实际 PCI、UUID、进程及时间由各任务在运行时写入收据。运行根目录为 `/root/autodl-tmp/v251-20261224-ctrl`，正式快照目录 r1，生产记录在 work 下。
- [Linux R1 快照](implementation_snapshot.json) 的摘要为 `6fbba7786803c8b2c3509b19c596486d9c65830d3c263366ebf073603d581744`，56 项文件与本地逐一相符。Python 3.11.5、torch 2.8.0+cu128、NumPy 2.4.6、SciPy 1.17.1、scikit-learn 1.7.2。数值库单线程，关闭 TF32。gpustat 单独安装于运维目录，不进入训练依赖路径。
- 第一版试验目录 trial1 因模板脚本 formal.sh 仍含 CRLF 被快照检查拒绝。本版本脚本已统一使用 LF。该失败目录未执行生产训练。原候选 `77618ba6a25b513eea81cf7db02314b5bc5232590893e7071ae183015f2db3f3` 通过 23 项 CPU 合成测试及完整 CUDA 合成重放。复核发现全局协调器未实际拒读，以及公共归档入口与冻结摘要传参不兼容。R1 仅修订 v251_pipeline.py 和 test_v251_gates.py，其他文件逐项相同。
- R1 再次无标签预检，六套图均核对非类别输入摘要、类别文件拒读及四域索引。25/25 项 CPU 合成检查通过（36.102 秒），包括无关域不变、容量、梯度/JVP、别名、错域、真实 Landlock、隐藏目标标签翻转、主控与公共入口错误凭证拒绝。限制环境下 CPU 子进程的 CUDA 发现告警不影响 CPU 计算。两张卡完成一个全种子、全网格的合成单元，两个独立进程从冻结输入重建 18 张表，逐字节一致（90.473 秒）。
- CPU 日志 SHA-256 为 `a65c028f6fd86982c26bcb8535f00cff3dd8de6d75276c519f334c9acab8c0be`，CUDA 日志为 `cf087e8de68f64d0f9b738cafe0ef5c1486ac015c1fbf36441e3fa26c483dc46`。日志位于控制目录 logs/cpu4.log 和 logs/gpu4.log。外部批准文件摘要为 `408b24de8c45db27c53a802a735d1f2b9de9f9c50584bce01e80e2669371d6e3`。生产阶段已另行核对六份原始封存和全局冻结标识，见[封存与复算](EVIDENCE.md)。

## 独立 Tier-1 审查

| 分工 | 结论 | 行号及核验内容 |
|---|---|---|
| /root/tier251math | PASS，R1 数值部分原样继承 | v251_gin.py 26–304，v251_solver.py 15–397，test_v251_gin.py 44–227，test_v251_solver.py 37–194。源域词表、容量一致、四个状态、逐图切线、真实参数写回、阻尼和别名 |
| /root/tier251roles | R1 PASS | v221_role.py 26–157，v221_approval.py 76–109，v251_roles.py 25–373，v251_pipeline.py 61–204，v251_block.py 28–53，v251_evidence.py 10–179。分片隔离、只读模型错域推理、凭证、六单元封存、独立复算 |
| /root/tier251scores | R1 PASS，解除归档入口 HOLD | v251_design.py 55–132，六份登记和网格，v251_metrics.py 69–419，v251_archive.py 66–131，scripts/experiment.py 104–110，test_v251_gates.py 71–157。配对方向、错域、风险分解、全量表格和归档门禁 |

作者分别为 gin251、solve251、metrics251 及主控的接口与权限实现。三个复核上下文均独立于作者及运行者，审计只读源码与证据。主控比对摘要并签发批准，远端独立进程执行。合成验证不能代替正式评分。

## 在已归档的副本中核查报告

直接阅读 [六个划分的汇总表](SUMMARY.md) 无需原始图或标签。以下命令供远端 Linux 环境使用，从仓库根目录进入方法目录。公共入口会核对划分登记、索引摘要、报告清单、文件摘要和日志里程碑。当前提交应列出六个 `sealed` 单元。

```bash
cd experiments/GraphCPF-v25-1
export PYTHON=/root/miniconda3/envs/gda/bin/python
bash scripts/run.sh list
bash scripts/run.sh check --all
```

`check` 读取归档文件，不启动训练，也不重算分数。真实评分和复算的原始标记见 [indscore.log](../logs/evidence/indscore.log)。每个划分的 `verified_tables.json` 逐表登记行数、字节数和 SHA-256。复算需要 Git 之外的冻结预测、数据和独立凭证。

## 在独立目录还原历史快照

**先确认版本和行尾。** 本轮实现归档于 [a60bf5f0](https://github.com/chx739/TQG-GDA/commit/a60bf5f0aada236643c27c3e47523d1c6ced7296)。[快照清单](implementation_snapshot.json) 中的 56 个文件包含仓库级入口、V22.1 的读图和授权模块及配置、24 份索引、V25.1 的实现与预注册材料，还有历史基准表。仅复制方法子目录会缺少依赖。

[快照函数](../src/v251_design.py) 对历史文件 `docs/disrfm_baseline.md` 按原始字节计算摘要。该次运行用的是 CRLF，Git 对象存的是 LF。两者文本内容相同，字节摘要不同。其余 55 项与该提交中的文件直接一致。

| 基准表版本 | SHA-256 |
|---|---|
| 原始提交中的 LF | `f49137c0f2b5a6cb6d5035768b3f486c5b184ec7a70c44a596ec46f5268d5088` |
| 本轮 Linux 快照中的 CRLF | `792c0ac4e4b035c259121b8b3ba0c0a55df17cb6c1721511b96e1f9ff2470243` |

下面的命令只把快照列出的文件写到新建临时目录。它直接读 Git 对象，单独恢复历史基准表的行尾，逐文件比对摘要。原工作树、旧产物和旧凭证保持不变。若改用其他文件版本或统一 LF，按新快照复核。

```bash
set -eu
cd "$(git rev-parse --show-toplevel)"
export PYTHON=/root/miniconda3/envs/gda/bin/python
REBUILD=$(mktemp -d /root/autodl-tmp/v251-rebuild.XXXXXXXX)
export REBUILD
"$PYTHON" -I -B - <<'PY'
import hashlib, json, os, subprocess
from pathlib import Path

rev = "a60bf5f0aada236643c27c3e47523d1c6ced7296"
dest = Path(os.environ["REBUILD"])

def blob(name):
    return subprocess.check_output(["git", "cat-file", "blob", rev + ":" + name])

spec = json.loads(blob("experiments/GraphCPF-v25-1/reports/implementation_snapshot.json"))
for name, expected in spec["files"].items():
    data = blob(name)
    if name == "docs/disrfm_baseline.md":
        data = data.replace(b"\n", b"\r\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(name)
    path = dest / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(data)
print(len(spec["files"]), "files verified", spec["snapshot"])
PY
cd "$REBUILD/experiments/GraphCPF-v25-1"
bash scripts/pipeline.sh snapshot
```

检查输出中的 `snapshot` 和 `versions`，两者都应与本页开头的记录相符。快照摘要仅由文件清单计算，软件版本需单独比对。

## 合成验证与无标签预检

在上述新目录继续。使用 Linux x86_64、支持 Landlock 的内核、登记的 Python 和依赖版本。沿用的 [V22.1 权限模块](../../GraphCPF-v22-1/src/v221_role.py) 会打开 `/root/autodl-tmp/graphcpf-sota-deps`，应确认该路径存在。真实预检还需要按 [六份登记](../datasets/README.md) 中的 `raw_root` 和文件摘要准备三个 TU 数据集，路径位于 `/root/autodl-tmp/datasets/`。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 CUDA_CACHE_DISABLE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="" V251_GPU_ROLES=0 \
  "$PYTHON" -B -m unittest discover -s tests -p 'test_v251_*.py' -v
nvidia-smi
```

确认双卡机的 0、1 号卡都空闲后，执行全网格合成重放。将预检工作根指向独立的新目录，避免接触先前运行的产物。

```bash
V251_GPU_ROLES=1 V251_FULL_REPLAY=1 "$PYTHON" -B tests/test_v251_linux.py -v
V251_ROOT=$(mktemp -d /root/autodl-tmp/v251-preflight.XXXXXXXX)
export V251_ROOT
bash scripts/run.sh preflight --all
```

历史干净目录重放使用合成数据，复算得到 18 张相同的表，见 [clean.log](../logs/evidence/clean.log)。它检验最小流程能否在没有历史缓存的目录运行。真实数据只做过一轮生产训练。

## 正式运行的阶段边界

新运行须按 [实验 SOP](../../../docs/experiment_sop.md) 另行登记运行 ID、受保护的仓库外批准、角色会话和新的工作目录。上面的验证命令不会签发批准。以下名称对应 [pipeline.sh](../scripts/pipeline.sh) 和 [分阶段入口](../src/v251_pipeline.py)。

| 顺序 | 入口 | 在进入下一阶段前核对 |
|---|---|---|
| 1 | 每划分 `pilot` | 首个源种子、三个目标及错域推理，固定试跑原件摘要 |
| 2 | 每划分 `blind --pilot-sha256` | 只补余下任务，六份单元封存及原件索引齐全 |
| 3 | 全局 `freeze` | 协调器拒读原始类别和分片，固定全局摘要，再独立放行评分 |
| 4 | 逐划分 `score` 和 `verify` | 两次均显式传入 `--blind-sha256`，核对六份 `rescored=True` 复算收据 |
| 5 | 公共 `formal` | 六份复算原件摘要与外部审查文件匹配，在新目录输出聚合报告 |

V25.1 的 `bash scripts/formal.sh --all --review "$REVIEW"` 只负责复算后的归档。原 Git 副本已有六个封存目录，公共入口会保留它们。全都跳过时提示 `nothing new to run`。不要删除旧报告来触发运行。

## 读取缺失值

源训练使用全部源图，没有单独验证集。`val_*` 为缺失值。目标表示几何记录平均余弦，未单列目标有效秩。非默认参考阻尼未单独冻结对应起点的逐图预测，因此 `B_T`、`C_T` 和 `B_S_minus_B_T` 等匹配诊断保留为 `NA`。这些字段不能用零代替。
