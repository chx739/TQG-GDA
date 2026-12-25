# 从 Git 导出 V27 系列历史源码

[联合报告](COMPARISON.md) · [V27 核验](IMPLEMENTATION_CHECKS.md) · [V27.1-F 核验](../../GraphCPF-v27-1f/reports/IMPLEMENTATION_CHECKS.md)

## 为什么需要单独导出

三份登记共用 [DisRFM 基准表](../../../docs/disrfm_baseline.md)。Git 保存的是 LF 文件，历史 Linux 快照登记的副本有 295 个 CRLF 换行。两者正文相同，但原始字节摘要不同。[母版清单](../../GraphCPF-v27-1f/configs/parent-rc02.json)和各划分的登记都会检查这个文件。保留 Git 的 LF 约定，只在独立导出目录还原历史字节，原始清单与校验逻辑都保持不变。

## 导出和核对

在已选定归档提交的远端 Linux 仓库根目录中用 Bash 执行。以下命令只导出文件和核对摘要，不启动实验。所需工具为 Git、GNU sed、tar 和 sha256sum。任一校验失败应先核对提交。

```bash
set -euo pipefail
rev=$(git rev-parse HEAD)
out=$(mktemp -d /root/autodl-tmp/v27-export.XXXXXXXX)
git archive --format=tar "$rev" -- data scripts experiments/GraphCPF-v25-1/datasets \
    experiments/GraphCPF-v27 experiments/GraphCPF-v27-1 experiments/GraphCPF-v27-1f \
    | tar -xf - -C "$out"
mkdir "$out/docs"
git cat-file blob "$rev:docs/disrfm_baseline.md" > "$out/docs/disrfm_baseline.md"
(
  cd "$out"
  echo 'f49137c0f2b5a6cb6d5035768b3f486c5b184ec7a70c44a596ec46f5268d5088  docs/disrfm_baseline.md' | sha256sum -c -
  sed -i 's/$/\r/' docs/disrfm_baseline.md
  echo '792c0ac4e4b035c259121b8b3ba0c0a55df17cb6c1721511b96e1f9ff2470243  docs/disrfm_baseline.md' | sha256sum -c -
)
printf 'Git %s\nExport %s\n' "$rev" "$out"
```

## 选择要检查的版本

| 版本 | 在导出目录中的操作 |
|---|---|
| V27 | 进入 `experiments/GraphCPF-v27`，按[运行核验](IMPLEMENTATION_CHECKS.md)检查母版。 |
| V27.1-F | 进入 `experiments/GraphCPF-v27-1f`，按[本版说明](../../GraphCPF-v27-1f/README.md)先执行一次 `bash scripts/stage.sh`。它校验 V27 的 32 个文件并补齐 12 个共享文件，已有目标文件时会停止。 |
| V27.1 | [HOLD](../../GraphCPF-v27-1/reports/SUMMARY.md)，只保留历史源码与失败记录，禁止续跑和评分。 |

导出目录含划分索引和聚合证据。原始图数据、运行环境、独立批准及评分放行凭证需由实验环境提供。历史收据不能授权新运行。源码和文件摘要一致也不能代替独立训练复现。
