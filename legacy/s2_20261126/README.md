# 旧 S2 回归代码

`tests/test_s2_*.py` 中的历史用例从 `legacy.s2_20261126.scripts` 导入原有实现。这里保留旧配置、Python 模块，以及协议散列或历史入口用到的 shell 脚本。以下命令从仓库根目录运行 S2 测试。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_s2_*.py' -v
```

仓库旁的原始归档保留了迁移前的脚本字节、配置、历史计划和报告、旧真实运行的中间产物，以及合成验收记录。历史登记包含原仓库相对路径，复核旧封存可按归档说明恢复当时布局。[归档目录与校验说明](../../../archives/s2_before_p1_strong_sources_20261128/README.md)
