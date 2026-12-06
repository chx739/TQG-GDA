# S10b 外部基线客观标尺

`bash run.sh all --jobs 4` 运行临时目录测试，按源模型完成 CPU 回放、源端训练、无标签 TTA、盲封存、授权评分和独立核验。`bash run.sh verify` 重新检查冻结依赖、盲预测和报告重渲染。加上原始标准输出中的 `--blind-sha256` 可启用独立重评分，该路径先验真再依白名单重新授权读 H。跨越盲封存恢复评分也需要同一个原始摘要。

编排、评分和验真使用 base Python。PyTorch/PyG 工作进程使用 bfn4jet。四张 GPU 以固定槽位分配，每个槽位同一时刻处理一个工作进程。确认无可见 GPU 时使用 CPU，CUDA 探测异常单独报错。冻结锚点总在 CPU 校验，工作设备额外校验同一冻结模型。所有 λ 的每个源模型各训练一次，并在同源方向间共享。λ=0 审计将重训验证值和 H 分数相对冻结值的最大误差按 CPU 1e-5 与 GPU 1e-4 标记数值一致，另报 Spearman、自然判决和 ΔAUC。

TTA 为登记的 GINE 二分类实现。TENT、EATA 和 SAR 只更新四个 LayerNorm 的仿射参数。EATA 使用 S 上逐图真实 CE 梯度的对角 Fisher 和 0.9 概率 EMA。SAR 在第一次可靠过滤后对扰动处的同一批候选再次过滤，恢复时重置原权重和 SGD 状态，概率塌缩以同侧连续三批定义。源训练的各重训任务只加载 S 与源验证资产，TTA 只在 A 拟合。H 图仅用于盲预测，原始 H 标签待完整封存核验才按授权名单读取。[TENT](https://github.com/DequanWang/tent) · [EATA](https://github.com/mr-eggplant/EATA) · [SAR](https://github.com/mr-eggplant/SAR)

SizeShiftReg 按登记设计使用源端重边收缩和图级多带宽 RBF MMD。核分母为两倍的带宽倍数与批内池化平方距离中位数乘积，按用户任务的平方距离口径实现。原论文在节点嵌入上使用 CMD。S7 每个 λ 在原 val 上按 CE 选轮次，共 100 轮，再以独立 cal CE 选 λ。S6 采用 H1 val ROC-AUC，最大 100 轮，耐心 20 轮，并按同一指标选 λ。[SizeShiftReg 原论文](https://proceedings.neurips.cc/paper_files/paper/2022/file/ceeb3fa5be458f08fbb12a5bb783aac8-Paper-Conference.pdf)

融合参照 Mutagenicity A_r 或 molhiv A。Mutagenicity 新融合沿用冻结 GINE 参考预算，并以候选分数和图 ID 破平。molhiv 融合复用冻结线性 logit 映射，原生 WL margin 的校准项留空。精确同规模与近同规模 AUC 使用异类图对加权，分数相等记半分。
