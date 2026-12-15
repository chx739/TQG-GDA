# GraphCPF-backbone 阶段 3 · full 验收交接

仓库基线 `fc83f7557a39bdd7acb1858f4781b057d82e9b9d`。开始时方法目录未跟踪，仓库另有 SOP、交接规范、模板、总台账、V8/V9 及其他工作区差异，均未修改。未提交、未推送、未运行正式试验。原始预注册设计与共享算法配置未改动。保留全部历史摘要，分集计划仅改为 ready 并增加实际加载的 `graphcpf_protection.py` 摘要。

三个 ID 一起锁定，快照为 `43f1144f1f3b398de790296b9b3df04999fbf4228f91d8bfa3dca20259020e27`。见 [逐文件摘要和验收证据](reports/acceptance.json)。快照包括入口脚本、源码、测试、配置、设计、三个登记目录和仓库入口。外部依赖与原始输入摘要通过计划绑定。日志与根目录说明文件不参与执行快照。每集保留独立工作区、收据和封存。每次修改快照内文件都需要重验和独立复核。

## 独立复核

在本目录用独占的空闲 0、3 执行。复核证据写入新的仓库外目录，脚本不会覆盖已有同名日志。工作副本的临时夹具在本方法忽略的 results 下。实现验收用 `bash scripts/accept.sh "$PWD/logs"`，原始证据分别见 [Mutagenicity](logs/Mutagenicity/)、[NCI1](logs/NCI1/) 和 [PROTEINS](logs/PROTEINS/)。

~~~bash
bash scripts/run.sh check --all
review_logs=$(mktemp -d /tmp/backbone-review.XXXXXXXX)
bash scripts/accept.sh "$review_logs"
~~~

实施验收三集各 12 项，合计 36 通过、0 跳过、0 忽略，脚本退出 0。CPU 与 CUDA 各自按 Mutagenicity、NCI1、PROTEINS 顺序完成 936、1,152、1,152 组预测的合成评分与独立逐字节复算。尚待全新上下文独立复核与主控终审。

每个 ID 跑 preflight、bench、数学测试、隔离与 CPU/CUDA 合成全闭环。预检仅核对公共文件字节、域索引、无类别原始图和本源历史模型，Landlock 实测拒读真实类别。PROTEINS 比对源矩，Mutagenicity 使用独立原版 SourceGINE 回放 D2W128 原生 margin，12 份最大误差 0。合成对照直接调用已锁定 Stage 0、0.5 线性头，六头输出逐位比较。数学测试检查消息与梯度、并列最大梯度、特征尺度、有限差分、非有限值拒绝、手算交互和按源共享抽样。先前把梯度测试与派生进程放在一次 pytest 中时，线程保护触发，初次失败现场保留在 results/math.log。现分两次启动，不放松单线程或 CUDA 初始化检查。

每个闭环保留四域、三种子、12 方向、全部臂及全部读出，用每域 8 张合成图、训练 2 轮取末轮，以依照相同输入规则初始化的模拟状态代替历史权重。独立 verify 后再从外部收据重开一次 verify，故每次闭环有两行复算成功标记。串行复核用源 1 的全部种子和臂，在卡 0 重放原卡 3 的源状态，翻转目标 2 合成类别，并核对 1→2 预测字节。篡改测试在类别读取函数上设置失败哨兵。无真实类别、历史分片或历史评分进入训练。真实 D2W64 六头 36 单元逐项 ACC 全等、AUC/NLL 误差 <10⁻⁹ 的回放仍需正式评分后验真，代码在首次评分与复算中都执行。任何差异均停止发布。

## 计时与排程

各集在 GPU 0 上对源 0 的全部无类别图配交替合成标签，按每个新训臂 3 轮、首轮预热、随后两轮每步同步计时。以下显存为各臂 PyTorch 分配峰值。

|代表源|新训臂|平均步 ms|最慢步 ms|峰值 MiB|
|---|---|---:|---:|---:|
|M0|D3W128|22.21|27.13|105.8|
|M0|D3W64|21.88|26.31|84.6|
|N0|D2W128|14.05|20.27|90.0|
|N0|D3W128|19.40|23.50|100.7|
|N0|D3W64|21.36|25.35|82.2|
|N0|GIN2W64|12.88|16.67|76.4|
|P0|D2W128|19.21|23.28|134.5|
|P0|D3W128|19.71|23.83|160.1|
|P0|D3W64|22.20|26.54|112.9|
|P0|GIN2W64|17.39|23.33|93.9|

按每臂 12 次训练、200 轮、每轮 17/17/5 步、双卡均分外推，复用 48 个历史模型时，新训 120 次约 45.9 分钟。代入各臂最慢步约 57.0 分钟。加上设计中的 10–25 分钟读出、推断及复算预留，建议排程约 55–83 分钟。作为成本参照，若历史两层模型也从零训练，用同宽三层的平均步耗时近似，纯训练约 70.3 分钟。该情形未经实测且不在正式矩阵内。估算未计排队，代表源和并发负载均会造成偏差，无硬时限。

## 终审后正式命令

此处仅供另派的运行会话使用。待独立复核与主控终审通过且具有运行授权后，用外部审核 JSON 为三个 ID 各指定不同、尚不存在的绝对收据目录。目录父路径须已存在，末级名同时决定 `results/<ID>/<末级名>`，不得复用。下面的摘要是验收锁定值，禁止用实时计算替代。

~~~bash
umask 077
run_root=$(mktemp -d /tmp/backbone-formal.XXXXXXXX)
python3 -B -c 'import json,sys
root=sys.argv[1]
lock="43f1144f1f3b398de790296b9b3df04999fbf4228f91d8bfa3dca20259020e27"
print(json.dumps({d:dict(snapshot=lock,digest_dir=root+"/"+d+"-"+root.split("/")[-1]) for d in ["Mutagenicity","NCI1","PROTEINS"]}))' "$run_root" > "$run_root/review.json"
BACKBONE_GPUS=0,3 bash scripts/formal.sh --datasets Mutagenicity,NCI1,PROTEINS --review "$run_root/review.json"
~~~

运行会话须持久保管外部目录及收据。按 ID 核对 `logs/<ID>/run.log` 内的 SOURCE READY、唯一 BLIND FREEZE、SCORED、INDEPENDENT VERIFY 及退出码。另行复算时在外部审核 JSON 的相应记录增加来自外部 freeze 收据的 `blind_sha256`，执行 `bash scripts/run.sh verify --dataset ID --review /绝对路径/verify.json`。失败时保留现场，禁止重新训练已封存通过的集合。
