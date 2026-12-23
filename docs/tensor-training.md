# TriLibGo 单卡张量实验

[实验路线](experiment-log.md) · [边长 5 蒸馏后自弈](side5-transfer.md)

下文的 Side5 通用 Notebook 用于从零训练及常规续训。用 R240 学生初始化请生成专用 Notebook，首段包含三组换色对照。

这是独立实验入口，保留原来的 CPU / 单卡混合训练。训练规则为禁自杀、简单劫、前 8 手禁停、双停数面积，输入固定 2 帧。张量没有对批内的棋局或搜索树逐一做 Python 调用。Python 驱动固定轮数、手数和树深度循环，默认用 CUDA Graph 重放单次决策。在 CPU 可执行同一算法作验证。没有多卡同步或自动续训。

[边长 3 参数、240 轮训练曲线与评测](side3-training.md) · [边长 5 Transformer 验证 Notebook](../python/rl/TriLibGo_Side5.ipynb)

## 首轮缓存与终局压缩对照

[TriLibGo_Side5_Reuse.ipynb](../python/rl/TriLibGo_Side5_Reuse.ipynb) 在单个 GPU 运行时内依次完成算子融合对照、首轮自弈缓存对照与打包。无需原有训练包。第一组默认复现原来的 Small 和 Base 五档融合测速，输出 `fusion_small.json` 与 `fusion_base.json`，可设 `fusion_models=skip` 跳过。第二组输出 `reuse_small.json`，默认用初始 Small、128 盘、每手 128 次模拟，贴目 5.5，关闭额外算子融合。对照期间权重固定，不做梯度更新。第二组的命令行等价入口如下。

```bash
python -m python.rl.tensor_reuse_profile --preset small --games 128 --simulations 128 --window 8 --output artifacts/tensor/reuse/small.json
```

先按第一轮的混合开局比例生成完整的 300 手轨迹。各模式重放相同的局面、贴目和 Gumbel 噪声。默认取第 1–8、147–154、293–300 手，中后段用前一手预填缓存。设 `window=0` 可重放全部 300 手。动作一致率比较活跃局面的搜索建议，含开局时会被强制随机着法覆盖的建议。若某个建议与原版不同，下一步仍回到原版局面，防止后续比较因局面分叉失去可比性。

| 模式 | 工作量与时间 |
|---|---|
| original | 生产路径，整手 CUDA Graph。 |
| split | 搜索由 Python 调度，按批量重放网络图，保留全部推理。用来衡量调度成本。 |
| cache | 沿上一手胜出分支复用未加噪声的原始策略和价值，不继承访问次数和 Q 值。 |
| compact | 对已结束的整盘及树内双停节点跳过网络，仍按规则计算终局分数。 |
| both | 合并两项优化，按未命中量选推理批量。 |

缓存逐盘核对完整根状态，含前一盘面、行棋方、停着次数和上一手。匹配后沿原树的动作链接查找同一路径。换权重、换贴目或开局着法偏离预测时，对应缓存失效。边长 5 Small 的训练 Notebook 默认选 `reuse=both`，按需重放推理图。选择 `reuse=off` 可回到原版整手图。参见[初始权重对照](experiment-log.md#算子融合和搜索复用)与[20 轮实测](side5-transfer.md)。

`summary.speedup` 以 original 为基准，包含缓存查询、动态索引同步、补齐及还原结果的成本。命中率、终局占比、补齐比例和实际减少的推理行数都以原计划推理行数为分母。请同时比较 `action_agreement` 和 `mean_tv`。显存记录是同进程内保留原版图与已捕获分批图时的峰值。压力窗口 `stress_25` 让末尾四分之一的棋局固定为已结束，保留其他棋局的原始状态，单独报告，排除在主结果之外。初始权重的命中率与双停率不能代替成熟模型的测量。

## 边长 5 的 GPU 选型

[A100 40 GB 实测数据与短训配置](side5-a100.md) · [推理融合测速](../python/rl/TriLibGo_Side5_Fusion.ipynb) · [模式说明与原理](side5-operators.md)

把 [TriLibGo_Side5_Profile.ipynb](../python/rl/TriLibGo_Side5_Profile.ipynb) 上传到 Colab，选择可用的 GPU 后全部运行。以结果 JSON 中的设备名为准。无需训练包。默认依次启动四个独立进程，使用相同的局面池与根噪声。也可选 `models=base` 单独测主力模型。命令行单组示例如下。

```bash
python -m python.rl.tensor_sweep --preset base --output artifacts/tensor/h100 --batches 128 64 32 256 512 --simulations 128 64 --update-batches 128 256 512 1024 --repeats 3
```

| 档位 | 主干 | 宽度 | 外层块数 |
|---|---|---:|---:|
| base | Transformer | 384 | 5 |
| small | Transformer | 256 | 3 |
| large | Transformer | 512 | 8 |
| gnn | Honeycomb GNN | 96 | 10 |

- **搜索**。共 40 档实测，FP16 网络、16 个根候选、Triton、CUDA Graph。可另开 1024 盘和 256 次模拟。预热后对固定局面计时，默认取三次中位数。每手吞吐包含一次完整搜索。比较同一模型、同一模拟次数下共同局面上的动作一致率及策略总变差距离。首个成功档另测搜索分项，base 还测 25% 棋局结束时静态补齐的代价。
- **训练更新**。共 16 档实测，临时模型用真实搜索策略及合成终局标签做 FP32 更新。CSV 中每个搜索档和更新档的组合由两项独立计时推算。JSON 保留原始耗时、分项、显存及失败原因。运行日志和可用时每 500 毫秒的 `nvidia-smi` 采样随 ZIP 下载。采样包含预热和捕获，显存占用率不能代表计算利用率。
- **读结果**。按 46,080 盘、每盘固定调度 300 手、累计抽样 16,404,480 个训练局面折算。排除编译、捕获、日志、存档、评测等开销。每个模型与搜索预算单独排序，按双图评测、训练时搜索图与 17 份棋谱共存估算显存，低于初始可用量的 85% 才考虑。在最短时间的 103% 内优先选估计显存较小的组合。可填当前 CU/小时看同等工作量的费用估计。实际显存还受缓存、碎片和框架工作区影响。
- **用于训练**。把选定的 `preset`、`games`、`simulations`、`batch_size` 填进训练 Notebook。默认每轮更新步数为 `max(1, round(games * 150 / 108 * 256 / batch_size))`，命令行可用 `--steps` 覆盖。改变并行数也改变每轮训练量、回放容量及每次调整贴目前的样本量。仅在 128 盘时，360 轮刚好等于上述对局量。先短训核对整轮吞吐、显存和换色评测，再决定训练预算。

原 GNN 的逐块分析仍可用 `python -m python.rl.tensor_profile --output artifacts/tensor/profile.json`。

### 逐轮诊断

`settings.json` 记录设备、框架与 `metrics_version=2`。完整结果和滚动存档中的 `metrics.jsonl` 均保留本次启动以来的逐轮记录。续训新段从恢复轮的下一轮开始。保留原有顶层指标，新增以下字段。

| 字段 | 解释 |
|---|---|
| `fresh.first/middle/last` | 每局在首次可训练、可训练段中点及最后可训练的一手，使用更新前的模型重新预测。记录策略 KL、首选与搜索目标最大概率点的一致率、最大先验概率、胜负值幅度、MSE 和准确率。按行棋方视角计算，准确率只统计已判且非和棋的对局。无标签时为 null。搜索目标受探索噪声影响，一致率高低不能直接说明搜索提升了棋力。 |
| `learner` | 实际抽样的训练局面数、策略交叉熵与目标熵、KL、已判样本胜负 MSE、双停样本归属 MSE 与分差误差（`score_mae` 按目数）、裁剪前梯度范数均值、最大值和超过 1 的更新比例。 |
| `games_summary.all/normal/explore/random` | 手数分布、停着比例、首手及前八手多样性、双停目差。开局按原坐标统计，未合并对称。重复指落子前的棋色分布与行棋方至少三次相同，忽略块编号和劫禁，排除终局补齐。只供分析，不改规则。 |
| `replay_rounds`、`forced_moves` | 当前回放轮数与本轮被排除的强制随机手数。 |
| `training_samples_per_second`、`round_seconds`、`overhead_seconds` | 训练样本吞吐、本轮耗时及自弈和更新之外的耗时，均不含写盘和末轮评测。 |
| `search_peak_mb`、`update_peak_mb` | CUDA 各阶段峰值分配量，单位 MiB，含常驻数据。 |

## 边长 5 的独立训练

将 [TriLibGo_Side5.ipynb](../python/rl/TriLibGo_Side5.ipynb) 上传到 Colab，选择 GPU 运行时并全部运行。它内嵌 Python 源码，默认从零训练 Transformer 到 R20，并以 R10 为对手换色评测。边长 3 的 R240 权重、GUI 和训练入口保持独立。也可以在装有 CUDA、PyTorch 和 Triton 的机器上从仓库根目录运行同一配置。

```bash
python -m python.rl.tensor_train --baseline --side 5 --architecture transformer --iterations 20 --search-backend triton --fp16-search --verify-search --checkpoint artifacts/tensor/s5/latest.zip --output artifacts/tensor/s5/run1
```

命令行省略 `--iterations` 时，边长 5 基线默认跑满 360 轮。验证段沿用 360 轮的学习率与开局计划。R20 的换色结果用于检查训练能否起步，不能直接与旧 GNN 的换色胜率比较。完整对照须固定开局、贴目、训练量与搜索预算，并将双方模型直接换色对战。还要单独记录训练用时和每手延迟。

### Transformer 主干

参考 [KataGo 的嵌套瓶颈与 Transformer](https://github.com/lightvector/KataGo/blob/master/docs/NetworkArchitectures.md#transformer-block)。主干宽度 384，5 个外层残差块，每块将通道压至 192，经过 2 层注意力再恢复到 384。每层 6 头，每头 32 维，使用预归一化 RMSNorm、可学习的二维 RoPE 和宽度 512 的 SwiGLU。默认总参数量 5,342,021。PyTorch 的 scaled_dot_product_attention 按运行时选择实现。

将 150 个顶点分别作为 token。局部输入按中心、竖直边和两种斜边收集，棋盘外补零。位置编码使用真实平面坐标。每个训练样本从六种旋转及其镜像中抽一种，同步变换特征、合法点、策略和归属。停着位置与全局量不变。搜索和评测不做随机变换。旧版 GNN 的聚合对方向不敏感，保留原有训练方式。两套模型的对照也包含增强方式的差异。

可在 Notebook 选择 `gnn`，或在命令行指定 `--architecture honeycomb` 使用原 96 通道、10 块 GNN。恢复旧 GNN 训练需明确选择相同架构。权重不跨架构载入。

### 和 KataGo 的输入差异

当前两套基线使用相同的 12 个棋盘平面与 9 个全局量，详见 [R240 报告](side3-training.md)。KataGo 的 Transformer 模型版本 17 沿用 [V7 编码](https://github.com/lightvector/KataGo/blob/master/cpp/neuralnet/modelversion.cpp)，有 [22 个平面与 19 个全局量](https://github.com/lightvector/KataGo/blob/master/cpp/neuralnet/nninputs.h)。[V7 特征实现](https://github.com/lightvector/KataGo/blob/master/cpp/neuralnet/nninputs.cpp#L2173) 包含最多五手着手及停着记录、劫禁点、征子、依规则计算的区域及终局阶段信息。气数按一、二、恰好三气分层。三气围棋将双方棋块分别分为一、二、至少三气，显式提供合法落点、前一盘面、六类棋块数量占比和当前执色。棋块编号仅用于规则计算。

### 搜索与训练

棋盘有 150 个落点，每盘上限 300 手。根节点依次保留 16、8、4、2 个候选，每阶段给存活的每个候选追加 2、4、8、16 次模拟，每手共 128 次。搜索使用 FP16 网络，树统计和训练使用 FP32。默认每轮 128 盘，训练 178 步，每批 256 个局面，从最近 16 轮采样。360 轮共 46,080 盘。128 盘是首次试跑的设置，Notebook 会逐轮显示实际吞吐、显存峰值和预计剩余训练时间。

| 轮次 | 正常带噪搜索 | 开局 Gumbel 噪声加倍 | 均匀随机落子 |
| --- | --- | --- | --- |
| 1–120 | 32 盘 | 32 盘，前 8 手 | 64 盘，前 4 手 |
| 121–240 | 64 盘 | 32 盘，前 6 手 | 32 盘，前 2 手 |
| 241 起 | 80 盘 | 32 盘，前 4 手 | 16 盘，前 2 手 |

随机组只在指定手数内从合法落点均匀采样，这些手从所有训练目标中剔除。后续的搜索着法正常训练。默认初始黑贴白 5.5 目，这是试验起点。第 11 轮起只用正常组的结果校准贴目。按组查看黑白胜率和未定盘数，避免把开局比例变化误读为棋力变化。策略 KL 和胜负均方误差来自训练抽样。实力比较用同贴目、同开局的换色评测。连续跑满 360 轮时以第 120 轮为对手，续训时以恢复的模型为对手。

长任务建议勾选 `save_to_drive`。每 10 轮和本段结束时更新 `latest.zip`，默认只保存在运行时本地。要分段运行，可先保留默认 `stop_round = 20`，下一段选择上传 ZIP 或指定路径，将目标调到更高的绝对轮次。命令行使用 `--continue-from artifacts/tensor/s5/latest.zip`、新的 `--output` 目录和表示**追加轮数**的 `--iterations`。恢复模型、AdamW 和贴目，开局与学习率继续按全程轮次计算。回放池和贴目统计窗口重新积累。滚动存档只供续训，分析棋谱请保留每段完成后下载的完整 ZIP。

## 边长 3 的 Colab 验证

在 Colab 打开 [TriLibGo_Tensor.ipynb](../python/rl/TriLibGo_Tensor.ipynb)，选择 GPU 运行时并全部运行。修改内嵌代码后从根目录运行 `python python/tools/package_tensor_colab.py` 更新该文件，并将相同副本写入 `artifacts/colab/`。

## 从上一次边长 3 训练的末轮继续

把上次下载的结果包保存在本地，运行以下命令生成独立笔记本。将文件名换成实际的结果包名。

```bash
python python/tools/package_tensor_colab.py --continue-from TriLibGo_tensor_s3_run_233ya_u4.zip
```

第 120 轮存档会生成 `artifacts/colab/TriLibGo_Continue_120.ipynb`。在 Colab 选择 GPU 后全部运行，无需上传旧结果包。笔记本中含有训练权重，分享时也会一并分享权重。默认新增 120 轮，编号为 121 至 240。初始贴目继承上次末轮的 `next_komi`，每五轮按已判局黑方得分率调整。所有续训评测使用最后一轮实际贴目，固定开局换色对战的对手为续训前的模型。

第一版结果包只有权重、训练指标和动作，没有 AdamW 状态或完整搜索目标。续训时重新初始化 AdamW，用新自博弈重建回放窗口。默认学习率前五轮从 0.00003 升至 0.00015，随后余弦降至 0.00006。新版结果包另存末轮优化器状态，下一次会自动读取。每段续训都重建回放窗口和学习率计划。命令行等价入口如下。

```bash
python -m python.rl.tensor_train --baseline --continue-from TriLibGo_tensor_s3_run_233ya_u4.zip --iterations 120 --seed 157 --search-backend triton --verify-search --output artifacts/tensor/baseline02
```

## 混合开局

新版 `--baseline` 默认使用混合开局，从零训练和续训均可用。训练第一版模型时使用的全正常开局可通过 `--no-mixed-openings` 或取消勾选笔记本中的 `mixed_openings` 恢复。

| 每轮 256 盘的棋谱编号 | 分组 | 开局处理 | 参与学习 |
|---|---|---|---|
| 1–64 | normal | 常规带噪搜索 | 从第 1 手开始 |
| 65–128 | explore | 前 4 手根节点 Gumbel 噪声乘 2 | 从第 1 手开始 |
| 129–256 | random | 黑白各在合法落点中均匀随机走 1 手 | 从第 3 手开始 |

更换并行盘数时按 1:1:2 划分。CUDA Graph 仍按固定批量搜索，前两手随机组使用独立同分布的 Gumbel 噪声在合法落点中取最大值，覆盖搜索结果。这些强制动作保留在棋谱，回放采样时从所有训练目标中排除。评测沿用配对随机四手开局。

贴目只由正常组调整。默认每五轮累计 320 盘正常组棋局，沿用原有已判局门槛和 45%–55% 的调整区间。`metrics.jsonl` 中 `colors` 统计全部对局，`opening_colors` 分组记录黑白胜率及未定数，`training_moves` 只含可训练手数。胜负标签覆盖率和搜索目标熵也按可训练手数计算。

## 从零训练基线

默认 `baseline` 模式直接训练。边长 3，种子 37，每轮 256 盘，每手 64 次模拟，每盘至多 108 手。120 轮共 30,720 盘。每轮 AdamW 更新 128 次，批量 256，回放最近 16 轮。前 5 轮将学习率线性提高到 0.0006，随后按余弦降至 0.00006。每 5 轮保存一次模型。命令行等价入口为

```bash
python -m python.rl.tensor_train --baseline --search-backend triton --verify-search --output artifacts/tensor/baseline01
```

网络采用 64 通道和 6 个残差块。逐点输入增加己方和对方棋串各自的 1 气、2 气、3 气以上六个平面，不输入任意的棋串编号，也不再训练当前气数预测头。策略学习根搜索改进分布，胜负监督使用双停和可确认截断局，归属及分差只使用双停局。没有提子奖励。参考 [Mctx 的混合价值补全](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/qtransforms.py)，未搜索动作使用混合价值，根部排序和训练目标共用随访问数变化的缩放。这里将归一化分母下限设为 1，避免放大微小差异。探索噪声只进入选点排序。

默认起始贴目为 2.5。前 10 轮保持不变，之后每 5 轮汇总该窗口内的已判定局，至少要有 128 盘且达到窗口总盘数的一半。黑方得分率超过 55% 时下一轮白贴增加 1，低于 45% 时减少 1，和棋按半分计。半整数起点始终保留半整数。网络全局输入包含当前行棋方视角的贴目，回放保留采样时的贴目，CUDA Graph 使用原地更新的设备张量。可关闭 Notebook 的 `auto_komi` 或传 `--no-auto-komi` 做固定贴目对照。

查看 `metrics.jsonl` 的 `komi`、`next_komi`、`colors`、`value_coverage` 和 `target_entropy`。黑白胜率以已判定局为分母，和棋进入分母，未定局单列。若无已判定局则胜率为空。调整贴目会改变胜率，跨轮比较应同时查看贴目、局数与未定比例。

## 验证棋力

最终评测固定使用起始贴目。除 `arena.json` 的随机、贪吃对手外，`matches.json` 比较最后一轮与同次训练第 10 轮（短跑时取总轮数的一半向下取整，最少第 1 轮）。128 个随机四手开局分别交换颜色，双方关闭探索噪声，裸策略和等预算搜索分开评测。`as_black`、`as_white` 统计受测模型执各色时的成绩，`colors` 统计全场黑白胜率。逐手记录见 `match_raw.pt` 和 `match_search.pt`。

主指标为等预算搜索的保守得分率，胜得 1 分，和得半分，负和未定得零分。按开局配对做 4096 次自助重采样，至少 64 对且估计的单侧 95% 下界超过 50% 才通过。这只验证本次训练后期相对早期的提升，不证明跨种子稳定或绝对棋力。

## 可选测速

`parallel` 模式只测 256、512、1024 盘，固定每手 64 次模拟、Triton FP16 推理和相同初始权重，关闭优化器。每档独立跑四轮完整手数上限（边长 3 为 108 手），第一轮预热，取后三轮有效手速的中位数。自对弈计时覆盖收尾的面积计算和稳活检查，不含编译、校验与写盘。另报含填充的处理速度。最后一轮抽取开局、中段和最后一个有效决策，分别在相同噪声与无噪声下对照 FP32。

另有两种 12 手短局测试。选择 `compare`，固定 games 比较原版 FP32、Triton FP32 与 Triton FP16。选择 `limit`，用 PyTorch 从 256 盘逐档翻倍到 games 上限，遇到显存不足时二分。最大跑通盘数只针对短局。若未出现显存不足，测到的最大值只是下界。

测速模式沿用四层网络与旧输入，仅勾选 train_after_benchmark 时才追加同架构训练。根据保留显存峰值及回放大小估算，预留至少 20% 显存，从符合条件的 FP16 档位中选择达到最快速度 95% 的最小档位。没有成功档位时跳过追加训练。结果包中 summary.json 保存设备与档位，benchmark.json 保存测速数据与精度对照，failures.json 保存失败日志，timing.json 保存耗时。

自对弈、裸策略对战和带搜索对战共用同一份推理权重。每轮训练后从 FP32 主模型原地刷新 FP16 权重，保证 CUDA Graph 使用更新后的参数。合法性掩码、概率、搜索统计、优化器更新和存档保持 FP32。对战关闭探索噪声，arena.json 的 inference_dtype 记录实际网络精度。CUDA 的 torch 和 triton 后端默认开启 FP16，CPU 默认 FP32。可用 `--fp16-search` 或 `--no-fp16-search` 手动指定。reference 后端和精度校验中的基准模型固定 FP32。

用训练存档复查精度可运行 `python -m python.tools.check_search_precision <训练结果.zip> --output artifacts/tensor/precision.json`。该命令用最后一轮保存的权重，在最后一轮轨迹上重新搜索。默认在 CPU 运行，使用 PyTorch 搜索实现，支持 `--device cuda` 和 `--simulations 64`。

同一命令加 `--batch-sweep` 并另设输出文件，可用最后 1024 盘的中段局面比较 256、512、1024 三个批量。每轮轮换测试顺序，用相同的模型、局面和探索噪声，记录三次搜索吞吐及落子差异。这里只测 FP32 搜索，不包括整局推进和计分。

```bash
python -m python.rl.tensor_train --device cuda --side 3 --games 256 --steps 128 --iterations 10 --evaluate --output artifacts/tensor/run01
python -m python.rl.tensor_train --device cpu --side 4 --games 4 --steps 2 --iterations 1 --horizon 24 --evaluate --output artifacts/tensor/check01
```

每次使用不同输出目录。模型文件为纯 state_dict，动作记录是 [棋局, 手数]，停着编号为顶点数，第二次连续停着之后的填充应忽略。评价时同一四手开局分别让模型对随机、贪心对手各换色一次。评估器和旧版本使用不同随机流，不能按同一个具体开局比较。board_wins 使用盘面胜负，decisive_wins 排除未定截断局。真实双停仍按形式规则结算。

## 实现与限制

- 状态按 [B, 2N+4] 存储，带符号的棋串编号同时表示颜色。给空点相邻的三个编号去重，再按串聚合气数。一步只需合并相邻友串和清除被提串。单子劫由上一步盘面和新串大小判定。位置和历史完整保留于搜索节点中。
- 用两色沿空点传播求面积，固定 N−1 次覆盖最坏路径。规则不依赖 64 位位棋盘，网络仍用稠密邻接矩阵。传播、网络和搜索临时存储会随棋盘变大，尚未针对大边长优化。
- 根部 8 个候选按 8、4、2、2 分配 16 次模拟。每个候选独立运行 PUCT，树内按顺序更新，候选间和棋局间并行。合法着法不足时用合法候选填充空槽并屏蔽其结果，真实有效模拟数会减少。增加模拟数时按 16 的倍数重复各阶段。终局按盘面算精确值。
- 命令行 `--search-backend reference` 保留原实现。`torch` 默认只推理策略和价值，CPU 额外跳过未终局的算分并提前结束树遍历。`triton` 为每棵树独立并行比较候选动作，遇到未扩展边立即结束选点。每个终局单独传播到稳定，未终局直接使用网络价值。自对弈结束后仍由规则生成监督标签。`--fp16-search` 只将推理模型设为半精度，每轮更新后原地刷新权重。可用 `--verify-search` 在测速前与原版进行校验。
- 学习采用合法动作掩码。双停使用全部标签。截断时，只有保底赢家确定才监督胜负，始终屏蔽截断的分差和归属。损失按整批大小归一化。回放先按批、再按有效手采样，基线保留最近 16 批，旧配置保留最近 4 批。双停样本太少时应优先检查终局监督覆盖率。
- 新旧实验同时改变了并发、预算分配、训练目标和样本比例。比较吞吐时匹配规模和每手模拟数，比较棋力时应逐项消融。文件写入、指标汇总和命令行控制仍在 CPU。

## 复查 40 轮

在仓库根目录，先运行 `python -m python.tools.audit_endings <训练结果.zip>`。随后用 `python -m python.tools.extend_endings <训练结果.zip> artifacts/audit/model40.pt` 重算续下实验。后者需要对应最终模型的纯参数字典；本次本地已提取。最后用 `python -m python.tools.render_endings` 生成专用于该批记录的交互报告。续下实验按 CPU、种子 37 和原始动作编号复算。只处理可信来源的训练检查点。
