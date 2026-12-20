# TriLibGo 单卡张量实验

这是独立实验入口，保留原来的 CPU / 单卡混合训练。训练规则为禁自杀、简单劫、前 8 手禁停、双停数面积，输入固定 2 帧。张量没有对批内的棋局或搜索树逐一做 Python 调用。Python 驱动固定轮数、手数和树深度循环，默认用 CUDA Graph 重放单次决策。在 CPU 可执行同一算法作验证。没有多卡同步或自动续训。

## 在 Colab 验证

在 Colab 打开 [TriLibGo_Tensor.ipynb](../python/rl/TriLibGo_Tensor.ipynb)，选择 GPU 运行时并全部运行。修改内嵌代码后从根目录运行 `python python/tools/package_tensor_colab.py` 更新该文件，并将相同副本写入 `artifacts/colab/`。

默认 `parallel` 模式只测 256、512、1024 盘，固定每手 64 次模拟、Triton FP16 推理和相同初始权重，关闭优化器。每档独立跑四轮完整手数上限（边长 3 为 108 手），第一轮预热，取后三轮有效手速的中位数。自对弈计时覆盖收尾的面积计算和稳活检查，不含编译、校验与写盘。另报含填充的处理速度，便于区分批内有效手比例和硬件吞吐。最后一轮按每盘有效长度抽取第 7 手、中段、最后一个有效决策。最后一手可能是截断前的决策。分别在相同噪声与无噪声下对照 FP32，记录落子差异和策略总变差距离。测速无法代替棋力评测。

另有两种 12 手短局测试。选择 `compare`，固定 games 比较原版 FP32、Triton FP32 与 Triton FP16。选择 `limit`，用 PyTorch 从 256 盘逐档翻倍到 games 上限，遇到显存不足时二分。最大跑通盘数只针对短局。若未出现显存不足，测到的最大值只是下界。

按 PyTorch 保留显存峰值加上完整回放窗口及下一批轨迹估算训练开销，预留至少 20% 可用显存。估算可能重复计算部分轨迹，也未实测完整优化器开销。只有勾选 train_after_benchmark 才从零训练。所有模式都从余量足够的 FP16 档位中选择达到最快速度 95% 的最小档位。没有成功的 FP16 档位就跳过训练。结果包中 summary.json 保存设备与档位，benchmark.json 保存逐轮数据与精度对照，failures.json 保存失败日志，timing.json 保存耗时。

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
- 学习采用合法动作掩码。双停使用全部标签。截断时，只有保底赢家确定才监督胜负，始终屏蔽截断的分差和归属。损失按整批大小归一化。回放默认保留最近四批，先按批、再按有效手采样。双停样本太少时应优先检查终局监督覆盖率。
- 新旧实验同时改变了并发、预算分配、训练目标和样本比例。比较吞吐时匹配规模和每手模拟数，比较棋力时应逐项消融。文件写入、指标汇总和命令行控制仍在 CPU。

## 复查 40 轮

在仓库根目录，先运行 `python -m python.tools.audit_endings <训练结果.zip>`。随后用 `python -m python.tools.extend_endings <训练结果.zip> artifacts/audit/model40.pt` 重算续下实验。后者需要对应最终模型的纯参数字典；本次本地已提取。最后用 `python -m python.tools.render_endings` 生成专用于该批记录的交互报告。续下实验按 CPU、种子 37 和原始动作编号复算。只处理可信来源的训练检查点。
