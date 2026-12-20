# 三气围棋边长 3 自博弈实验

先看同一组开局、双方交换颜色后的胜负和棋谱。记录平均分差、触发手数上限的比例，再检查停着、救棋、提子等局部行为。单一损失值或提子次数无法区分有效进攻、无谓交换和反复打劫。

## 为什么改模型和搜索

边长 3 有 54 个落子顶点，加停着共 55 个动作。内部顶点度数为 3，部分边界顶点只有 2 个邻居。相邻两层顶点朝向交替。新网络直接按真实边求邻居特征之和，保留度数差异。每个残差块同时看本点、邻点和全盘均值。四层可以传播四跳局部信息，长串仍需要从数据中学，模型并不直接知道哪一手能提子。输入保留棋盘与全局特征两路，输出保留原五个头。新网络与旧 CNN 权重不兼容。

沿用 [AlphaGo Zero](https://www.nature.com/articles/nature24270) 的搜索和终局监督，参考 [KataGo](https://arxiv.org/abs/1902.10565) 的辅助目标，保留归属、分差、气数损失。三个配置都从随机权重开始，关闭手工战术奖励及预训练。固定贴 2.5，前 8 手禁停，双停后直接按盘面数面积，避免把自动清死子的判断当作真值。双方都不提死子时，这和人工终局裁定可能不同。108 手截断局按当时盘面数子，降低终局目标权重。

低预算方案参考 [Gumbel AlphaZero](https://openreview.net/forum?id=bERaNdoegnO) 和 [Mctx](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/policies.py)。根节点无放回选取最多 8 个候选，分轮模拟并淘汰一半。实际落子用带噪声的胜出者，训练目标用先验和补全后的动作价值计算，去掉抽样噪声。未访问动作采用根估值与已访问动作先验加权价值的混合估计。这里用固定 Q 系数，树内仍用 PUCT，属于混合实现。评估关闭根噪声。

## 试跑记录

本地 CPU，种子 17，每组两轮，每轮 8 盘、24 次参数更新。表中两列胜场分别来自同一批 24 个四手开局，逐一换色，裸策略在合法动作中取最高分。随机对手均匀选择合法动作，贪心对手优先提最多子，同分随机。最后两列只统计第二轮自博弈。

| 配置 | 对随机胜场 | 对贪心胜场 | 触及 108 手 | 自博弈耗时 |
|---|---:|---:|---:|---:|
| 初始网络 | 7/48 | 1/48 | — | — |
| honeycomb_side3，PUCT 64 次 | 18/48 | 1/48 | 3/8 | 102.9 秒 |
| gumbel_side3，16 次 | 22/48 | 0/48 | 7/8 | 35.2 秒 |
| gumbel_neutral，16 次 | 20/48 | 0/48 | 1/8 | 30.8 秒 |

最后一组取消了停着先验折扣和基于网络估值的连续停着限制。它值得作为下一次训练起点。自博弈截断少了，裸策略对随机仍有 32/48 盘截断。胜率和分差都受到截断计分影响。PUCT 在第一轮后走了续训路径，试跑期间加入了随机状态恢复。不同模拟预算、单个训练种子和少量棋局都限制了比较。这个结果不足以给算法排名，也无法证明换卡会提高棋力。

## 运行与续训

从仓库根目录运行。CPU 可把下列命令的 cuda 换成 cpu。配置默认 auto，显式指定 cuda 时若不可用会报错。单卡用一个 Python 进程，8 盘共享模型，按轮合并各树的叶子请求。每树最多 8 个叶子，实际批次取决于树的进度。落子、合法性、树遍历仍在 CPU。旧 CPU 多进程配置仍可用。

```bash
python -m python.rl.train --config python/rl/configs/gumbel_neutral.json --device cuda --iterations 2 --output-dir artifacts/colab/test
python -m python.rl.train --config python/rl/configs/gumbel_neutral.json --device cuda --iterations 10 --output-dir artifacts/colab/test --resume artifacts/colab/test/checkpoints/gumbel_neutral_iter2.pt
```

iterations 是总轮数。新实验用独立目录，空启动会重置日志和最佳模型。只加载可信的本地检查点。第 1 轮先保存基准，此后每 5 轮和当前基准换色对弈。report.html 可复盘，model.onnx 是当前基准，最新候选在 checkpoints 下。指标文件统计每轮时排除 event 为 best_update 的额外记录。

以下命令针对第一条训练命令的输出。每次竞技场同时测同初始化的未训练模型。另换 seed 可生成新开局，避免反复根据一套题调参。

```bash
python -m python.rl.arena --config python/rl/configs/gumbel_neutral.json --checkpoint artifacts/colab/test/checkpoints/gumbel_neutral_iter2.pt --pairs 24
python -m python.rl.arena --config python/rl/configs/gumbel_neutral.json --checkpoint artifacts/colab/test/checkpoints/gumbel_neutral_iter2.pt --pairs 24 --simulations 16 --device cuda
python -m python.rl.tactics --config python/rl/configs/gumbel_neutral.json --checkpoint artifacts/colab/test/checkpoints/gumbel_neutral_iter2.pt --positions 256
```

战术题取自另一随机种子的合法对局。只测提子后至少两气，或没有合法提子时把被叫吃的串延到至少两气。它们不覆盖弃子、劫争或全局价值。可单独设置 training.tactic_steps 做有监督预训练对照，默认 0。

## Colab 和 A800

运行 `python python/tools/package_colab.py`，将生成的 `artifacts/colab/TriLibGo.ipynb` 上传到 Colab，选 GPU 后依次运行。独立版已经内嵌源码。若使用仓库中的 [colab.ipynb](../python/rl/colab.ipynb) 模板，需按提示再上传 `artifacts/colab/trilibgo-rl.zip`。默认目录随运行时释放，使用最后一个单元下载，或把 output 改到已挂载的持久目录。

在 A800 上先用一张卡跑相同两轮，比较每秒自博弈样本 positions_per_second、训练耗时和显存占用。若 CPU 满载而 GPU 空闲，优先优化规则和树遍历。若推理占主导，可同时把 games_per_iteration 和 concurrent_games 提到 16 或 32 做吞吐测试。多卡优先分别跑不同种子和等预算 PUCT 对照，各用独立配置、输出目录和 CUDA_VISIBLE_DEVICES。当前没有跨卡同步训练。正式比较应控制总计算时间，分开报告裸策略与等模拟预算搜索的表现，并按开局对统计不确定性。
