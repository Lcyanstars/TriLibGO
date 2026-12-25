# 与 R120、R240 对弈

先按[模型包与 CPU 快速开始](opponents.md)安装权重和编译 Qt 程序。顶部菜单列出已安装的对手，优先选择边长 5 的 R120，默认玩家执黑。**Play White** 让模型先下，**Local game** 恢复双人模式。切换模式会重开对局。用 **Save Replay** 保存，**Undo** 回到上次人工决策之前。用 **Load Replay** 打开[人类执白示例](../records/r120_vs_human_white.jsonl)。右侧显示模型名称、贴目、搜索预算和当前状态。

| 对手 | 边长 | 黑贴白 | 模型 | 根候选数 | 每手模拟 |
|---|---:|---:|---|---:|---:|
| R120 | 5 | 4.5 目 | Small Transformer，方向边界特征 | 16 | 128 |
| R240 | 3 | 11.5 目 | Honeycomb GNN | 8 | 64 |

两种模式均禁自杀，前八手禁停，双方连续停手按盘面面积计分，无训练手数上限。模型使用 CPU FP32，复用训练的张量规则和搜索，根节点不加随机噪声。切换对手会更换常驻 Python 进程，启动时核对边长、贴目和搜索预算。

## 本地恢复

可执行文件放在仓库的一级构建目录。Qt 从仓库的 `.conda/trilibgo-rl` 环境启动 Python，自动检测 `artifacts/tensor/gui` 下的权重。权重和本地环境均不进 Git。在仓库根目录运行相应片段，重启程序后即可选择对手。

### 边长 5 · R120

```python
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

with ZipFile("TriLibGo_fresh120_92etwtj2_selfplay_ptcxdide.zip") as archive:
    weights = archive.read("model_120.pt")
assert sha256(weights).hexdigest() == "a46b61be1711a333e364cf5b16f4f2f29acd4ec80f8dd44c366a2d415b868e81"
target = Path("artifacts/tensor/gui/r120.pt")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(weights)
```

### 边长 3 · R240

```python
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

with ZipFile("TriLibGo_tensor_s3_run_2lnbip4v.zip") as archive:
    weights = archive.read("model_240.pt")
assert sha256(weights).hexdigest() == "8204e23e0c999578f5965086c2f40e7bc1f9ea21c9cb33a9704ce4eb1ae9b23f"
target = Path("artifacts/tensor/gui/r240.pt")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(weights)
```

前端只向模型发送当前对局的落子序列。模型返回动作编号后由 C++ 规则引擎重新检查。重开或悔棋后旧请求自动失效。
