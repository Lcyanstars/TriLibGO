# 三气围棋 · R240 与 R120

R240 是边长 3 的教师模型。R120 先在小盘上学习 R240 的策略、价值和归属，再开放边长 5 的完整棋盘，自弈训练 120 轮。编号表示各自的训练轮数，两者适用的棋盘不同。

| 模型 | 棋盘 | 网络 | 参数量 | 黑贴白 | 根候选 | 每手模拟 |
|---|---|---|---:|---:|---:|---:|
| R240 | 边长 3，54 点 | Honeycomb GNN，64 通道，6 块 | 105,861 | 11.5 目 | 8 | 64 |
| R120 | 边长 5，150 点 | Small Transformer，256 通道，3 块，方向边界特征 | 1,413,509 | 4.5 目 | 16 | 128 |

## 文件与许可

发布包 `TriLibGo-R240-R120.zip` 包含以下三个文件、CPU 推理所需的 Python 代码和 Qt 桌面程序源码。代码、权重与示例棋谱沿用项目的 MIT 许可，见包内 `LICENSE`。权重仅含 PyTorch FP32 模型状态字典。继续训练所用的优化器、回放池与训练日志均未打包。

| 文件 | SHA-256 |
|---|---|
| `artifacts/tensor/gui/r240.pt` | `8204e23e0c999578f5965086c2f40e7bc1f9ea21c9cb33a9704ce4eb1ae9b23f` |
| `artifacts/tensor/gui/r120.pt` | `a46b61be1711a333e364cf5b16f4f2f29acd4ec80f8dd44c366a2d415b868e81` |
| `records/r120_vs_human_white.jsonl`（LF） | `56cea3d78617afe597237509ca64b25bb37d1c6607b86966533930dc45e54d13` |

## 在 CPU 上验证

解压后进入包含 `CMakeLists.txt` 的目录。如果使用完整仓库，只需将两个权重按上表路径放入仓库，保留已有源代码。从该目录运行下面的命令。已使用 Python 3.10 和 PyTorch 2.11 CPU 版验证。

```sh
conda create -p ./.conda/trilibgo-rl python=3.10 pip -y
conda activate ./.conda/trilibgo-rl
python -m pip install numpy
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m python.tools.verify_opponents
```

验证程序重放整盘棋，检查落点、行棋方、合法性与终局分差，再校验两份权重，分别搜索空盘首手。只运行推理无需 Qt、CUDA 或 ONNX Runtime。用 Python 调用 R120 的示例：

```python
from pathlib import Path
import torch
from python.rl.gui_player import make_player, reply

torch.set_num_threads(3)
player = make_player(Path("artifacts/tensor/gui/r120.pt"), side=5)
first = reply(player, [])
second = reply(player, [first])
print(first, second)
```

`reply` 接收从空盘开始的全部动作编号，返回下一手编号。棋盘点从 0 开始，R240 的停着为 54，R120 为 150。切换到 R240 时同时更换权重文件与 `side=3`。

## 对弈和复盘

使用 CMake 3.21 以上、C++20 编译器、Ninja 和 Qt 6 Widgets。在与 Qt 匹配的编译环境中运行，将路径换成本机的 Qt 安装目录。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="<Qt6-root>"
cmake --build build --target trilibgo_app
```

启动 `build/trilibgo_app`（Windows 为 `build/trilibgo_app.exe`）。程序从可执行文件的上一级查找 `.conda/trilibgo-rl` 和权重，请将可执行文件留在一级构建目录。顶部菜单可选择执黑或执白。前八手禁停，禁自杀，单劫，双停按盘面面积计分。模型搜索不加根噪声。

选择 **Load Replay** 并打开 `records/r120_vs_human_white.jsonl`。R120 执黑，人类执白，黑贴白 4.5 目，233 手双停，白胜 62.5 目。可从第 106 手后看右下的连续劫争，再从第 168 手后看左上的对杀。人类对局中使用过悔棋，棋谱只含最终主线，不含被撤销的变化或搜索树。该局仅供复盘，不能据此估算人机胜率。
