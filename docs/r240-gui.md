# 与 R240 对弈

从仓库中的 [Qt 程序](../build-app-mingw-release/trilibgo_app.exe) 启动，安装权重后默认玩家执黑。顶部的 **Play White vs R240** 切换到玩家执白，**Local game** 恢复双人模式。切换模式会重开对局。用 **Save Replay** 保存，**Undo** 回到上次人工决策之前。

人机模式采用边长 3、黑贴白 11.5 目、禁自杀、开局前八手禁停、双方连续停手按盘面面积计分。没有训练时的 108 手上限。模型使用 CPU FP32，复用训练的张量规则和每手 64 次模拟的搜索，根节点不加随机噪声。

## 本地恢复

可执行文件位于仓库的一级构建目录。Qt 自动检测 `artifacts/tensor/gui/r240.pt`，并从仓库的 `.conda/trilibgo-rl` 环境启动常驻 Python 进程。权重和本地环境均不进 Git。换机器时在仓库根目录用 Python 提取本次训练包的权重即可。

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