"""Build one self-contained notebook from the local R121–240 results archive."""

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from python.tools.package_tensor_colab import standalone


def compact_teacher(archive):
    buf = BytesIO()
    with ZipFile(archive) as source, ZipFile(buf, "w", ZIP_DEFLATED) as target:
        info = json.loads(source.read("settings.json"))
        if (info["side"], info["iterations"], info["model"]["architecture"]) != (3, 240, "honeycomb"):
            raise ValueError("Provide the side-three R121–240 result archive")
        fields = ("side", "iterations", "model", "liberty_planes")
        target.writestr("settings.json", json.dumps({k: info[k] for k in fields}))
        target.writestr("model_240.pt", source.read("model_240.pt"))
        meta = {r["iteration"]: r for r in map(json.loads, source.read("metrics.jsonl").splitlines())}
        rows = []
        for i in range(121, 241):
            rows.append(json.dumps({k: meta[i][k] for k in ("iteration", "komi", "next_komi")}))
            target.writestr(f"actions_{i}.pt", source.read(f"actions_{i}.pt"))
        target.writestr("metrics.jsonl", "\n".join(rows))
    return buf.getvalue()


def build_distill(root, archive):
    notebook, sources, add = standalone(root)
    add("intro", """
# 三气围棋 · R240 → Small · 长版蒸馏与换色评测

选择 **A100、H100 或 G4** 后全部运行。已内嵌 R240 教师权重、120 轮棋谱和源码。无需上传旧存档、安装依赖或运行第二个 Notebook。若分配到其他 GPU，第一格会停止，请换运行时再试。

- 教师是冻结的边长 3 GNN。学生是从零初始化的边长 5 Small Transformer。只开放中央 54 个点，屏蔽外圈并压缩注意力。规则和贴目取自原始小盘棋谱。
- 默认用三个方向的缺邻标记区分盘外和空点。扩盘时按边长 5 重算。取消 boundary_features 可在相同随机种子下单独跑纯掩码对照。
- 从 R121–236 的 116 轮棋谱中抽取 2,097,152 个有效局面样本，每遍重新洗牌并做随机对称变换。R237–240 单独抽取 65,536 个验证样本。不同棋局可能走出相同局面。
- 使用教师的合法动作分布、价值和归属，优化 KL + 0.5 × 价值 MSE + 0.5 × 归属 MSE。第 0 遍为随机初始化。默认最多训练 8 遍，共 32,768 步。按验证集综合损失选择权重，连续两遍未改善则提前评测。每 512 步更新一次时间估计。
- 评测在边长 3 使用 R240 的末轮贴目和 128 组四手开局，换色各下一盘。直接选点与每手 64 次模拟分别评测，共 512 盘。三次重复单独记录，沿用原有判定规则。
- 结果包中的 student.pt 是可直接加载到**无掩码边长 5** 模型的初始化权重。本次不进行大盘自弈。更换运行时前请确认 ZIP 已下载。
""", True)
    add("settings", """
#@title 1 · 检查 GPU 和训练量
import base64, json, shutil, subprocess, sys, tempfile
from pathlib import Path
from google.colab import files
import torch
save_to_drive = False #@param {type:"boolean"}
boundary_features = True #@param {type:"boolean"}
samples = 2097152 #@param [524288, 1048576, 2097152] {type:"raw"}
epochs = 8 #@param [1, 2, 4, 6, 8, 12, 16] {type:"raw"}
batch_size = 512 #@param [256, 512, 1024] {type:"raw"}
games = 256 #@param [64, 128, 256, 512] {type:"raw"}
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
if not any(k in gpu.upper() for k in ("A100", "H100", "RTX PRO 6000 BLACKWELL")):
    raise RuntimeError(f"分配到 {gpu}，请重新连接 A100、H100 或 G4。")
work = Path(tempfile.mkdtemp(prefix="distill_r240_", dir="/content"))
if save_to_drive:
    from google.colab import drive
    drive.mount("/content/drive")
    backup = Path("/content/drive/MyDrive/TriLibGo") / work.name
    backup.mkdir(parents=True, exist_ok=True)
print(gpu, work, f"{samples * epochs:,} 次样本展示，每种评测 {games} 盘")
def write_source(name, content):
    p = work / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf8")
""")
    notebook["cells"].extend(sources)
    code = (root / "python/rl/tensor_distill.py").read_text(encoding="utf8")
    add("engine", "#@title 2.4 · 写入蒸馏与评测代码\nwrite_source('python/rl/tensor_distill.py', " + repr(code) + ")")
    payload = base64.b64encode(compact_teacher(archive)).decode()
    lines = "\n".join(payload[i:i+120] for i in range(0, len(payload), 120))
    add("data", f'''#@title 2.5 · 还原 R240 教师与棋谱
archive = work / "teacher.zip"
archive.write_bytes(base64.b64decode("""{lines}"""))
''')
    for cell in notebook["cells"][-2:]:
        cell["metadata"]["cellView"] = "form"
    add("train", """
#@title 3 · 蒸馏、验证和评测
output = Path(tempfile.mkdtemp(prefix="result_", dir=work))
print("结果目录", output)
cmd = [sys.executable, "-X", "utf8", "-u", "-m", "python.rl.tensor_distill", "--archive", str(archive),
       "--output", str(output), "--samples", str(samples), "--epochs", str(epochs),
       "--batch-size", str(batch_size), "--games", str(games),
       "--boundary-features" if boundary_features else "--no-boundary-features"]
with subprocess.Popen(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, encoding="utf8", errors="replace") as proc:
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
    except BaseException:
        proc.terminate()
        raise
    if proc.wait():
        raise RuntimeError("进程退出，可执行第 4 格保存已生成的结果。")
for label, row in json.loads((output / "matches.json").read_text()).items():
    print(label, "学生执黑", row["as_black"], "学生执白", row["as_white"])
""")
    add("download", """
#@title 4 · 打包与下载（可以单独重跑）
if not (output / "timing.json").exists():
    print("训练或评测未完整结束，打包已有结果。")
result = shutil.make_archive(str(work / f"TriLibGo_distill_R240_{output.name}"), "zip", output)
print("若未自动下载，请在左侧文件面板手动保存", result, f"{Path(result).stat().st_size / 2**20:.1f} MiB")
if save_to_drive:
    print("Drive 副本", shutil.copy2(result, backup))
files.download(result)
""")
    return notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    path = root / "artifacts/colab/TriLibGo_Distill_R240_Long.ipynb"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(build_distill(root, args.archive), ensure_ascii=False, indent=1), encoding="utf8")
    print(path)
