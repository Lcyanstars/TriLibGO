"""Package the best student and a frozen cold-start R20 control for side-five self-play."""

import argparse
import ast
import base64
from io import BytesIO
import json
import lzma
from pathlib import Path
from zipfile import ZipFile

import torch

from python.tools.package_tensor_colab import build_side5


def payloads(student, control):
    buf = BytesIO()
    with ZipFile(student) as src, ZipFile(buf, "w") as dst:
        settings = json.loads(src.read("settings.json"))
        cfg = settings["model"]
        if (cfg["architecture"], cfg["board_side"], cfg["channels"], cfg["residual_blocks"]) != (
                "transformer", 5, 256, 3) or settings["teacher_round"] != 240:
            raise ValueError("Expected a side-five Small student distilled from R240")
        for key in ("settings.json", "best.json", "student.pt"):
            dst.writestr(key, src.read(key))
    with ZipFile(control) as src:
        baseline = json.loads(src.read("settings.json"))
        other = baseline["model"]
        if (not baseline.get("baseline") or baseline.get("distillation") or baseline["iterations"] != 20
                or any(cfg[k] != other[k] for k in ("architecture", "board_side", "channels", "residual_blocks"))):
            raise ValueError("Expected the original side-five Small R20 control")
        state = torch.load(BytesIO(src.read("model_20.pt")), map_location="cpu", weights_only=True)
    # Only the control is inference-only. Keep the student at full learning precision.
    cold = BytesIO()
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in state.items()}, cold)
    return buf.getvalue(), cold.getvalue()


def build_transfer(root, student, control):
    notebook = build_side5(root)
    cells = {c["id"]: c for c in notebook["cells"]}

    def edit(key, old, new):
        source = "".join(cells[key]["source"])
        if source.count(old) != 1:
            raise ValueError(f"Cannot patch {key}: {old}")
        cells[key]["source"] = source.replace(old, new).splitlines(keepends=True)

    intro = "".join(cells["intro"]["source"])
    edit("intro", intro[:intro.index("Small 使用")], """# 三气围棋 · 蒸馏后边长 5 自弈 · R1–20

选择 A100、H100 或 G4，点「全部运行」。已内嵌蒸馏学生和从零训练的 R20 对照。默认使用学生的最佳权重，开放全部 150 个点，按大盘重算邻居、气和合法着。新建优化器与回放池，前五轮预热，峰值学习率 0.00015。

每轮在固定 5.5 目下检查空盘黑方价值和 256 个随机八手局面的停着偏好。训练结束后，按末轮的贴目和相同的 64 组四手开局做三组换色对战。每组分别测直接选点与等预算搜索。
1. 本段末轮对本段起点（默认 R0 蒸馏学生）。
2. 本段末轮对从零训练的 R20。
3. R0 对从零训练的 R20（仅初次训练时）。

上传本实验的滚动 ZIP 或完整结果包可续训。续训时以恢复轮作为本段起点。先确认 ZIP 已保存，再断开运行时。

""")
    edit("intro", "切换 GNN 时请把 fusion 设为 off。", "")
    edit("intro", "此前的测速只用了随机权重，本次逐轮统计完整自弈。", "")
    edit("settings", 'preset = "small" #@param ["base", "small", "large", "gnn"]', 'preset = "small"')
    edit("settings", 'resume = "从零训练" #@param ["从零训练"', 'resume = "蒸馏权重" #@param ["蒸馏权重"')
    edit("settings", "从零训练至少两轮", "首段至少两轮")
    edit("settings", "work = Path(tempfile.mkdtemp", """gpu = torch.cuda.get_device_name(0)
if not any(k in gpu.upper() for k in ("A100", "H100", "RTX PRO 6000 BLACKWELL")):
    raise RuntimeError(f"分配到 {gpu}，请换 A100、H100 或 G4 后再运行。")
work = Path(tempfile.mkdtemp""")
    edit("settings", 'offset = cfg["iterations"]', '''if not cfg.get("distillation"):
            raise ValueError("请使用蒸馏后自弈结果包续训。")
        offset = cfg["iterations"]''')
    # Split literals to stay under notebook cell and editor line limits.
    blobs = payloads(student, control)
    sources = ["#@title 2.4 · 还原学生与对照权重", "import base64, lzma"]
    for name, data in zip(("student.zip", "cold_20.pt"), blobs):
        encoded = base64.b85encode(lzma.compress(data, preset=3)).decode("ascii")
        sources.append(f"(work / {name!r}).write_bytes(lzma.decompress(base64.b85decode(")
        sources.extend(repr(encoded[i:i+4096]) for i in range(0, len(encoded), 4096))
        sources.append(")))")
    code = "\n".join(sources)
    notebook["cells"].insert(-2, dict(id="weights", metadata={"cellView": "form"}, cell_type="code",
                                      execution_count=None, outputs=[], source=code.splitlines(keepends=True)))
    edit("train", 'sys.executable, "-u"', 'sys.executable, "-X", "utf8", "-u"')
    edit("train", "if not cuda_graph:", """else:
    cmd.extend(["--distill-from", str(work / "student.zip")])
cmd.extend(["--control-r20", str(work / "cold_20.pt")])
if not cuda_graph:""")
    edit("train", '            mid, board =', '''            probe = m["opening_after"]
            print(f"固定贴目 5.5  空盘黑方价值 {probe['empty_value']:+.3f}  第九手首选停着 {probe['top1_pass']}/256")
            mid, board =''')
    train = "".join(cells["train"]["source"])
    edit("train", train[train.index("for label, r in json.loads"):train.index('print(f"训练与评测')], '''for suffix, title in [("", "末轮对本段起点"), ("_cold", "末轮对原 R20"), ("_initial_cold", "蒸馏起点对原 R20")]:
    if previous and suffix == "_initial_cold":
        continue
    for label, r in json.loads((output / f"matches{suffix}.json").read_text()).items():
        print(title, label, f"胜 {r['wins']} 负 {r['losses']} 未定 {r['unresolved']} "
              f"三次重复 {r['threefold_games']} 12 手内结束 {r['ended_by_12']} "
              f"已判执黑胜率 {pct(r['as_black']['win_rate'])} 执白胜率 {pct(r['as_white']['win_rate'])}")
''')
    edit("download", "TriLibGo_tensor_s5_", "TriLibGo_transfer_s5_")
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    return notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    target = root / "artifacts/colab/TriLibGo_Side5_Transfer_R20.ipynb"
    target.parent.mkdir(exist_ok=True, parents=True)
    notebook = build_transfer(root, args.student, args.control)
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf8")
    print(target, target.stat().st_size)
