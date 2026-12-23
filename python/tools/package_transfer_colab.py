"""Package the first 20 rounds or continue the trained student to R120."""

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


PROBE_LOG = '''            probe = m["opening_after"]
            print(f"固定贴目 5.5  空盘黑方价值 {probe['empty_value']:+.3f}  第九手首选停着 {probe['top1_pass']}/256")
            mid, board ='''


def transfer_template(root):
    notebook = build_side5(root)
    cells = {c["id"]: c for c in notebook["cells"]}

    def edit(key, old, new):
        source = "".join(cells[key]["source"])
        if source.count(old) != 1:
            raise ValueError(f"Cannot patch {key}: {old}")
        cells[key]["source"] = source.replace(old, new).splitlines(keepends=True)

    edit("intro", "切换 GNN 时请把 fusion 设为 off。", "")
    edit("intro", "此前的测速只用了随机权重，本次逐轮统计完整自弈。", "")
    edit("settings", 'preset = "small" #@param ["base", "small", "large", "gnn"]', 'preset = "small"')
    edit("settings", "work = Path(tempfile.mkdtemp", """gpu = torch.cuda.get_device_name(0)
if not any(k in gpu.upper() for k in ("A100", "H100", "RTX PRO 6000 BLACKWELL")):
    raise RuntimeError(f"分配到 {gpu}，请换 A100、H100 或 G4 后再运行。")
work = Path(tempfile.mkdtemp""")
    edit("settings", 'offset = cfg["iterations"]', '''if not cfg.get("distillation"):
            raise ValueError("请使用蒸馏后自弈结果包续训。")
        offset = cfg["iterations"]''')
    edit("train", 'sys.executable, "-u"', 'sys.executable, "-X", "utf8", "-u"')
    edit("download", "TriLibGo_tensor_s5_", "TriLibGo_transfer_s5_")
    return notebook, edit


def checked(notebook):
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    return notebook


def build_transfer(root, student, control):
    notebook, edit = transfer_template(root)
    cells = {c["id"]: c for c in notebook["cells"]}
    intro = "".join(cells["intro"]["source"])
    edit("intro", intro[:intro.index("Small 使用")], """# 三气围棋 · 蒸馏后边长 5 自弈 · R1–20

选择 A100、H100 或 G4，点「全部运行」。已内嵌蒸馏学生和从零训练的 R20 对照。默认使用学生的最佳权重，开放全部 150 个点，按大盘重算邻居、气和合法着。新建优化器与回放池，前五轮预热，峰值学习率 0.00015。

每轮在固定 5.5 目下检查空盘黑方价值和 256 个随机八手局面的停着偏好。训练结束后，按末轮的贴目和相同的 64 组四手开局做三组换色对战。每组分别测直接选点与等预算搜索。
1. 本段末轮对本段起点（默认 R0 蒸馏学生）。
2. 本段末轮对从零训练的 R20。
3. R0 对从零训练的 R20（仅初次训练时）。

上传本实验的滚动 ZIP 或完整结果包可续训。续训时以恢复轮作为本段起点。先确认 ZIP 已保存，再断开运行时。

""")
    edit("settings", 'resume = "从零训练" #@param ["从零训练"', 'resume = "蒸馏权重" #@param ["蒸馏权重"')
    edit("settings", "从零训练至少两轮", "首段至少两轮")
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
    edit("train", "if not cuda_graph:", """else:
    cmd.extend(["--distill-from", str(work / "student.zip")])
cmd.extend(["--control-r20", str(work / "cold_20.pt")])
if not cuda_graph:""")
    edit("train", '            mid, board =', PROBE_LOG)
    train = "".join(cells["train"]["source"])
    edit("train", train[train.index("for label, r in json.loads"):train.index('print(f"训练与评测')], '''for suffix, title in [("", "末轮对本段起点"), ("_cold", "末轮对原 R20"), ("_initial_cold", "蒸馏起点对原 R20")]:
    if previous and suffix == "_initial_cold":
        continue
    for label, r in json.loads((output / f"matches{suffix}.json").read_text()).items():
        print(title, label, f"胜 {r['wins']} 负 {r['losses']} 未定 {r['unresolved']} "
              f"三次重复 {r['threefold_games']} 12 手内结束 {r['ended_by_12']} "
              f"已判执黑胜率 {pct(r['as_black']['win_rate'])} 执白胜率 {pct(r['as_white']['win_rate'])}")
''')
    return checked(notebook)


def resume_payload(archive):
    """Copy just the state required by tensor_train.load_baseline, without rounding moments."""
    buf = BytesIO()
    with ZipFile(archive) as src, ZipFile(buf, "w") as dst:
        cfg = json.loads(src.read("settings.json"))
        last = json.loads(src.read("metrics.jsonl").splitlines()[-1])
        model = cfg["model"]
        if not (cfg.get("baseline") and cfg["iterations"] == last["iteration"] == 20
                and (cfg.get("distillation") or {}).get("teacher_round") == 240
                and cfg["curriculum_rounds"] == 360 and model.get("boundary_features")
                and (model["architecture"], model["board_side"], model["channels"],
                     model["residual_blocks"]) == ("transformer", 5, 256, 3)):
            raise ValueError("Expected a completed R20 Small transfer run from the R240 student")
        for name in ("settings.json", "metrics.jsonl", "model_20.pt", "optimizer_20.pt"):
            if name not in src.namelist():
                raise ValueError(f"Incomplete transfer archive: missing {name}")
            dst.writestr(name, src.read(name))
    return buf.getvalue(), last["next_komi"]


def build_continuation(root, archive):
    data, komi = resume_payload(archive)
    notebook, edit = transfer_template(root)
    cells = {c["id"]: c for c in notebook["cells"]}
    intro = "".join(cells["intro"]["source"])
    edit("intro", intro[:intro.index("Small 使用")], """# 三气围棋 · 边长 5 · 迁移自弈 R21–120

选 G4、A100 或 H100，点「全部运行」。已内嵌迁移 R20 的完整精度权重和 AdamW 状态。默认接着下 100 轮，共 12,800 盘。G4 估计约一小时，建议在第一格勾选 save_to_drive，以便运行时被回收后从最近存档恢复。

末轮在实际贴目下对战固定的迁移 R20。使用新种子 73120，默认 64 组四手开局，各换色两盘，分别按裸策略和每手 128 次模拟评测。另测随机和贪心对手。每轮保留固定 5.5 目的空盘价值和第九手停着探针。

中断后把第一格 resume 改为「上传 ZIP」或「指定 ZIP 路径」，选本次生成的 latest.zip。恢复时沿用存档的下一轮贴目，重新积累回放池，仍以迁移 R20 为对手。分段运行请分别保存各段结果。

""")
    edit("intro", "初始黑贴白 5.5 目", f"R21 黑贴白 {komi:g} 目")
    edit("intro", "续训时以恢复轮为评测对手。", "")
    edit("settings", 'resume = "从零训练" #@param ["从零训练"', 'resume = "内嵌 R20" #@param ["内嵌 R20"')
    edit("settings", "stop_round = 20 ", "stop_round = 120 ")
    edit("settings", "previous, offset = None, 0", "previous, offset = None, 20")
    edit("settings", "        expected = (blocks, channels)", '''        last = json.loads(z.read("metrics.jsonl").splitlines()[-1])
        if (offset <= 20 or last["iteration"] != offset or not cfg["model"].get("boundary_features")
                or cfg["distillation"].get("teacher_round") != 240
                or f"optimizer_{offset}.pt" not in z.namelist() or f"model_{offset}.pt" not in z.namelist()):
            raise ValueError("请使用本次续训产生的完整存档。若从第 20 轮开始，请选内嵌 R20。")
        expected = (blocks, channels)''')
    edit("settings", "if stop_round <= offset or (offset == 0 and stop_round < 2):", "if stop_round <= offset:")
    edit("settings", "，从零训练至少两轮", "")
    # Keep each code cell small enough for the Colab editor. Re-running is idempotent.
    blob = lzma.compress(data, preset=3)
    chunks = [blob[i:i+1_500_000] for i in range(0, len(blob), 1_500_000)]
    for i, chunk in enumerate(chunks):
        encoded = base64.b85encode(chunk).decode("ascii")
        lines = [f"#@title 2.4 · 还原 R20 存档 {i+1}/{len(chunks)}", "import base64, lzma"]
        if not i:
            lines.append("parts = {}")
        lines.append(f"parts[{i}] = base64.b85decode(")
        lines.extend(repr(encoded[j:j+4096]) for j in range(0, len(encoded), 4096))
        lines.append(")")
        if i == len(chunks) - 1:
            lines.extend(['anchor = work / "transfer_r20.zip"',
                          f"anchor.write_bytes(lzma.decompress(b''.join(parts[j] for j in range({len(chunks)}))))",
                          'if previous is None:', '    previous = anchor',
                          'print("已还原迁移 R20。续训起点", offset, "目标轮次", stop_round)'])
        notebook["cells"].insert(-2, dict(id=f"anchor-{i}", metadata={"cellView": "form"}, cell_type="code",
                                          execution_count=None, outputs=[], source=("\n".join(lines)+"\n").splitlines(True)))
    edit("train", 'if previous:\n    cmd.extend(["--continue-from", str(previous)])', '''cmd.extend(["--continue-from", str(previous), "--match-seed", "73120"])
if offset > 20:
    cmd.extend(["--match-from", str(anchor)])''')
    edit("train", '            mid, board =', PROBE_LOG)
    edit("train", '          f"执黑胜率', '''          f"三次重复 {r['threefold_games']} 盘，12 手内结束 {r['ended_by_12']} 盘，保守下界 {pct(r['paired_lower_95'])}，"
          f"执黑胜率''')
    return checked(notebook)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("control", type=Path, nargs="?")
    parser.add_argument("--continue-to-120", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.continue_to_120 == bool(args.control):
        parser.error("Provide a student and cold control, or a transfer R20 archive with --continue-to-120")
    end = 120 if args.continue_to_120 else 20
    target = root / f"artifacts/colab/TriLibGo_Side5_Transfer_R{end}.ipynb"
    target.parent.mkdir(exist_ok=True, parents=True)
    notebook = (build_continuation(root, args.archive) if args.continue_to_120 else
                build_transfer(root, args.archive, args.control))
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf8")
    print(target, target.stat().st_size)
