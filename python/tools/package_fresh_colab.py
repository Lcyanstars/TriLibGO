"""Build the fresh R240 distillation + side-five R1-120 Colab notebook."""

import argparse
import ast
import json
from pathlib import Path

from python.tools.package_distill_colab import build_distill


INTRO = """
# 三气围棋 · 从 R240 重新蒸馏，再自弈 120 轮

选 **A100、H100 或 G4**，点「全部运行」。内嵌边长 3 教师、棋谱和源码。默认从随机 Small 学生开始，无需旧学生或大盘存档。

1. R121–236 取 2,097,152 个训练局面，R237–240 另取 65,536 个验证样本。只开放中央 54 点并标记三个方向的盘外邻居，最多 8 遍，保留验证最优学生，做小盘换色评测。
2. 开放 150 点，重置优化器。每轮 128 盘，每手 128 次模拟，16 个根候选。使用 BCE、75% 均匀与 25% 搜索差异加权回放、慢调贴目。每 40 轮减少一次随机开局比例。FP16 搜索，FP32 更新。
   启动和恢复时从 11 步开始更新，回放池满 16 轮后每轮 178 步。单手采样权重最多为均匀采样的 4 倍。
3. R120 对本次 R20，固定末轮实际贴目，64 组四手开局换色，分别测裸策略和搜索。正常结束自动下载结果，包含本段棋谱和指标。

**防断线**　建议勾选 save_to_drive。蒸馏完成保存 student.zip，自弈每 10 轮更新 latest.zip，路径打印在下方。默认仅写运行时本地。断线后填入学生、滚动断点或中断下载的结果 ZIP 路径（Drive 路径须勾选挂载）。同一运行时单独重跑第 4 格会读取本次最新断点。重跑第 1 格会新建目录，路径留空时重新蒸馏。滚动恢复保留优化器、贴目历史和已生成的 R20 对手，重建回放池。选择 R120 存档时只补跑评测。首次断点前中断可从学生重新开始自弈。
"""

SETTINGS = '''
#@title 1 · 检查设备和存档
import base64, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from google.colab import files
import torch

save_to_drive = False #@param {type:"boolean"}
resume_path = "" #@param {type:"string"}
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
if not any(k in gpu.upper() for k in ("A100", "H100", "RTX PRO 6000 BLACKWELL")):
    raise RuntimeError(f"分配到 {gpu}，请换 A100、H100 或 G4。")
work = Path(tempfile.mkdtemp(prefix="fresh120_", dir="/content"))
backup = work
if save_to_drive:
    from google.colab import drive
    drive.mount("/content/drive")
    backup = Path("/content/drive/MyDrive/TriLibGo") / work.name
    backup.mkdir(parents=True, exist_ok=True)
def write_source(name, content):
    p = work / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf8")

def read_checkpoint(path):
    with ZipFile(path) as z:
        cfg = json.loads(z.read("settings.json"))
        if ((cfg.get("distillation") or {}).get("teacher_round") != 240 or not cfg.get("stable_komi")
                or (cfg.get("match_round"), cfg.get("curriculum_rounds"), cfg.get("value_objective"),
                    cfg.get("surprise_fraction")) != (20, 120, "bce", .25)):
            raise ValueError("请选择本次实验的训练断点。")
        step = cfg["iterations"]
        needed = {"metrics.jsonl", f"model_{step}.pt"}
        if step >= 20:
            needed.add("model_20.pt")
        if step < 120:
            needed.add(f"optimizer_{step}.pt")
        if not 0 < step <= 120 or not needed.issubset(z.namelist()):
            raise ValueError(f"R{step} 断点缺少训练或评测所需的文件。")
        rows = z.read("metrics.jsonl").splitlines()
        if not rows or json.loads(rows[-1])["iteration"] != step:
            raise ValueError("断点轮数与训练指标不符。")
        return step

def resume_source(path, work):
    source = Path(path.strip()).expanduser().resolve(strict=True)
    with ZipFile(source) as z:
        # An interrupted download has the planned end round outside and the real checkpoint inside.
        nested = None
        if "latest.zip" in z.namelist() and "model_120.pt" not in z.namelist():
            nested = "latest.zip"
        elif "student.zip" in z.namelist() and "model_120.pt" not in z.namelist():
            nested = "student.zip"
        if nested:
            with z.open(nested) as src, tempfile.NamedTemporaryFile(dir=work, suffix=".zip", delete=False) as dst:
                shutil.copyfileobj(src, dst)
                source = Path(dst.name)
    with ZipFile(source) as z:
        if "student.pt" in z.namelist() and json.loads(z.read("settings.json")).get("teacher_round") == 240:
            return source, 0
    return source, read_checkpoint(source)

student = backup / "student.zip"
checkpoint = backup / "latest.zip"
previous, offset = None, 0
if resume_path.strip():
    source, offset = resume_source(resume_path, work)
    if offset:
        previous = source
    else:
        student = source
print(gpu, "运行目录", work, "存档目录", backup, "仅补跑评测" if offset == 120 else f"自弈起始轮 {offset+1}")
print("学生", student, "滚动存档", checkpoint)
'''

DISTILL = '''
#@title 3 · 冻结 R240 教师，蒸馏新学生并评测
if not previous and not student.exists():
    distill = Path(tempfile.mkdtemp(prefix="student_", dir=work))
    command = [sys.executable, "-X", "utf8", "-u", "-m", "python.rl.tensor_distill",
               "--archive", str(archive), "--output", str(distill), "--samples", "2097152",
               "--validation", "65536", "--epochs", "8", "--batch-size", "512",
               "--boundary-features", "--games", "256", "--simulations", "64"]
    run_logged(command, work / "distill.log")
    result = shutil.make_archive(str(work / "distilled"), "zip", distill)
    shutil.copy2(result, student)
    print("已保存", student)
if not previous:
    with ZipFile(student) as z:
        print("最佳学生", json.loads(z.read("best.json")))
else:
    print("从本次实验的自弈存档恢复", previous)
'''

RUNNER = '''
def run_logged(command, log, report=None):
    with log.open("w", encoding="utf8") as stream, subprocess.Popen(
            command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf8", errors="replace") as proc:
        try:
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                if report and line.startswith('{"iteration"'):
                    report(json.loads(line))
                else:
                    print(line, end="", flush=True)
        except BaseException:
            proc.terminate()
            raise
        if proc.wait():
            raise RuntimeError(f"进程异常退出，日志位于 {log}。已有训练文件可执行下载格保存。")
'''

TRAIN = '''
#@title 4 · 边长 5 自弈至 R120，评测本次 R20
def pct(x):
    return "—" if x is None else f"{x:.1%}"

def report(row):
    i = row["iteration"]
    mid, stats = row["fresh"]["middle"], row["learner"]
    colors = "  ".join(f"{label} {r['games']} 盘 黑 {pct(r['black_win_rate'])} 白 {pct(r['white_win_rate'])}"
                       for key, label in (("normal", "正常"), ("explore", "探索"), ("random", "随机"))
                       for r in [row["opening_colors"][key]])
    print(f"R{i}/120  贴目 {row['komi']} → {row['next_komi']}  {colors}  未定 {row['unresolved_caps']}")
    print(f"回放 {row['replay_rounds']}/16  更新 {row['update_steps']} 步  "
          f"本轮最大采样权重 {row['sampling_weight_max']:.2f} 倍  "
          f"有效样本量 {row['sampling_ess']:.0f}/{row['training_moves']}")
    print(f"损失 {row['loss']:.3f}  扣熵 {row['loss_minus_entropy']:.3f}  策略 KL {row['policy_kl']:.3f}  "
          f"胜负 BCE {stats['value_loss']}  MSE {row['value_mse']}  梯度范数 {stats['grad_norm_mean']:.2f}")
    print(f"中盘采样占比 {pct(row['middle_sampling_fraction'])}  首选一致 {pct(mid['top1_agreement'])}  "
          f"胜负正确 {pct(mid['value_accuracy'])}  高置信错判 {mid['confident_errors']}/{mid['decisive']}  "
          f"固定 5.5 空盘黑方价值 {row['opening_after']['empty_value']:+.3f}")
    review = (row.get("komi_history") or {}).get("reviewed")
    if review:
        print("十轮贴目检查", review)
    print(f"{row['positions_per_second']:.1f} 手/秒  自弈 {row['selfplay_seconds']:.1f}s  "
          f"更新 {row['training_seconds']:.1f}s  峰值分配/预留 {row['peak_allocated_mb']:.0f}/"
          f"{row.get('peak_reserved_mb', 0):.0f} MiB  省推理 {pct(row['reuse']['saved_fraction'])}  "
          f"剩余约 {(time.monotonic()-started)/(i-offset)*(120-i)/3600:.2f} 小时（不含评测）", flush=True)

# Read this run's checkpoint on every invocation, including a retry of this cell alone.
if checkpoint.exists():
    latest = read_checkpoint(checkpoint)
    if latest > offset:
        previous, offset = checkpoint, latest
        print(f"自动恢复本次 R{offset} 断点")
if offset == 120:
    print("训练已完成，仅补跑 R120 对 R20 和基准评测。")
output = Path(tempfile.mkdtemp(prefix="selfplay_", dir=work))
cmd = [sys.executable, "-X", "utf8", "-u", "-m", "python.rl.tensor_train",
       "--baseline", "--device", "cuda", "--side", "5", "--architecture", "transformer",
       "--blocks", "3", "--channels", "256", "--batch-size", "256", "--games", "128",
       "--simulations", "128", "--root-candidates", "16", "--steps", "178", "--window", "16", "--replay-warmup",
       "--search-backend", "triton", "--verify-search", "--fp16-search", "--fusion", "all", "--reuse", "both",
       "--value-objective", "bce", "--surprise-fraction", "0.25", "--komi", "5.5", "--auto-komi", "--stable-komi",
       "--curriculum-rounds", "120", "--iterations", str(120-offset), "--match-round", "20",
       "--match-seed", "73120", "--output", str(output)]
if offset == 120:
    cmd.append("--evaluate-only")
else:
    cmd.extend(["--checkpoint", str(checkpoint)])
if previous:
    cmd.extend(["--continue-from", str(previous)])
else:
    cmd.extend(["--distill-from", str(student)])
started = time.monotonic()
print("结果目录", output, "每十轮保存", checkpoint)
run_logged(cmd, output / "training.log", report)
for label, r in json.loads((output / "matches.json").read_text()).items():
    print("R120 对 R20", label, "胜/负/未定", r["wins"], r["losses"], r["unresolved"],
          "三次重复", r["threefold_games"], "执黑", pct(r["as_black"]["win_rate"]),
          "执白", pct(r["as_white"]["win_rate"]))
'''

DOWNLOAD = '''
#@title 5 · 保存结果（中断时也可以单独运行）
if "output" in globals() and (output / "settings.json").exists():
    result = work / f"TriLibGo_{work.name}_{output.name}.zip"
    saved = checkpoint if checkpoint.exists() else previous
    with ZipFile(result, "w", compression=ZIP_DEFLATED) as z:
        for path in sorted(output.iterdir()):
            if path.is_file() and path.name not in ("student.zip", "latest.zip"):
                z.write(path, path.name)
        if student.exists():
            z.write(student, "student.zip")
        if saved and not (output / "model_120.pt").exists():
            z.write(saved, "latest.zip")
    if save_to_drive:
        print("Drive 副本", shutil.copy2(result, backup))
else:
    result = student if student.exists() else previous
if not result:
    raise RuntimeError("尚未生成学生或训练断点，请检查日志。")
print("下载文件", result, "若自动下载失败，请使用文件面板。")
files.download(str(result))
'''


def build_fresh(root, archive):
    nb = build_distill(root, archive)
    cells = {c["id"]: c for c in nb["cells"]}
    for key, source in (("intro", INTRO), ("settings", SETTINGS + RUNNER),
                        ("train", DISTILL), ("download", DOWNLOAD)):
        cells[key]["source"] = source.strip().splitlines(keepends=True)
    nb["cells"].insert(-1, dict(id="selfplay", cell_type="code", metadata={}, outputs=[],
                                 execution_count=None, source=TRAIN.strip().splitlines(keepends=True)))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    return nb


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    path = root / "artifacts/colab/TriLibGo_Fresh_R240_S5_R120.ipynb"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(build_fresh(root, args.archive), ensure_ascii=False, indent=1), encoding="utf8")
    print(path)
