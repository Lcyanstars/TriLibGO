"""Generate a fresh Colab experiment or a standalone continuation notebook."""
import argparse
import ast
import base64
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def compact_checkpoint(archive):
    """Embed only the final weights, optional optimizer and required metadata."""
    buf = BytesIO()
    with ZipFile(archive) as z, ZipFile(buf, "w", ZIP_DEFLATED) as out:
        cfg = json.loads(z.read("settings.json"))
        last = json.loads(z.read("metrics.jsonl").splitlines()[-1])
        step = int(last["iteration"])
        if not cfg.get("baseline") or cfg["iterations"] != step or step < 1:
            raise ValueError("Expected a completed tensor baseline ZIP")
        if cfg["side"] != 3 or cfg["blocks"] != 6:
            raise ValueError("This Colab preset expects the side-3, six-block baseline")
        keys = ("baseline", "iterations", "side", "blocks")
        out.writestr("settings.json", json.dumps({k: cfg[k] for k in keys}))
        out.writestr("metrics.jsonl", json.dumps(last))
        out.writestr(f"model_{step}.pt", z.read(f"model_{step}.pt"))
        name = f"optimizer_{step}.pt"
        restored = name in z.namelist()
        if restored:
            out.writestr(name, z.read(name))
    return step, float(last["next_komi"]), restored, base64.b64encode(buf.getvalue()).decode("ascii")


def build(root: Path, archive=None):
    cells = []
    offset = 0

    def add(name, text, markdown=False, form=False):
        cell = dict(id=name, metadata={}, source=text.strip().splitlines(keepends=True))
        if markdown:
            cell.update(cell_type="markdown")
        else:
            ast.parse(text)
            cell.update(cell_type="code", execution_count=None, outputs=[])
            if form:
                cell["metadata"]["cellView"] = "form"
        cells.append(cell)

    if archive:
        offset, komi, restored, payload = compact_checkpoint(archive)
        optimizer = "恢复 AdamW 状态" if restored else "旧存档未保存 AdamW 状态，本次重新初始化优化器"
        add("intro", f"""
# 三气围棋 · 从第 {offset} 轮续训

选择 GPU 运行时后点「全部运行」。已内嵌第 {offset} 轮模型，无需上传旧文件。默认追加 120 轮，每轮 256 盘，搜索时每手 64 次模拟。初始黑贴白 {komi:g} 目，训练中继续动态调整贴目。

{optimizer}。回放池从新棋谱逐轮重建，学习率用 5 轮升到 0.00015，再衰减到 0.00006。网络、输入、计分和循环规则保持不变。

训练结束后，新旧模型使用末轮最新贴目，按相同开局换色对战。结果包包含新棋谱、对战、每 5 轮的权重和末轮优化器状态。最后一个单元格自动下载。
""", True)
    else:
        add("intro", """
# 三气围棋 · 边长 3 自对弈训练基线

选择 GPU 后点「全部运行」。默认 baseline 模式跳过测速，从零训练 120 轮，每轮 256 盘，每手 64 次模拟，每盘上限 108 手。网络为 64 通道、6 个残差块，输入逐点气数。自对弈和评测用同一份 FP16 权重，参数更新用 FP32。每 5 轮保存一次模型。

训练时默认自动调整贴目，黑白胜率按已判定局统计。评测固定使用起始贴目，与随机、贪吃对手和本次训练的早期模型换色对战。主指标是带搜索模型对早期模型的同开局换色成绩，未定局不给胜分。训练结束自动下载模型、训练指标、棋谱和评测结果。parallel、compare、limit 是独立测速模式，只有测速模式使用 train_after_benchmark 开关。
""", True)
    add("openings", """
**混合开局** 默认每轮 128 盘前两手在合法落点中均匀随机，64 盘前四手的 Gumbel 噪声加倍，64 盘正常自博弈。随机组从第 3 手开始训练，增强探索组从第 5 手恢复正常噪声。只有正常组的成绩参与动态贴目。关闭 mixed_openings 可恢复全正常开局。该设置不影响测速和换色评测。
""", True)
    settings = '''
#@title 1 · 参数与设备
side = 3 #@param {type:"integer"}
games = 256 #@param [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536] {type:"raw"}
mode = "baseline" #@param ["baseline", "parallel", "compare", "limit"]
iterations = 120 #@param {type:"integer"}
simulations = 64 #@param [16, 32, 64] {type:"raw"}
komi = 2.5 #@param {type:"number"}
auto_komi = True #@param {type:"boolean"}
mixed_openings = True #@param {type:"boolean"}
train_after_benchmark = False #@param {type:"boolean"}
cuda_graph = True #@param {type:"boolean"}

import sys, json, shutil, tempfile, subprocess, time, statistics
from pathlib import Path
import torch
if not torch.cuda.is_available():
    raise RuntimeError("请切换到 GPU 运行时。")
assert side >= 2 and games >= 4 and games % 4 == 0 and iterations > 0
device = "cuda"
work = Path(tempfile.mkdtemp(prefix="honeycomb_", dir="/content"))
print(torch.cuda.get_device_name(0), torch.__version__)
print(f"边长 {side}，顶点 {6*side**2}，每盘上限 {12*side**2} 手。")
def write_source(name, content):
    p = work / name
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(content, encoding="utf-8")
'''
    if archive:
        settings = settings.replace('komi = 2.5 #@param {type:"number"}', f'komi = {komi!r}')
        settings = settings.replace('mode = "baseline" #@param ["baseline", "parallel", "compare", "limit"]',
                                    'mode = "baseline"')
    add("settings", settings)
    paths = ["python/__init__.py"] + ["python/rl/" + name + ".py" for name in
                                     ("__init__", "config", "topology", "model", "tensor_game",
                                      "tensor_search", "tensor_kernels", "tensor_match", "tensor_train")]
    for i, names in enumerate((paths[:4], paths[4:6], paths[6:])):
        source = [f"#@title 2.{i+1} · 写入源码（可展开查看）"]
        for name in names:
            code = (root / name).read_text(encoding="utf-8")
            assert "'''" not in code
            source.append(f"write_source({name!r}, r'''{code}''')")
        add(f"source-{i}", "\n".join(source), form=True)
    if archive:
        encoded = "\n".join(payload[i:i+100] for i in range(0, len(payload), 100))
        add("checkpoint", f'''
#@title 2.4 · 恢复第 {offset} 轮存档
import base64
(work / "previous.zip").write_bytes(base64.b64decode("""
{encoded}
"""))
print("已准备第 {offset} 轮权重。")
''', form=True)
    add("benchmark", f'''
#@title 3 · 设置训练任务或运行测速
start_round = {offset}
seed = 37 + start_round
''' + r'''
def train_steps(count):
    return max(8, round(count * 6 * side**2 / 108))

def rate_text(rate):
    return "暂无判定" if rate is None else f"{rate:.1%}"

def experiment(folder, count, rounds, horizon=None, graph=True, backend="torch", half=True,
               verify=False, throughput=False, baseline=False):
    cmd = [sys.executable, "-u", "-m", "python.rl.tensor_train", "--device", device,
           "--side", str(side), "--komi", str(komi), "--games", str(count),
           "--iterations", str(rounds), "--simulations", str(simulations),
           "--search-backend", backend, "--output", folder]
    cmd.append("--fp16-search" if half else "--no-fp16-search")
    if verify:
        cmd.append("--verify-search")
    if throughput:
        cmd.append("--throughput")
    if baseline:
        cmd += ["--baseline", "--verify-search", "--auto-komi" if auto_komi else "--no-auto-komi"]
        cmd.append("--mixed-openings" if mixed_openings else "--no-mixed-openings")
        if start_round:
            cmd += ["--continue-from", str(work / "previous.zip"), "--seed", str(seed)]
    if horizon:
        cmd += ["--horizon", str(horizon), "--steps", "8"]
    else:
        cmd += ["--evaluate", "--steps", str(train_steps(count))]
    if not graph:
        cmd.append("--eager")
    start = time.perf_counter()
    log = folder / "run.log"
    with log.open("w", encoding="utf-8") as out, subprocess.Popen(
            cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            out.write(line)
            if baseline and line.startswith('{"iteration":'):
                m = json.loads(line)
                c = m["opening_colors"]["normal"]
                detail = ""
                if mixed_openings:
                    extra = m["opening_colors"]
                    detail = (f"增强组黑胜 {rate_text(extra['explore']['black_win_rate'])}，"
                              f"随机组黑胜 {rate_text(extra['random']['black_win_rate'])}，")
                print(f"第 {m['iteration']}/{start_round + rounds} 轮，{m['positions_per_second']:.0f} 手/秒，"
                      f"贴目 {m['komi']:g} → {m['next_komi']:g}，"
                      f"正常组黑胜 {rate_text(c['black_win_rate'])}，白胜 {rate_text(c['white_win_rate'])}，"
                      f"{detail}全组未定 {m['unresolved_caps']}，胜负标签覆盖 {m['value_coverage']:.1%}，"
                      f"损失 {m['loss']:.3f}", flush=True)
            elif not horizon or line.startswith(("graph_stage=", "validation=")):
                print(line, end="", flush=True)
            elif throughput and line.startswith('{"iteration":'):
                m = json.loads(line)
                print(f"第 {m['iteration']} 轮，{m['positions_per_second']:.1f} 有效手/秒，"
                      f"耗时 {m['selfplay_seconds']:.1f} 秒", flush=True)
        code = proc.wait()
    elapsed = time.perf_counter() - start
    if code:
        message = log.read_text(encoding="utf-8")
        if "out of memory" not in message.lower():
            print(f"{count} 盘，graph={graph}，退出码 {code}", message, sep="\n")
        raise subprocess.CalledProcessError(code, cmd, output=message)
    (folder / "timing.json").write_text(json.dumps(dict(process_seconds=elapsed)))
    return [json.loads(row) for row in (folder / "metrics.jsonl").read_text().splitlines()]

def scan(graph):
    results = []
    low, high = 0, None
    count = min(games, 256)
    while True:
        print(f"正在测试 {count} 盘，每手 {simulations} 次模拟，graph={graph}", flush=True)
        folder = Path(tempfile.mkdtemp(dir=work))
        try:
            metrics = experiment(folder, count, 4, probe_plies, graph)
        except subprocess.CalledProcessError as exc:
            failures.append(dict(games=count, graph=graph, code=exc.returncode, log=exc.output))
            if "out of memory" in exc.output.lower():
                high = count
                print(f"{count} 盘显存不足，缩小测试范围。")
            elif graph and "graph_stage=" in exc.output and "graph_stage=ready" not in exc.output:
                print("CUDA Graph 初始化失败，保留原始日志，改用普通 CUDA 张量重测。")
                return scan(False)
            else:
                raise
        else:
            low = count
            rates = [r["positions_per_second"] for r in metrics[1:]]
            r = dict(metrics[-1])
            r["positions_per_second"] = statistics.median(rates)
            projected = r["peak_reserved_mb"] + r["full_window_mb"]
            results.append(dict(games=count, graph=graph, backend="torch", half=True, projected_mb=projected,
                                samples=rates, rounds=metrics, **r))
            print(f"{count} 盘，{r['positions_per_second']:.1f} 局面/秒，"
                  f"峰值分配 {r['peak_allocated_mb']:.0f} MiB，预留 {r['peak_reserved_mb']:.0f} MiB")
        if high is None:
            if low == games:
                break
            count = min(games, low * 2)
        else:
            if high - low <= (256 if low >= 256 else 4):
                break
            count = ((low + high) // 8) * 4
    return results, graph, low, high

def compare(graph, parallel=False):
    results = []
    trials = ([(n, "triton", True) for n in (256, 512, 1024)] if parallel else
              [(games, "reference", False), (games, "triton", False), (games, "triton", True)])
    for count, backend, half in trials:
        if not parallel and half and not any(r["backend"] == "triton" for r in results):
            backend = "torch"
        label = backend + (" FP16" if half else " FP32")
        print(f"正在测量 {label}，{count} 盘，每手 {simulations} 次模拟，graph={graph}", flush=True)
        folder = Path(tempfile.mkdtemp(dir=work))
        try:
            metrics = experiment(folder, count, 4, probe_plies, graph, backend, half, True, parallel)
        except subprocess.CalledProcessError as exc:
            failures.append(dict(games=count, backend=backend, half=half, graph=graph,
                                 code=exc.returncode, log=exc.output))
            if backend == "reference":
                if graph and "graph_stage=" in exc.output and "graph_stage=ready" not in exc.output:
                    print("基线捕获失败，整组切换为普通 CUDA 张量。")
                    return compare(False)
                raise
            print(f"{label} 测试失败，已保存日志，跳过该配置。")
            continue
        validation = json.loads((folder / "validation.json").read_text())
        rates = [m["positions_per_second"] for m in metrics[1:]]
        rate = statistics.median(rates)
        last = metrics[-1]
        speedup = rate / results[0]["positions_per_second"] if results else 1.0
        results.append(dict(games=count, graph=graph, backend=backend, half=half, label=label,
                            positions_per_second=rate, samples=rates, speedup=speedup, rounds=metrics,
                            validation=validation, peak_allocated_mb=last["peak_allocated_mb"],
                            peak_reserved_mb=last["peak_reserved_mb"], budget_mb=last["budget_mb"],
                            projected_mb=last["peak_reserved_mb"] + last["full_window_mb"]))
        print(f"{label}，{count} 盘，{rate:.1f} 手/秒，首个成功配置的 {speedup:.2f} 倍，"
              f"峰值 {last['peak_allocated_mb']:.0f} MiB，落子一致率 {validation['action_agreement']:.2%}")
        if parallel:
            scheduled = statistics.median(m["scheduled_positions_per_second"] for m in metrics[1:])
            results[-1]["scheduled_positions_per_second"] = scheduled
            print(f"含填充 {scheduled:.1f} 手/秒，正式计时三轮分别为", [round(v, 1) for v in rates])
            for phase, checks in validation["phases"].items():
                print(phase, "与 FP32 落子不同的盘数", {k: v["different"] for k, v in checks.items()})
    return results, graph

probe_start = time.perf_counter()
scan_limit = mode == "limit"
parallel = mode == "parallel"
probe_plies = 12 * side**2 if parallel else 12
failures = []
train_backend = "torch"
if mode == "baseline":
    results, use_graph, maximum, failed_at = [], cuda_graph, None, None
    train_backend = "triton"
elif scan_limit:
    results, use_graph, maximum, failed_at = scan(cuda_graph)
else:
    results, use_graph = compare(cuda_graph, parallel)
    maximum, failed_at = None, None
probe_seconds = time.perf_counter() - probe_start
fastest = max(results, key=lambda r: r["positions_per_second"], default=None)
safe = [r for r in results if r["half"] and r["projected_mb"] <= 0.8 * r["budget_mb"]]
best = max((r["positions_per_second"] for r in safe), default=0)
selected_games = min((r["games"] for r in safe if r["positions_per_second"] >= 0.95 * best), default=None)
if mode == "baseline":
    selected_games = games
    probe_plies, probe_seconds = None, 0.
    print(f"训练第 {start_round + 1} 至 {start_round + iterations} 轮，合计 {iterations * games} 盘，每轮 {train_steps(games)} 次更新。")
    if mixed_openings:
        print(f"每轮正常 {games//4} 盘，增强探索 {games//4} 盘，随机前两手 {games//2} 盘。")
else:
    print(f"测速耗时 {probe_seconds:.1f} 秒。")
if scan_limit:
    print(f"最大跑通 {maximum} 盘。", f"{failed_at} 盘显存不足。" if failed_at else "已达测试上限。")
elif safe:
    train_backend = max(safe, key=lambda r: r["positions_per_second"])["backend"]
    print("建议训练配置", train_backend, "FP16 推理")
if fastest:
    print(f"最快 {fastest.get('label', '')} {fastest['games']} 盘，{fastest['positions_per_second']:.1f} 手/秒。")
if mode != "baseline" and selected_games:
    print("预留回放空间后，达到最高安全吞吐 95% 的最小并行盘数", selected_games)
elif not selected_games:
    print("没有可推荐的 FP16 档位，跳过训练。请查看失败日志或显存余量。")
''')
    add("train", '''
#@title 4 · 训练、评测和保存结果
output = Path(tempfile.mkdtemp(prefix="run_", dir=work))
(output / "benchmark.json").write_text(json.dumps(results, indent=2))
(output / "failures.json").write_text(json.dumps(failures, indent=2))
summary = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
               side=side, komi=komi, simulations=simulations, probe_plies=probe_plies, graph=use_graph,
               scan_limit=scan_limit, train_backend=train_backend, fastest_label=fastest.get("label") if fastest else None,
               mode=mode, frozen_weights=parallel, train_fp16=True, seed=seed, start_round=start_round,
               auto_komi=mode == "baseline" and auto_komi, evaluation_komi=komi,
               mixed_openings=mode == "baseline" and mixed_openings,
               ceiling=None if parallel else games, maximum=maximum, failed_at=failed_at, recommended=selected_games,
               fastest=fastest["games"] if fastest else None)
(output / "summary.json").write_text(json.dumps(summary, indent=2))
timing = dict(benchmark_seconds=probe_seconds)
if (mode == "baseline" or train_after_benchmark) and selected_games:
    rows = experiment(output, selected_games, iterations, graph=use_graph, backend=train_backend, half=True,
                      baseline=mode == "baseline")
    timing.update(json.loads((output / "timing.json").read_text()),
                  selfplay_seconds=sum(r["selfplay_seconds"] for r in rows),
                  training_seconds=sum(r["training_seconds"] for r in rows))
    print(f"训练进程共 {timing['process_seconds']:.1f} 秒（含初始化、评估和保存），"
          f"其中自对弈 {timing['selfplay_seconds']:.1f} 秒，参数更新 {timing['training_seconds']:.1f} 秒。")
    print("有效局面", sum(r["moves"] for r in rows))
    for r in json.loads((output / "arena.json").read_text()):
        print("搜索" if r["search"] else "裸策略", r["inference_dtype"], r["opponent"], "总盘数", r["games"],
              "执黑胜率", rate_text(r["as_black"]["win_rate"]), "执白胜率", rate_text(r["as_white"]["win_rate"]),
              "盘面胜", r["board_wins"], "确认胜", r["decisive_wins"], "未定", r["unresolved"])
    if mode == "baseline":
        matches = json.loads((output / "matches.json").read_text())
        if matches:
            summary["evaluation_komi"] = matches["search"]["komi"]
            (output / "summary.json").write_text(json.dumps(summary, indent=2))
        for label, r in matches.items():
            print("搜索" if label == "search" else "裸策略",
                  f"第 {r['candidate_round']} 轮对第 {r['anchor_round']} 轮，"
                  f"贴目 {r['komi']:g}，执黑胜率 {rate_text(r['as_black']['win_rate'])}，"
                  f"执白胜率 {rate_text(r['as_white']['win_rate'])}，"
                  f"胜 {r['wins']}，负 {r['losses']}，和 {r['draws']}，未定 {r['unresolved']}，"
                  f"保守得分率 {r['score_floor']:.1%}，配对单侧 95% 下界 {r['paired_lower_95']:.1%}。")
            if label == "search":
                print("通过同预算基线对战。" if r["passed"] else "本次未能确认优于早期模型。")
(output / "timing.json").write_text(json.dumps(timing, indent=2))
''')
    add("download", '''
#@title 5 · 下载结果包
from google.colab import files
files.download(shutil.make_archive(str(work / f"TriLibGo_tensor_s{side}_{output.name}"), "zip", output))
''')
    return dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator="GPU",
                kernelspec=dict(name="python3", display_name="Python 3")), cells=cells)


def standalone(root: Path):
    """Reuse the same embedded engine for the standalone side-five notebooks."""
    notebook = build(root)
    sources = [c for c in notebook["cells"] if c["id"].startswith("source-")]
    cells = notebook["cells"] = []

    def add(name, text, markdown=False):
        cell = dict(id=name, metadata={}, source=text.strip().splitlines(keepends=True))
        if markdown:
            cell.update(cell_type="markdown")
        else:
            ast.parse(text)
            cell.update(cell_type="code", execution_count=None, outputs=[])
        cells.append(cell)

    return notebook, sources, add


def build_side5(root: Path):
    notebook, sources, add = standalone(root)
    add("intro", """
# 三气围棋 · 边长 5 Transformer

选择 GPU 运行时后点「全部运行」。默认从零运行 **20 轮验证**，末轮与第 10 轮换色对战。验证通过后可加载结果包并把 stop_round 改到 360。选用 H100 时同样不需要安装依赖。

默认 transformer 为 384 通道、5 个嵌套残差块，每块含 2 层 6 头注意力、二维可学习 RoPE 和 SwiGLU。训练样本随机旋转、镜像。选择 honeycomb 可对照原来的 96 通道 10 块 GNN。两者存档互不兼容。每轮 128 盘，每盘最多 300 手。每手默认 128 次模拟、最多 16 个候选。FP16 搜索，FP32 更新。初始黑贴白 5.5 目，只有正常组参与动态贴目。

| 轮次 | 正常开局 | 加倍探索 | 均匀随机 |
|---|---|---|---|
| 1–120 | 25% | 25% 前 8 手 | 50% 前 4 手 |
| 121–240 | 50% | 25% 前 6 手 | 25% 前 2 手 |
| 241 起 | 62.5% | 25% 前 4 手 | 12.5% 前 2 手 |

表中的全部阶段按 360 轮计划执行，默认验证段只用第一阶段。续训时以恢复轮为评测对手。强制随机的手数不计算任何训练损失。每轮记录三组胜负、整体未定局、策略 KL、胜负均方误差与显存峰值。最后按末轮贴目换色评测。

**长任务建议启用 Drive 备份。** 默认只存当前运行时，运行时被回收会丢失临时文件。勾选 save_to_drive 后每 10 轮更新一次独立存档。下一段选择上传存档或完整结果包并调高 stop_round。开局、学习率按全程 360 轮计算。恢复权重、优化器和贴目，重新积累回放池。最终结果包仅含本段棋谱和评测。
""", True)
    add("settings", """
#@title 1 · 设备与训练设置
games = 128 #@param [64, 128, 256] {type:"raw"}
architecture = "transformer" #@param ["transformer", "honeycomb"]
simulations = 128 #@param [128, 64] {type:"raw"}
stop_round = 20 #@param {type:"integer"}
save_to_drive = False #@param {type:"boolean"}
resume = "从零训练" #@param ["从零训练", "上传 ZIP", "指定 ZIP 路径"]
resume_path = "" #@param {type:"string"}
cuda_graph = True #@param {type:"boolean"}

import json, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from zipfile import ZipFile
from google.colab import files
import torch
if not torch.cuda.is_available():
    raise RuntimeError("请切换到 GPU 运行时。")
work = Path(tempfile.mkdtemp(prefix="s5_", dir="/content"))
backup = work
if save_to_drive or (resume == "指定 ZIP 路径" and resume_path.startswith("/content/drive/")):
    from google.colab import drive
    drive.mount("/content/drive")
if save_to_drive:
    backup = Path("/content/drive/MyDrive/TriLibGo") / work.name
    backup.mkdir(exist_ok=True, parents=True)
checkpoint = backup / "latest.zip"
previous, offset = None, 0
if resume == "上传 ZIP":
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError("请选择一个边长 5 训练 ZIP。")
    previous = work / "previous.zip"
    previous.write_bytes(next(iter(uploaded.values())))
    del uploaded
elif resume == "指定 ZIP 路径":
    previous = Path(resume_path).expanduser().resolve()
    if not previous.is_file():
        raise ValueError("请指定边长 5 存档 ZIP 的文件路径。")
if previous:
    with ZipFile(previous) as z:
        cfg = json.loads(z.read("settings.json"))
        offset = cfg["iterations"]
        expected = (5, 384) if architecture == "transformer" else (10, 96)
        if (cfg["side"] != 5 or cfg["model"]["architecture"] != architecture
                or (cfg["blocks"], cfg["model"]["channels"]) != expected):
            raise ValueError("存档与当前架构不匹配，请检查 architecture 和棋盘边长。")
if stop_round <= offset or (offset == 0 and stop_round < 2):
    raise ValueError("请将 stop_round 设为大于已有轮数的目标轮次，从零训练至少两轮。")
print(torch.cuda.get_device_name(0), torch.__version__)
print(f"训练第 {offset+1} 到 {stop_round} 轮，共 {(stop_round-offset)*games:,} 盘。")
print("滚动存档", checkpoint)
def write_source(name, content):
    p = work / name
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(content, encoding="utf-8")
""")
    notebook["cells"].extend(sources)
    add("train", r'''
#@title 3 · 训练与同预算评测
output = Path(tempfile.mkdtemp(prefix="run_", dir=work))
cmd = [sys.executable, "-u", "-m", "python.rl.tensor_train", "--device", "cuda",
       "--baseline", "--side", "5", "--architecture", architecture, "--simulations", str(simulations),
       "--search-backend", "triton", "--verify-search",
       "--fp16-search", "--games", str(games), "--iterations", str(stop_round-offset),
       "--checkpoint", str(checkpoint), "--output", str(output)]
if previous:
    cmd.extend(["--continue-from", str(previous)])
if not cuda_graph:
    cmd.append("--eager")

def pct(v):
    return "暂无" if v is None else f"{v:.1%}"

start = time.perf_counter()
times = []
with (output / "run.log").open("w", encoding="utf-8") as log, subprocess.Popen(
        cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace") as proc:
    try:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if not line.startswith('{"iteration":'):
                print(line, end="", flush=True)
                continue
            m = json.loads(line)
            i = m["iteration"]
            times.append(m["training_seconds"] + m["selfplay_seconds"])
            eta = sum(times[-5:]) / len(times[-5:]) * (stop_round-i) / 3600
            groups = m["opening_colors"]
            rates = "  ".join(f"{label} {groups[key]['games']} 盘 黑 {pct(groups[key]['black_win_rate'])} 白 {pct(groups[key]['white_win_rate'])}"
                              for label, key in zip(("正常", "探索", "随机"), ("normal", "explore", "random")))
            mse = m["value_mse"]
            print(f"第 {i}/{stop_round} 轮  贴目 {m['komi']:g} → {m['next_komi']:g}  {rates}  未定 {m['unresolved_caps']}\n"
                  f"损失 {m['loss']:.3f}  策略 KL {m['policy_kl']:.3f}  胜负 MSE {round(mse, 3) if mse is not None else '暂无'}  "
                  f"{m['positions_per_second']:.1f} 手/秒  分配/预留峰值 {m['peak_allocated_mb']:.0f}/{m['peak_reserved_mb']:.0f} MiB  "
                  f"预计剩余训练 {eta:.2f} 小时（不含评测）", flush=True)
    except BaseException:
        proc.terminate()
        raise
    if proc.wait():
        raise RuntimeError(f"训练进程退出，见上方日志。最近存档路径为 {checkpoint if checkpoint.exists() else '尚未生成'}。")
elapsed = time.perf_counter() - start
(output / "timing.json").write_text(json.dumps(dict(process_seconds=elapsed)))
for label, r in json.loads((output / "matches.json").read_text()).items():
    print(f"{label}  第 {r['candidate_round']} 轮对第 {r['anchor_round']} 轮，贴目 {r['komi']:g}，"
          f"胜 {r['wins']}，负 {r['losses']}，未定 {r['unresolved']}，"
          f"执黑胜率 {pct(r['as_black']['win_rate'])}，执白胜率 {pct(r['as_white']['win_rate'])}")
print(f"训练与评测共 {elapsed / 60:.1f} 分钟")
''')
    add("download", """
#@title 4 · 下载本段完整结果
archive = shutil.make_archive(str(work / f"TriLibGo_tensor_s5_{architecture}_{offset+1}_{stop_round}_{output.name}"), "zip", output)
if save_to_drive:
    shutil.copy2(archive, backup)
files.download(archive)
""")
    return notebook


def build_profile(root: Path):
    """An isolated GPU benchmark with the exact trainer sources and no training run."""
    notebook, sources, add = standalone(root)
    add("intro", """
# 三气围棋 · 边长 5 性能测试

此性能测试仅用于原版 GNN。验证 Transformer 请打开 TriLibGo_Side5.ipynb。选择 GPU 运行时后点「全部运行」。不需要训练包，不会启动自对弈训练。最后自动下载测试 ZIP。请保留日志和 JSON，方便比较各项开销。

* 主测试沿用 96 通道、10 个残差块、16 个候选、FP16 推理、Triton 和 CUDA Graph。先测 128 盘 × 128 次模拟，再比较 64、128、256、512 盘和两种搜索预算。每档单独预热，显示中位数，峰值显存不含训练回放池。
* 固定随机权重、合法局面和根噪声。各档共用相同的前若干个局面，混合开局、中盘与后期。全活棋吞吐可用于比较配置，实际训练还会有已结束棋局。另测 96 盘活棋与补齐到 128 盘的差别。
* 搜索分项用独立计时的副本，和正常搜索核对动作与策略。若图内计时不可用，单独标记普通执行的结果。残差块各项独立测量，不能和搜索分项相加。
* 更新耗时在临时模型上用合成标签测量。输出仅用于估算成本，不评价棋力。图捕获和预热不计入稳态耗时。
""", True)
    add("settings", """
#@title 1 · 确认 GPU
repeats = 3 #@param [3, 5, 7] {type:"raw"}
include_512 = True #@param {type:"boolean"}
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
from google.colab import files
import torch

if not torch.cuda.is_available():
    raise RuntimeError("请切换到 GPU 运行时。")
print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
work = Path(tempfile.mkdtemp(prefix="s5_profile_", dir="/content"))
output = work / "results"
output.mkdir()
def write_source(name, content):
    path = work / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(content, encoding="utf-8")
""")
    notebook["cells"].extend(sources)
    code = (root / "python/rl/tensor_profile.py").read_text(encoding="utf-8")
    add("profile-source", "#@title 2.4 · 写入计时代码\n"
        f"write_source('python/rl/tensor_profile.py', r'''{code}''')")
    notebook["cells"][-1]["metadata"]["cellView"] = "form"
    add("measure", """
#@title 3 · 性能测试
report = output / "profile.json"
report.unlink(missing_ok=True)
cmd = [sys.executable, "-u", "-m", "python.rl.tensor_profile", "--output", str(report),
       "--repeats", str(repeats), "--batches", "128", "64", "256"]
if include_512:
    cmd.append("512")
with (output / "run.log").open("w", encoding="utf-8") as log, subprocess.Popen(
        cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace") as proc:
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
    except BaseException:
        proc.terminate()
        raise
    status = proc.wait()
if status:
    print("测试中断，日志与已完成的部分会一起下载。")
""")
    add("results", """
#@title 4 · 汇总与下载
archive = shutil.make_archive(str(work / f"TriLibGo_{work.name}"), "zip", output)
print("结果包", archive)
files.download(archive)
if report.exists():
    data = json.loads(report.read_text())
    base = data["sweep"][0]
    print("  盘数   模拟   毫秒/批    活棋手/秒   相对吞吐    与基准同招率")
    for r in data["sweep"]:
        if r["kind"] in ("live", "baseline"):
            print(f"{r['games']:>6} {r['simulations']:>6} {r['ms']:>10.2f} {r['live_per_s']:>11.1f} "
                  f"{r['live_per_s']/base['live_per_s']:>9.2f}× {r.get('agreement', 1):>12.1%}")
    if data.get("components"):
        timing = data["components"]
        row = timing["median_ms"]
        print("分项计时模式", timing["mode"], "计时总耗时 / 正常耗时", round(row["total"]/base["ms"], 3))
        for key, name in [("network","网络推理"), ("features","规则与特征"), ("step","落子"),
                          ("terminal","终局算分"), ("selection","树选叶"), ("other","树维护、回传及其余")]:
            print(f"{name}  {row.get(key, 0):.2f} ms  {row.get(key, 0)/row['total']:.1%}")
    if data.get("padding"):
        print(f"同样的 96 盘活棋，去掉 32 盘已结束棋局后，单批时间减少 {data['padding']['saved_fraction']:.1%}")
    if data.get("updates"):
        step = data["updates"]["breakdown_ms_per_step"]
        print(f"FP32 每步分项  前向与损失 {step['forward_loss']:.2f} ms  反向传播 {step['backward']:.2f} ms  "
              f"AdamW {step['adamw']:.2f} ms  采样、裁剪及其余 {step['other']:.2f} ms")
        print(f"按基准配置估算每轮搜索 {base['ms']*300/1000:.1f} 秒，178 步更新 {data['updates']['ms_per_step']*178/1000:.1f} 秒。")
        print("估算不含收集棋谱、最终算分、存档及评测。")
    if data["errors"]:
        print("以下项目遇到异常，详情见 JSON", list(data["errors"]))
""")
    return notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-from", type=Path, help="Embed the final checkpoint from a baseline ZIP")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    targets = [root / "python/rl/TriLibGo_Tensor.ipynb", root / "artifacts/colab/TriLibGo_Tensor.ipynb"]
    if args.continue_from:
        with ZipFile(args.continue_from) as z:
            offset = int(json.loads(z.read("settings.json"))["iterations"])
        targets = [root / f"artifacts/colab/TriLibGo_Continue_{offset}.ipynb"]
    outputs = [(build(root, args.continue_from), targets)]
    if not args.continue_from:
        outputs.append((build_side5(root), [root / "python/rl/TriLibGo_Side5.ipynb",
                                            root / "artifacts/colab/TriLibGo_Side5.ipynb"]))
        outputs.append((build_profile(root), [root / "python/rl/TriLibGo_Side5_Profile.ipynb",
                                              root / "artifacts/colab/TriLibGo_Side5_Profile.ipynb"]))
    for notebook, paths in outputs:
        for target in paths:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            print(target)
