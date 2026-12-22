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
                                      "tensor_search", "tensor_kernels", "tensor_fusion", "tensor_reuse", "tensor_match", "tensor_metrics", "tensor_train")]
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
    # Embed the benchmark presets without importing PyTorch on the packaging machine.
    module = ast.parse((root / "python/rl/tensor_sweep.py").read_text(encoding="utf-8"))
    presets = next(ast.literal_eval(node.value) for node in module.body
                   if isinstance(node, ast.Assign) and node.targets[0].id == "PRESETS")
    notebook, sources, add = standalone(root)
    add("intro", """
# 三气围棋 · 边长 5 · Small Transformer · R1–20

选择 GPU 运行时，点「全部运行」。默认从零训练 **20 轮，共 2,560 盘**，之后用 R20 与 R10 换色对战。无需安装依赖或上传旧权重。

Small 使用 256 通道、3 个嵌套残差块。每轮 128 盘，每盘最多 300 手，每手 128 次模拟、最多 16 个候选。FP16 搜索，FP32 更新，训练样本随机旋转、镜像。初始黑贴白 5.5 目，只有正常组参与动态贴目。

- `fusion=all` 开启 RoPE、SwiGLU 门控和残差加 RMSNorm 融合。自弈与评测都使用 Triton。切换 GNN 时请把 fusion 设为 off。
- `reuse=both` 在自弈中复用上手搜索的预测，跳过终局推理，按批量大小捕获 CUDA Graph。每轮清空预测，保留计算图。评测按执子方分批，模型各用独立的搜索图。
- 日志中的命中、终局和填充均按原定推理量计算，净节省已扣除填充。此前的测速只用了随机权重，本次逐轮统计完整自弈。

| 轮次 | 正常开局 | 加倍探索 | 均匀随机 |
|---|---|---|---|
| 1–120 | 25% | 25% 前 8 手 | 50% 前 4 手 |
| 121–240 | 50% | 25% 前 6 手 | 25% 前 2 手 |
| 241 起 | 62.5% | 25% 前 4 手 | 12.5% 前 2 手 |

表中的全部阶段按 360 轮计划执行，默认验证段只用第一阶段。续训时以恢复轮为评测对手。强制随机的手数不计算任何训练损失。每轮记录三组胜负、整体未定局、策略 KL、胜负均方误差与显存峰值。另在 metrics.jsonl 记录更新前的分阶段预测、回放训练各项损失与梯度、开局多样性、重复局面和耗时。最后按末轮贴目换色评测。更改并行盘数会改变每轮对局量和回放池大小。训练步数随盘数与更新批量折算。

**长任务建议启用 Drive 备份。** 默认只存当前运行时，运行时被回收会丢失临时文件。勾选 save_to_drive 后每 10 轮更新一次独立存档。下一段选择上传存档或完整结果包并调高 stop_round。开局、学习率按全程 360 轮计算。恢复权重、优化器和贴目，重新积累回放池。最终结果包仅含本段棋谱和评测。
""", True)
    add("settings", """
#@title 1 · 设备与训练设置
preset = "small" #@param ["base", "small", "large", "gnn"]
games = 128 #@param [32, 64, 128, 256, 512, 1024] {type:"raw"}
simulations = 128 #@param [64, 128, 256] {type:"raw"}
batch_size = 256 #@param [128, 256, 512, 1024] {type:"raw"}
fusion = "all" #@param ["off", "rope", "gate", "combined", "all"]
reuse = "both" #@param ["off", "split", "cache", "compact", "both"]
architecture, channels, blocks = PRESET_TABLE[preset]
if architecture != "transformer" and fusion != "off":
    raise ValueError("GNN 请设置 fusion = off。")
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
        expected = (blocks, channels)
        if (cfg["side"] != 5 or cfg["model"]["architecture"] != architecture
                or (cfg["blocks"], cfg["model"]["channels"]) != expected):
            raise ValueError("存档与当前架构不匹配，请检查 preset 和棋盘边长。")
if stop_round <= offset or (offset == 0 and stop_round < 2):
    raise ValueError("请将 stop_round 设为大于已有轮数的目标轮次，从零训练至少两轮。")
print(torch.cuda.get_device_name(0), torch.__version__)
print(f"训练第 {offset+1} 到 {stop_round} 轮，共 {(stop_round-offset)*games:,} 盘。")
print(f"{preset}  {channels} 通道 × {blocks} 块  每轮 {games} 盘  每手 {simulations} 次模拟  fusion={fusion}  reuse={reuse}  CUDA Graph={cuda_graph}")
print("滚动存档", checkpoint)
def write_source(name, content):
    p = work / name
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(content, encoding="utf-8")
""".replace("PRESET_TABLE", repr(presets)))
    notebook["cells"].extend(sources)
    add("train", r'''
#@title 3 · 训练与同预算评测
output = Path(tempfile.mkdtemp(prefix="run_", dir=work))
cmd = [sys.executable, "-u", "-m", "python.rl.tensor_train", "--device", "cuda",
       "--baseline", "--side", "5", "--architecture", architecture, "--simulations", str(simulations),
       "--channels", str(channels), "--blocks", str(blocks), "--batch-size", str(batch_size),
       "--fusion", fusion, "--reuse", reuse,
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
            times.append(m.get("round_seconds", m["training_seconds"] + m["selfplay_seconds"]))
            eta = sum(times[-5:]) / len(times[-5:]) * (stop_round-i) / 3600
            groups = m["opening_colors"]
            rates = "  ".join(f"{label} {groups[key]['games']} 盘 黑 {pct(groups[key]['black_win_rate'])} 白 {pct(groups[key]['white_win_rate'])}"
                              for label, key in zip(("正常", "探索", "随机"), ("normal", "explore", "random")))
            mse = m["value_mse"]
            print(f"第 {i}/{stop_round} 轮  贴目 {m['komi']:g} → {m['next_komi']:g}  {rates}  未定 {m['unresolved_caps']}\n"
                  f"损失 {m['loss']:.3f}  策略 KL {m['policy_kl']:.3f}  胜负 MSE {round(mse, 3) if mse is not None else '暂无'}  "
                  f"{m['positions_per_second']:.1f} 手/秒  分配/预留峰值 {m['peak_allocated_mb']:.0f}/{m['peak_reserved_mb']:.0f} MiB  "
                  f"预计剩余训练 {eta:.2f} 小时（不含评测与存档）", flush=True)
            if "reuse" in m:
                r = m["reuse"]
                print(f"命中 {pct(r['hit_fraction'])}  终局 {pct(r['terminal_fraction'])}  填充 {pct(r['padding_fraction'])}  "
                      f"净节省 {pct(r['saved_fraction'])}  实际推理 {r['executed']:,}/{r['scheduled']:,}", flush=True)
            mid, board = m["fresh"]["middle"], m["games_summary"]["all"]
            print(f"中盘策略首选一致 {pct(mid['top1_agreement'])}  胜负预测正确 {pct(mid['value_accuracy'])}（{mid['decisive']} 盘）  "
                  f"梯度裁剪 {pct(m['learner']['grad_clip_fraction'])}  平均 {board['mean_plies']:.1f} 手  "
                  f"三次重复 {board['threefold_games']} 盘  自弈 {m['selfplay_seconds']:.1f}s  更新 {m['training_seconds']:.1f}s", flush=True)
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
archive = shutil.make_archive(str(work / f"TriLibGo_tensor_s5_{preset}_{offset+1}_{stop_round}_{output.name}"), "zip", output)
print("结果包", archive, f"（{Path(archive).stat().st_size / 2**20:.1f} MiB）")
if save_to_drive:
    print("Drive 副本", shutil.copy2(archive, backup))
print("若浏览器未保存，请在断开运行时前重跑第 4 格，或从左侧文件面板下载上面的 ZIP。")
files.download(archive)
""")
    return notebook


def build_fusion(root: Path):
    notebook, sources, add = standalone(root)
    add("intro", """
# 三气围棋 · 边长 5 · Transformer 推理融合对照

选 A100 或 H100 后点全部运行。无需上传训练结果，不启动训练。默认测试 Small 和 Base，两者各自使用同一组随机权重、合法局面及根噪声。每档测完整的 FP16 自弈搜索，预热后取中位数。重复次数可以调高。

| fusion | 内容 |
|---|---|
| off | 原版 FP16 |
| rope | 缓存相位表，融合 Q 和 K 的旋转 |
| gate | 融合 SwiGLU 的 SiLU 与乘法 |
| combined | rope 和 gate |
| all | combined 加上注意力之后的残差相加与 RMSNorm 融合 |

对比原版策略和胜负值，并在更新位置频率后检查 CUDA Graph 重放。建议值要求动作一致率至少 98%，搜索策略平均总变差不超过 0.002，吞吐提高至少 3%。这是一次随机权重筛选，不能保证训练中的误差或棋力。拿到结果后在训练 Notebook 选择同一模型和对应的 fusion。结果包会自动下载。
""", True)
    add("settings", """
#@title 1 · 设备和测速范围
models = "small+base" #@param ["small+base", "small", "base", "large"]
games = 128 #@param [64, 128, 256, 512] {type:"raw"}
simulations = 128 #@param [64, 128, 256] {type:"raw"}
repeats = 5 #@param [3, 5, 9] {type:"raw"}
""" + comparison_settings("fusion"))
    notebook["cells"].extend(sources)
    comparison_cells(root, notebook, add, "fusion")
    return notebook


def build_reuse(root: Path):
    notebook, sources, add = standalone(root)
    add("intro", """
# 三气围棋 · 边长 5 · 算子融合、缓存和终局压缩

选择 A100 或 H100 后全部运行。一次运行完成两组实验，最后下载一个 ZIP。无需训练包，全程使用初始权重，不进行梯度更新。

**第一组 · 算子融合**。默认 Small 和 Base 分别测试 off（原版）、rope（旋转）、gate（门控）、combined（旋转和门控）、all（再加残差与 RMSNorm 融合）。每档预热后重复 5 次，取中位数，核对动作、策略、胜负值和权重刷新。fusion_models 选 skip 可跳过。

**第二组 · 缓存和终局压缩**。默认 Small、128 盘、128 次模拟，初始贴目 5.5。按训练第一轮的开局比例完整生成 300 手自弈轨迹。第二组的 fusion 默认 off，单独测量缓存效果，不会自动套用第一组的推荐值。

先录下原版局面和随机噪声，各模式重放相同的前、中、后段连续局面。每段默认 8 手，改成 0 可对照全部 300 手，耗时会明显增加。中后段用前一手预填缓存。强制开局仍按照实际随机着法推进，动作一致率比较的是搜索建议。压力测试单独固定末尾 25% 的盘为终局，不计入主结果。首次录图和预热时间单列。

| 模式 | 含义 |
|---|---|
| original | 原版整手 CUDA Graph，速度基准 |
| split | 按网络批量录图，保留所有推理 |
| cache | 复用上一手胜出分支的原始网络输出 |
| compact | 跳过已结束的棋局及搜索中的终局叶子 |
| both | 同时启用两项优化 |

关注 both 相对 original 的速度、实际减少的网络输入行数、动作一致率和策略总变差。分批计时包含 GPU 与 CPU 的同步、缓存查询、补齐及还原顺序。初始模型的表现不能代表成熟模型。默认关闭其他算子融合，以便隔离变量。最后自动下载 JSON 和日志。
""", True)
    add("settings", """
#@title 1 · 融合与首轮自弈对照设置
fusion_models = "small+base" #@param ["small+base", "small", "base", "large", "skip"]
repeats = 5 #@param [3, 5, 9] {type:"raw"}
models = "small" #@param ["small", "base", "small+base", "large"]
games = 128 #@param [64, 128, 256] {type:"raw"}
simulations = 128 #@param [64, 128] {type:"raw"}
window = 8 #@param [8, 16, 32, 0] {type:"raw"}
fusion = "off" #@param ["off", "rope", "gate", "combined", "all"]
""" + comparison_settings("reuse"))
    notebook["cells"].extend(sources)
    comparison_cells(root, notebook, add, "reuse")
    return notebook


def comparison_settings(kind):
    return """import json, shutil, subprocess, sys, tempfile
from pathlib import Path
from google.colab import files
import torch
if not torch.cuda.is_available():
    raise RuntimeError("请切换至 GPU 运行时。")
print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
work = Path(tempfile.mkdtemp(prefix="s5_fusion_", dir="/content"))
def write_source(name, content):
    p = work / name
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(content, encoding="utf-8")
""".replace("s5_fusion_", f"s5_{kind}_")


def comparison_cells(root, notebook, add, kind):
    code = ["#@title 2.4 · 写入测速代码"]
    modules = ["tensor_profile", "tensor_sweep", "tensor_fusion_profile"]
    if kind == "reuse":
        modules.append("tensor_reuse_profile")
        tasks = """
tasks = []
if fusion_models != "skip":
    tasks.extend(("fusion", m, "fusion_" + m, ["--repeats", str(repeats)]) for m in fusion_models.split("+"))
tasks.extend(("reuse", m, "reuse_" + m, ["--window", str(window), "--fusion", fusion]) for m in models.split("+"))
"""
    else:
        tasks = 'tasks = [("fusion", m, m, ["--repeats", str(repeats)]) for m in models.split("+")]'
    for name in modules:
        path = f"python/rl/{name}.py"
        code.append(f"write_source({path!r}, r'''{(root / path).read_text(encoding='utf-8')}''')")
    add(kind + "-source", "\n".join(code))
    notebook["cells"][-1]["metadata"]["cellView"] = "form"
    add("measure", """
#@title 3 · 验证数值及完整搜索速度
output = Path(tempfile.mkdtemp(prefix="results_", dir=work))
print("结果目录", output)
TASKS
with (output / "run.log").open("w", encoding="utf-8") as log:
    for experiment, preset, name, args in tasks:
        print("开始", experiment, preset, flush=True)
        print(experiment, preset, file=log, flush=True)
        cmd = [sys.executable, "-u", "-m", f"python.rl.tensor_{experiment}_profile",
               "--preset", preset, "--games", str(games), "--simulations", str(simulations),
               *args, "--output", str(output / (name + ".json"))]
        with subprocess.Popen(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as proc:
            try:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
            except BaseException:
                proc.terminate()
                raise
            if proc.wait():
                print(preset, "未完成，详见日志。")
""".replace("TASKS", tasks.strip()))
    add("download", """
#@title 4 · 汇总和下载
for path in sorted(output.glob("*.json")):
    report = json.loads(path.read_text(encoding="utf8"))
    if "modes" in report:
        print(report["preset"], "已完成", list(report["modes"]), "失败项", list(report["errors"]))
        for key, data in report["modes"].items():
            stress = data["windows"]["stress_25"]
            print(key, "25% 终局压力测试", round(stress["hands_per_second"], 1), "有效手/秒")
    else:
        print(report["preset"], "建议 fusion =", report.get("recommended", "无有效结果"),
              "失败项", list(report["errors"]))
archive = shutil.make_archive(str(work / f"TriLibGo_{work.name}_{output.name}"), "zip", output)
files.download(archive)
""")


def build_profile(root: Path):
    """H100 configuration sweep, with each model in its own process."""
    notebook, sources, add = standalone(root)
    add("intro", """
# 三气围棋 · 边长 5 · H100 选型

选择 H100 后全部运行。不需要训练包，不启动正式训练。默认先测 Base，再测 Small、Large 和旧 GNN。只想测主力模型时选 base。结果会逐项写入本地，最后打包下载。若中途手动停止，可直接运行第 4 步下载已有结果。

| 模型 | 主干宽度 | 外层块 | 每块注意力层 |
|---|---:|---:|---:|
| base | 384 | 5 | 2 |
| small | 256 | 3 | 2 |
| large | 512 | 8 | 2 |
| gnn | 96 | 10 | 0 |

每个模型使用同一批合法局面与根噪声。默认逐档测 **32 / 64 / 128 / 256 / 512 盘 × 每手 64 / 128 次模拟**，根候选数 16。FP16 搜索、Triton、CUDA Graph。FP32 更新单独测批量 128 / 256 / 512 / 1024，使用临时模型与合成标签。可额外启用 1024 盘和 256 次模拟。每档先预热，比较稳态中位数。

按相同的 46,080 盘、300 手固定调度、16,404,480 次抽样折算搜索和更新时长。排除图捕获、评测、存档及开销波动。合计为估算，不能说明棋力或保证显存足够。不同模型和搜索预算分别列出建议。仅按运行时资源面板中的每小时费率填写 cu_per_hour，留 0 跳过费用估计。
""", True)
    add("settings", """
#@title 1 · 设备与测试范围
models = "all" #@param ["all", "transformers", "base", "small", "large", "gnn"]
repeats = 3 #@param [3, 5, 7] {type:"raw"}
include_1024_games = False #@param {type:"boolean"}
include_256_simulations = False #@param {type:"boolean"}
cu_per_hour = 0.0 #@param {type:"number"}
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
from google.colab import files
import torch
if not torch.cuda.is_available():
    raise RuntimeError("请切换到 GPU 运行时。")
print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
work = Path(tempfile.mkdtemp(prefix="s5_profile_", dir="/content"))
def write_source(name, content):
    path = work / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(content, encoding="utf-8")
""")
    notebook["cells"].extend(sources)
    code = ["#@title 2.4 · 写入计时代码"]
    for name in ("tensor_profile", "tensor_sweep"):
        path = f"python/rl/{name}.py"
        code.append(f"write_source({path!r}, r'''{(root / path).read_text(encoding='utf-8')}''')")
    add("profile-source", "\n".join(code))
    notebook["cells"][-1]["metadata"]["cellView"] = "form"
    add("measure", """
#@title 3 · H100 分组测速
output = Path(tempfile.mkdtemp(prefix="results_", dir=work))
presets = {"all": ["base","small","large","gnn"], "transformers": ["base","small","large"]}.get(models, [models])
batches = ["128", "64", "32", "256", "512"] + (["1024"] if include_1024_games else [])
sims = ["128", "64"] + (["256"] if include_256_simulations else [])
print("结果目录", output)
with (output / "run.log").open("w", encoding="utf-8") as log:
    for preset in presets:
        cmd = [sys.executable, "-u", "-m", "python.rl.tensor_sweep", "--output", str(output),
               "--preset", preset, "--repeats", str(repeats), "--simulations", *sims, "--batches", *batches]
        monitor = None
        try:
            if shutil.which("nvidia-smi"):
                try:
                    monitor = subprocess.Popen(["nvidia-smi", "--format=csv,nounits", "--loop-ms=500",
                        "--query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm",
                        "--filename=" + str(output / (preset + "_gpu.csv"))], stderr=log)
                except OSError as exc:
                    print("GPU 监控不可用", exc)
            with subprocess.Popen(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace") as proc:
                try:
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                except BaseException:
                    proc.terminate()
                    raise
                if proc.wait():
                    print(preset, "未完整执行，继续下一组。请查看日志。")
        finally:
            if monitor is not None:
                monitor.terminate()
                monitor.wait()
""")
    add("results", """
#@title 4 · 汇总与下载
archive = shutil.make_archive(str(work / f"TriLibGo_{work.name}_{output.name}"), "zip", output)
print("结果包", archive)
files.download(archive)
print("每个模型和预算单独比较。过滤估算显存超过启动时可用量 85% 的组合，在最快 3% 以内优先省显存。")
for report in sorted(output.glob("*.json")):
    data = json.loads(report.read_text())
    print(data["preset"], data["device"], "完成搜索档数", len(data["search"]), "更新档数", len(data["updates"]))
    if data.get("components"):
        timing = data["components"]
        row = timing["median_ms"]
        print(f"基准网络推理占搜索 {row['network']/row['total']:.1%}，插入计时后的耗时比 {timing['timing_ratio']:.3f}")
    if data.get("padding"):
        print(f"移除 25% 已结束棋局节省 {data['padding']['saved_fraction']:.1%}")
    for r in data["recommendations"]:
        cost = f"  约 {cu_per_hour*r['hours']:.1f} CU" if cu_per_hour > 0 else ""
        print(f"{r['simulations']} 次模拟  {r['games']} 盘  更新批量 {r['batch_size']}  "
              f"{r['search_per_s']:.1f} 手/秒  搜索 {r['search_hours']:.2f} h + 更新 {r['update_hours']:.2f} h"
              f"  等量合计 {r['hours']:.2f} h{cost}  |  按此盘数每轮更新 {r['steps']} 步，"
              f"约 {r['round_seconds']:.1f} 秒/轮，360 轮约 {r['hours_for_360_rounds']:.2f} h")
    if not data["recommendations"]:
        print("没有满足余量条件的完整组合，请查看分项数据。")
    if data["errors"]:
        print("异常项目", list(data["errors"]))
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
        outputs.append((build_reuse(root), [root / "python/rl/TriLibGo_Side5_Reuse.ipynb",
                                           root / "artifacts/colab/TriLibGo_Side5_Reuse.ipynb"]))
        outputs.append((build_fusion(root), [root / "python/rl/TriLibGo_Side5_Fusion.ipynb",
                                           root / "artifacts/colab/TriLibGo_Side5_Fusion.ipynb"]))
        outputs.append((build_profile(root), [root / "python/rl/TriLibGo_Side5_Profile.ipynb",
                                              root / "artifacts/colab/TriLibGo_Side5_Profile.ipynb"]))
    for notebook, paths in outputs:
        for target in paths:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            print(target)
