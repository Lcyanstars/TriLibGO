"""Generate a fresh, source-only single-GPU Colab experiment."""
import ast
import json
from pathlib import Path


def build(root: Path):
    cells = []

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

    add("intro", """
# 三气围棋 · 边长 3 自对弈训练基线

选择 GPU 后点「全部运行」。默认 baseline 模式跳过测速，从零训练 120 轮，每轮 256 盘，每手 64 次模拟，每盘上限 108 手。网络为 64 通道、6 个残差块，输入逐点气数。自对弈和评测用同一份 FP16 权重，参数更新用 FP32。每 5 轮保存一次模型。

训练时默认自动调整贴目，黑白胜率按已判定局统计。评测固定使用起始贴目，与随机、贪吃对手和本次训练的早期模型换色对战。主指标是带搜索模型对早期模型的同开局换色成绩，未定局不给胜分。训练结束自动下载模型、训练指标、棋谱和评测结果。parallel、compare、limit 是独立测速模式，只有测速模式使用 train_after_benchmark 开关。
""", True)
    add("settings", '''
#@title 1 · 参数与设备
side = 3 #@param {type:"integer"}
games = 256 #@param [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536] {type:"raw"}
mode = "baseline" #@param ["baseline", "parallel", "compare", "limit"]
iterations = 120 #@param {type:"integer"}
simulations = 64 #@param [16, 32, 64] {type:"raw"}
komi = 2.5 #@param {type:"number"}
auto_komi = True #@param {type:"boolean"}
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
''')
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
    add("benchmark", r'''
#@title 3 · 设置训练任务或运行测速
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
                c = m["colors"]
                print(f"第 {m['iteration']}/{rounds} 轮，{m['positions_per_second']:.0f} 手/秒，"
                      f"贴目 {m['komi']:g} → {m['next_komi']:g}，"
                      f"黑胜 {rate_text(c['black_win_rate'])}，白胜 {rate_text(c['white_win_rate'])}，"
                      f"未定 {c['unresolved']}，胜负标签覆盖 {m['value_coverage']:.1%}，"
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
    print(f"从零训练 {iterations} 轮，合计 {iterations * games} 盘，每轮 {train_steps(games)} 次更新。")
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
               mode=mode, frozen_weights=parallel, train_fp16=True, seed=37,
               auto_komi=mode == "baseline" and auto_komi, evaluation_komi=komi,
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
        for label, r in json.loads((output / "matches.json").read_text()).items():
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


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    notebook = json.dumps(build(root), ensure_ascii=False, indent=1) + "\n"
    for directory in (root / "python/rl", root / "artifacts/colab"):
        target = directory / "TriLibGo_Tensor.ipynb"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(notebook, encoding="utf-8")
        print(target)
