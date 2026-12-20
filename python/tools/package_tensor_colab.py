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
# 三气围棋 · 256 / 512 / 1024 盘并行测速

选择 GPU 后点「全部运行」。默认 parallel 模式只测 256、512、1024 盘。固定相同初始权重，Triton FP16 推理，边长 3，每手 64 次模拟，每盘上限 108 手。每档独立运行 4 轮，跳过第一轮，取后三轮有效手速中位数。编译、校验和参数更新不计入吞吐。

结束后自动下载结果。最后一轮抽取每盘开局、中段和最后有效手，分别比较有无探索噪声时与 FP32 的差异。默认不启动训练。勾选 train_after_benchmark 才会用推荐盘数从零训练。自对弈、裸策略对战和带搜索对战共用 FP16 推理权重，训练参数更新保持 FP32。compare 模式保留 FP32 对照，limit 模式探测显存上限。games 只用于这两种模式。
""", True)
    add("settings", '''
#@title 1 · 参数与设备
side = 3 #@param {type:"integer"}
games = 512 #@param [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536] {type:"raw"}
mode = "parallel" #@param ["parallel", "compare", "limit"]
iterations = 10 #@param {type:"integer"}
simulations = 64 #@param [16, 32, 64] {type:"raw"}
komi = 2.5 #@param {type:"number"}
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
                                      "tensor_search", "tensor_kernels", "tensor_train")]
    for i, names in enumerate((paths[:4], paths[4:6], paths[6:])):
        source = [f"#@title 2.{i+1} · 写入源码（可展开查看）"]
        for name in names:
            code = (root / name).read_text(encoding="utf-8")
            assert "'''" not in code
            source.append(f"write_source({name!r}, r'''{code}''')")
        add(f"source-{i}", "\n".join(source), form=True)
    add("benchmark", r'''
#@title 3 · 对照测速与正确性检查
def train_steps(count):
    return max(8, round(count * 6 * side**2 / 108))

def experiment(folder, count, rounds, horizon=None, graph=True, backend="torch", half=True,
               verify=False, throughput=False):
    cmd = [sys.executable, "-u", "-m", "python.rl.tensor_train", "--device", device,
           "--side", str(side), "--komi", str(komi), "--games", str(count),
           "--iterations", str(rounds), "--simulations", str(simulations),
           "--search-backend", backend, "--output", folder]
    cmd.append("--fp16-search" if half else "--no-fp16-search")
    if verify:
        cmd.append("--verify-search")
    if throughput:
        cmd.append("--throughput")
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
            if not horizon or line.startswith(("graph_stage=", "validation=")):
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
if scan_limit:
    results, use_graph, maximum, failed_at = scan(cuda_graph)
else:
    results, use_graph = compare(cuda_graph, parallel)
    maximum, failed_at = None, None
probe_seconds = time.perf_counter() - probe_start
fastest = max(results, key=lambda r: r["positions_per_second"], default=None)
safe = [r for r in results if r["half"] and r["projected_mb"] <= 0.8 * r["budget_mb"]]
best = max((r["positions_per_second"] for r in safe), default=0)
selected_games = min((r["games"] for r in safe if r["positions_per_second"] >= 0.95 * best), default=None)
print(f"测速耗时 {probe_seconds:.1f} 秒。")
if scan_limit:
    print(f"最大跑通 {maximum} 盘。", f"{failed_at} 盘显存不足。" if failed_at else "已达测试上限。")
elif safe:
    train_backend = max(safe, key=lambda r: r["positions_per_second"])["backend"]
    print("建议训练配置", train_backend, "FP16 推理")
if fastest:
    print(f"最快 {fastest.get('label', '')} {fastest['games']} 盘，{fastest['positions_per_second']:.1f} 手/秒。")
if selected_games:
    print("预留回放空间后，达到最高安全吞吐 95% 的最小并行盘数", selected_games)
else:
    print("没有可推荐的 FP16 档位，跳过训练。请查看失败日志或显存余量。")
''')
    add("train", '''
#@title 4 · 保存测试数据，按需从零训练
output = Path(tempfile.mkdtemp(prefix="run_", dir=work))
(output / "benchmark.json").write_text(json.dumps(results, indent=2))
(output / "failures.json").write_text(json.dumps(failures, indent=2))
summary = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
               side=side, komi=komi, simulations=simulations, probe_plies=probe_plies, graph=use_graph,
               scan_limit=scan_limit, train_backend=train_backend, fastest_label=fastest.get("label") if fastest else None,
               mode=mode, frozen_weights=parallel, train_fp16=True, seed=37,
               ceiling=None if parallel else games, maximum=maximum, failed_at=failed_at, recommended=selected_games,
               fastest=fastest["games"] if fastest else None)
(output / "summary.json").write_text(json.dumps(summary, indent=2))
timing = dict(benchmark_seconds=probe_seconds)
if train_after_benchmark and selected_games:
    rows = experiment(output, selected_games, iterations, graph=use_graph, backend=train_backend, half=True)
    timing.update(json.loads((output / "timing.json").read_text()),
                  selfplay_seconds=sum(r["selfplay_seconds"] for r in rows),
                  training_seconds=sum(r["training_seconds"] for r in rows))
    print(f"训练进程共 {timing['process_seconds']:.1f} 秒（含初始化、评估和保存），"
          f"其中自对弈 {timing['selfplay_seconds']:.1f} 秒，参数更新 {timing['training_seconds']:.1f} 秒。")
    print("有效局面", sum(r["moves"] for r in rows))
    for r in json.loads((output / "arena.json").read_text()):
        print("搜索" if r["search"] else "裸策略", r["inference_dtype"], r["opponent"], "总盘数", r["games"],
              "盘面胜", r["board_wins"], "确认胜", r["decisive_wins"], "未定", r["unresolved"])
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
