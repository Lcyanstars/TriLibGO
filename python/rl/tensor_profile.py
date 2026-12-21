"""Side-five search and update timings on a fixed, legal workload. No checkpoints."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import gc
import json
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import torch

from . import tensor_train as train
from .config import ModelConfig
from .model import HoneycombNet
from .tensor_game import TensorGame
from .tensor_search import TensorSearch


@torch.no_grad()
def positions(game, count, seed):
    """Interleave early, middle and late live boards. Keep the last live row on a pass."""
    rng = torch.Generator(device=game.device).manual_seed(seed)
    state = game.new(count)
    snapshots = []
    for ply in range(136):
        if ply in (12, 75, 135):
            snapshots.append(state)
        f = game.features(state)
        scores = torch.rand(count, game.n + 1, device=game.device, generator=rng)
        scores[:, -1] = -1
        action = scores.masked_fill(~f.legal, -2).argmax(1)
        # Do not create finished samples if only pass is available.
        state = torch.where((action == game.n)[:, None], state, game.step(state, action, f.liberties))
    rows = torch.arange(count, device=game.device)
    live = torch.stack(snapshots)[rows % 3, rows]
    noise = -torch.empty_like(scores).exponential_(generator=rng).log()
    return live, noise


def finish_tail(game, state, keep):
    padded = state.clone()
    tail = padded[keep:]
    for _ in range(2):
        tail = game.step(tail, tail.new_full((len(tail),), game.n), game.features(tail).liberties)
    padded[keep:] = tail
    return padded


class Timeline:
    """Disjoint stream intervals. External event nodes survive graph replay."""
    def __init__(self, device, graph=False):
        self.cuda = device.type == "cuda"
        self.graph = graph
        self.events = []

    def mark(self, external=False):
        if not self.cuda:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True, external=external)
        event.record()
        return event

    def elapsed(self, start, end):
        return start.elapsed_time(end) if self.cuda else (end - start) * 1000

    def wrap(self, label, fn):
        def timed(*args, **kwargs):
            if self.graph and not torch.cuda.is_current_stream_capturing():
                return fn(*args, **kwargs)
            start = self.mark(self.graph)
            out = fn(*args, **kwargs)
            self.events.append((label, start, self.mark(self.graph)))
            return out
        return timed

    def sample(self, fn):
        if not self.graph:
            self.events.clear()
        start = self.mark()
        fn()
        end = self.mark()
        if self.cuda:
            end.synchronize()
        row = Counter()
        for key, a, b in self.events:
            row[key] += self.elapsed(a, b)
        total = self.elapsed(start, end)
        row["other"] = total - sum(row.values())
        row["total"] = total
        return dict(row)


def timed_calls(device, fn, repeats, loops=1):
    timer = Timeline(device)
    fn()
    train.sync(device)

    def run():
        for _ in range(loops):
            fn()
    return [timer.sample(run)["total"] / loops for _ in range(repeats)]


def measure_search(search, state, noise, repeats):
    device = state.device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    decide = train.decision_fn(search, len(state), cuda)
    train.sync(device)
    setup = time.perf_counter() - start
    samples = timed_calls(device, lambda: decide(state, noise), repeats)
    ms = median(samples)
    out = decide(state, noise)
    active = state[:, -3] < 2
    legal = search.game.features(state).legal
    if not legal[active, out.action[active]].all() or not torch.isfinite(out.target).all():
        raise RuntimeError("Invalid search output")
    torch.testing.assert_close(out.target.sum(1), active.float(), atol=1e-5, rtol=1e-5)
    result = dict(games=len(state), active=int(active.sum()), simulations=sum(w * n for w, n in search.stages),
                  setup_seconds=setup, samples_ms=samples, ms=ms, live_per_s=int(active.sum()) * 1000 / ms,
                  scheduled_per_s=len(state) * 1000 / ms)
    if cuda:
        result.update(allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    return result, out.action.clone(), out.target.clone()


def component_samples(search, state, noise, expected, repeats, graph):
    game = search.game
    clock = Timeline(game.device, graph)
    parts = [(search, "inference", "network"), (game, "features", "features"),
             (game, "step", "step"), (search, "_select", "selection")]
    if search.kernels is None:
        parts.append((game, "ownership", "terminal"))
    else:
        parts.append((search.kernels, "terminal_scores", "terminal"))
    with ExitStack() as stack:
        for obj, name, label in parts:
            stack.enter_context(patch.object(obj, name, clock.wrap(label, getattr(obj, name))))
        decide = train.decision_fn(search, len(state), graph)
        result = decide(state, noise)
        torch.testing.assert_close(result.action, expected[0])
        torch.testing.assert_close(result.target, expected[1], atol=1e-5, rtol=1e-5)
        samples = [clock.sample(lambda: decide(state, noise)) for _ in range(repeats)]
    calls = Counter(k for k, _, _ in clock.events)
    if calls["network"] != 1 + sum(n for _, n in search.stages):
        raise RuntimeError("Incomplete inference trace")
    return dict(mode="graph" if graph else "eager", calls=dict(calls), samples_ms=samples,
                median_ms=sorted(samples, key=lambda r: r["total"])[len(samples) // 2])


def compare(reference, actions, target):
    a, pi = reference
    return dict(agreement=float((a == actions).float().mean()),
                mean_tv=float((pi - target).abs().sum(1).mean() / 2))


def update_probe(game, model, state, target, repeats, steps, batch_size):
    """Time the real FP32 learner on a disposable model. Outcomes are synthetic."""
    model = deepcopy(model).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-4, weight_decay=1e-4)
    owner = game.ownership(state)
    known = torch.ones(len(state), device=state.device, dtype=torch.bool)
    chunk = train.Chunk(state[None], target[None], owner, known, ~known,
                        target.argmax(1)[None], game.device_komi.clone(), known[None])
    stats = torch.zeros(3, device=state.device)
    def update():
        return train.learn(game, model, opt, [chunk], steps, batch_size, stats)
    if not torch.isfinite(update()):
        raise RuntimeError("Nonfinite training loss")
    samples = timed_calls(state.device, update, repeats)
    timer = Timeline(state.device)
    with patch.object(train, "loss", timer.wrap("forward_loss", train.loss)), \
            patch.object(torch.Tensor, "backward", timer.wrap("backward", torch.Tensor.backward)), \
            patch.object(opt, "step", timer.wrap("adamw", opt.step)):
        traces = [timer.sample(update) for _ in range(repeats)]
    return dict(steps=steps, batch_size=batch_size, samples_ms=samples, ms_per_step=median(samples) / steps,
                trace_ms=traces, breakdown_ms_per_step={k: median(r[k] for r in traces) / steps for k in traces[0]})


@torch.no_grad()
def block_probe(search, batch, repeats):
    """Independent kernel timings, weighted by the actual batch sizes in a search."""
    net = search.model
    block = net.blocks[0]
    adj = net.adjacency
    counts = Counter({batch: 1})
    for width, visits in search.stages:
        counts[batch * width] += visits
    rows = []
    for size, calls in sorted(counts.items()):
        x = torch.randn(size, len(adj), net.stem.out_features, device=adj.device, dtype=adj.dtype)
        local = block.norm(x)
        neighbors = adj @ local
        def concat():
            return torch.cat((local, neighbors, local.mean(1, keepdim=True).expand_as(local)), -1)
        packed = concat()
        operations = dict(norm=lambda: block.norm(x), adjacency=lambda: adj @ local,
                          pool_cat=concat, update_residual=lambda: x + block.update(packed),
                          whole_block=lambda: block(x, adj))
        row = dict(size=size, calls=calls)
        for name, op in operations.items():
            if x.is_cuda:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = op()
                values = timed_calls(adj.device, graph.replay, repeats, loops=10)
                del graph, output
            else:
                values = timed_calls(adj.device, op, repeats)
            row[name] = median(values)
        rows.append(row)
    weighted = {k: sum(r[k] * r["calls"] for r in rows) * len(net.blocks) for k in operations}
    return dict(by_batch_ms=rows, weighted_ms=weighted)


def profile(device, output, batches, repeats, width=96, blocks=10, seed=37):
    cuda = device.type == "cuda"
    base = batches[0]
    if base % 4 or min(batches) < 1 or repeats < 1:
        raise ValueError("Use positive counts and a baseline batch divisible by four")
    start = time.perf_counter()
    torch.manual_seed(seed)
    game = TensorGame(5, device, 5.5, liberty_planes=True)
    cfg = ModelConfig(architecture="honeycomb", board_side=5, channels=width, residual_blocks=blocks,
                      global_feature_count=9, action_size=151)
    model = HoneycombNet(cfg, liberty_planes=True).to(device).eval()
    net = deepcopy(model).half().requires_grad_(False) if cuda else model
    state, noise = positions(game, max(batches), seed + 1)
    report = dict(device=torch.cuda.get_device_name() if cuda else "CPU", torch=torch.__version__,
                  cuda=torch.version.cuda, graph=cuda, dtype=str(net.stem.weight.dtype), seed=seed,
                  width=width, blocks=blocks, repeats=repeats, root_candidates=16, sweep=[], errors={})
    print(f"{report['device']}  {report['dtype']}  {width} × {blocks}  seed={seed}", flush=True)

    def save():
        report["elapsed_seconds"] = time.perf_counter() - start
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    def attempt(name, fn):
        try:
            return fn()
        except Exception as exc:
            import traceback
            report["errors"][name] = traceback.format_exc()
            print(f"{name} 失败，已保留其余结果。{exc}", flush=True)
            save()
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        return None

    def engine(sims):
        return TensorSearch(game, net, sims, backend="triton" if cuda else "torch",
                            rescale_q=True, root_candidates=16)

    def probe(search, x, g, kind):
        print(f"开始 {kind}  {len(x)} 盘  每手 {sum(w*n for w,n in search.stages)} 次模拟", flush=True)
        row, action, pi = measure_search(search, x, g, repeats)
        row["kind"] = kind
        report["sweep"].append(row)
        peak = f"  峰值分配/预留 {row['allocated_mib']:.0f}/{row['reserved_mib']:.0f} MiB" if cuda else ""
        print(f"{row['ms']:.2f} ms/批  {row['live_per_s']:.1f} 有效手/秒{peak}", flush=True)
        save()
        return row, action, pi

    x, g = state[:base], noise[:base]
    main = engine(128)
    baseline, action, pi = probe(main, x, g, "baseline")
    keep = base * 3 // 4
    padded = finish_tail(game, x, keep)
    def breakdown():
        trace = component_samples(main, x, g, (action, pi), repeats, cuda)
        trace["timing_ratio"] = trace["median_ms"]["total"] / baseline["ms"]
        return trace

    trace = attempt("components", breakdown)
    if trace is None and cuda:
        trace = attempt("eager_components", lambda: component_samples(main, x, g, (action, pi), repeats, False))
    if trace:
        report["components"] = trace
        print("搜索分项 ms/批", {k: round(v, 3) for k, v in trace["median_ms"].items()}, flush=True)
        save()
    block = attempt("block", lambda: block_probe(main, base, repeats))
    if block:
        report["block"] = block
        print("残差块各项独立计时，按搜索批量加权 ms", {k: round(v, 3) for k, v in block["weighted_ms"].items()}, flush=True)
        save()
    updates = attempt("updates", lambda: update_probe(game, model, x, pi, repeats,
                                                     8 if cuda else 2, 256 if cuda else 8))
    if updates:
        report["updates"] = updates
        print(f"FP32 更新 {updates['ms_per_step']:.2f} ms/步", flush=True)
        save()

    def padding():
        full = probe(main, padded, g, "padded")
        small = probe(main, x[:keep], g[:keep], "compact")
        return dict(saved_fraction=1 - small[0]["ms"] / full[0]["ms"],
                    **compare((full[1][:keep], full[2][:keep]), small[1], small[2]))

    report["padding"] = attempt("padding", padding)
    for size in batches:
        for sims in (128, 64):
            if size == base and sims == 128:
                continue
            result = attempt(f"batch_{size}_{sims}", lambda: probe(engine(sims), state[:size], noise[:size], "live"))
            if result:
                row, actions, policy = result
                common = min(size, base)
                row.update(compared=common, **compare((action[:common], pi[:common]), actions[:common], policy[:common]))
                save()
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batches", type=int, nargs="+")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    batches = args.batches or ([128, 64, 256, 512] if args.device == "cuda" else [4, 2])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    profile(torch.device(args.device), args.output, batches, args.repeats)


if __name__ == "__main__":
    main()
