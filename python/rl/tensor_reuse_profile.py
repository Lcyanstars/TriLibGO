"""Compare cache and terminal compaction on matched windows of an initial self-play round."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
import traceback

import torch

from .config import ModelConfig
from .model import build_model
from .tensor_game import TensorGame
from .tensor_profile import finish_tail
from .tensor_reuse import InferenceBatches, ReuseSearch
from .tensor_search import TensorSearch
from .tensor_sweep import PRESETS
from .tensor_train import collect, decision_fn, opening_plan, sync


def windows(horizon, length):
    if length == 0:
        return [("full", 0, horizon)]
    if length < 2 or length * 3 > horizon:
        raise ValueError("Use a window between 2 and horizon/3, or 0 for full replay")
    mid = (horizon - length) // 2
    return [("early", 0, length), ("middle", mid, mid + length), ("late", horizon - length, horizon)]


@torch.no_grad()
def replay(game, decide, states, noise, before, expected):
    if isinstance(decide, ReuseSearch):
        decide.reset()
    if before is not None:
        decide(*before)  # Seed the previous winner even for a middle/end window.
    if isinstance(decide, ReuseSearch):
        decide.clear_counts()
    active = states[:, :, -3] < 2
    actions = torch.empty_like(active, dtype=torch.long)
    targets = torch.empty_like(noise)
    sync(game.device)
    start = time.perf_counter()
    for t in range(len(states)):
        decision = decide(states[t], noise[t])
        actions[t].copy_(decision.action)
        targets[t].copy_(decision.target)
    sync(game.device)
    elapsed = time.perf_counter() - start
    valid = game.features(states.flatten(0, 1)).legal.view_as(targets)
    if not valid.gather(2, actions.unsqueeze(2)).squeeze(2)[active].all():
        raise RuntimeError("Illegal move in a live position")
    if not torch.isfinite(targets).all() or (targets.masked_select(~valid) != 0).any():
        raise RuntimeError("Invalid policy")
    torch.testing.assert_close(targets.sum(2), active.float(), atol=1e-5, rtol=1e-5)
    if expected is None:
        expected = actions, targets
    tv = (targets - expected[1]).abs().sum(2)[active] / 2
    count = int(active.sum())
    row = dict(seconds=elapsed, active=count, hands_per_second=count / elapsed,
               changed=int(((actions != expected[0]) & active).sum()),
               mean_tv=float(tv.mean()) if count else None, max_tv=float(tv.max()) if count else None)
    if isinstance(decide, ReuseSearch):
        row.update(decide.counts())
    return row, expected


def summarize(rows, baseline=None):
    normal = [row for name, row in rows.items() if name != "stress_25"]

    def total(key):
        return sum(r[key] for r in normal)

    seconds = total("seconds")
    active = total("active")
    stats = dict(seconds=seconds, hands_per_second=active / seconds,
                 speedup=baseline["seconds"] / seconds if baseline else 1.,
                 action_agreement=1 - total("changed") / active,
                 mean_tv=sum((r["mean_tv"] or 0.) * r["active"] for r in normal) / active)
    if "scheduled" in normal[0]:
        scheduled = total("scheduled")
        stats.update(hit_fraction=total("hits") / scheduled, terminal_fraction=total("terminal") / scheduled,
                     padding_fraction=total("padding") / scheduled, saved_fraction=1 - total("executed") / scheduled)
    return stats


@torch.no_grad()
def run(device, output, preset="small", games=128, sims=128, length=8, horizon=300, seed=37, fusion="off"):
    intervals = windows(horizon, length)
    if games < 4 or games % 4 or horizon < 12:
        raise ValueError("Expected a multiple of four games and at least 12 plies")
    cuda = device.type == "cuda"
    torch.manual_seed(seed)
    arch, width, blocks = PRESETS[preset]
    game = TensorGame(5, device, 5.5, liberty_planes=True)
    cfg = ModelConfig(architecture=arch, board_side=5, channels=width, residual_blocks=blocks,
                      global_feature_count=9, action_size=151)
    learner = build_model(cfg, liberty_planes=True).to(device).eval()
    net = deepcopy(learner).half().requires_grad_(False) if cuda else learner
    if fusion != "off":
        from .tensor_fusion import configure
        configure(net, fusion)
    search = TensorSearch(game, net, sims, backend="triton" if cuda else "torch",
                          rescale_q=True, root_candidates=16)
    sync(device)
    start = time.perf_counter()
    reference = decision_fn(search, games, cuda)
    sync(device)
    setup_seconds = time.perf_counter() - start
    report = dict(preset=preset, games=games, simulations=sims, horizon=horizon, window=length,
                  original_setup_seconds=setup_seconds, komi=game.komi, root_candidates=16,
                  seed=seed, fusion=fusion, torch=torch.__version__, cuda=torch.version.cuda,
                  device=torch.cuda.get_device_name() if cuda else "CPU", modes={}, errors={})
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        temp.replace(output)

    noise = torch.empty(horizon, games, game.n + 1, device=device)
    cursor = 0

    def record(state, gumbel):
        nonlocal cursor
        noise[cursor].copy_(gumbel)
        cursor += 1
        if cursor % 50 == 0:
            sync(device)
            print(f"首轮自弈 {cursor}/{horizon}", flush=True)
        return reference(state, gumbel)

    sync(device)
    start = time.perf_counter()
    chunk = collect(game, record, games, horizon, True, opening_plan(1, 360))
    sync(device)
    report.update(rollout_seconds=time.perf_counter() - start, double_pass=int(chunk.terminal.sum()),
                  active_fraction=float((chunk.state[:, :, -3] < 2).float().mean()))
    print(f"初始权重 {report['device']}  {report['rollout_seconds']:.1f} 秒  "
          f"双停 {report['double_pass']}/{games}  活跃 {report['active_fraction']:.2%}", flush=True)
    cases = {}
    for name, a, b in intervals:
        previous = (chunk.state[a-1], noise[a-1]) if a else None
        cases[name] = chunk.state[a:b], noise[a:b], previous
    # An independent stress case, excluded from natural hit rates and timings.
    count = min(length or 8, 8, horizon - game.opening)
    a = max(game.opening, min(horizon // 2, horizon - count))
    stress = chunk.state[a:a+count].clone()
    keep = games * 3 // 4
    stress[:, keep:] = finish_tail(game, stress[0], keep)[keep:]
    cases["stress_25"] = stress, noise[a:a+count], None
    save()

    gold = {}
    batches = InferenceBatches(search)
    for mode in ("original", "split", "cache", "compact", "both"):
        try:
            print(f"测试 {mode}", flush=True)
            if mode == "split" and cuda:
                # Share immutable model buffers and the same bucket graphs across dynamic modes.
                f = game.features(game.new(1))
                sizes = set()
                for maximum in [games] + [games * w for w, _ in search.stages]:
                    sizes.update(batches.bucket(k, maximum) for k in range(1, maximum + 1))
                start = time.perf_counter()
                for size in sorted(sizes):
                    batches(f.planes.expand(size, -1, -1), f.globals.expand(size, -1))
                sync(device)
                report.update(buckets=sorted(sizes), bucket_setup_seconds=time.perf_counter() - start)
            decide = reference if mode == "original" else ReuseSearch(search, mode, batches)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            rows = {}
            for name, (states, gumbels, before) in cases.items():
                rows[name], gold[name] = replay(game, decide, states, gumbels, before, gold.get(name))
            stats = summarize(rows, report["modes"].get("original", {}).get("summary"))
            if cuda:
                stats["process_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
            report["modes"][mode] = dict(windows=rows, summary=stats)
            print(f"{mode}  {stats['hands_per_second']:.1f} 手/秒  {stats['speedup']:.3f}x  "
                  f"命中 {stats.get('hit_fraction', 0):.2%}  实省推理 {stats.get('saved_fraction', 0):.2%}  "
                  f"动作一致 {stats['action_agreement']:.2%}  策略 TV {stats['mean_tv']:.6f}", flush=True)
        except Exception:
            report["errors"][mode] = traceback.format_exc()
            print(report["errors"][mode], flush=True)
            if mode == "original":
                raise
        finally:
            save()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preset", choices=["small", "base", "large"], default="small")
    parser.add_argument("--games", type=int, default=128)
    parser.add_argument("--simulations", type=int, choices=[64, 128, 256], default=128)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--fusion", choices=["off", "rope", "gate", "combined", "all"], default="off")
    args = parser.parse_args()
    run(torch.device("cuda"), args.output, args.preset, args.games, args.simulations, args.window, fusion=args.fusion)
