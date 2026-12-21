"""Compare equal-work side-five configurations. One isolated process per architecture/size."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import gc
import json
from pathlib import Path
import time
import traceback

import torch

from .config import ModelConfig
from .model import build_model
from .tensor_game import TensorGame
from .tensor_profile import compare, component_samples, finish_tail, measure_search, positions, update_probe
from .tensor_search import TensorSearch
from .tensor_train import side5_steps


PRESETS = {
    "base": ("transformer", 384, 5),
    "small": ("transformer", 256, 3),
    "large": ("transformer", 512, 8),
    "gnn": ("honeycomb", 96, 10),
}


def estimates(report):
    """Combine separately measured times. Keep games and total training samples fixed."""
    rows = []
    for r in report["search"]:
        for u in report["updates"]:
            # Same work as 360 rounds of 128 games and 178 updates of size 256.
            search = 46080 * 300 / r["scheduled_per_s"] / 3600
            update = 360 * 178 * 256 / u["samples_per_s"] / 3600
            steps = side5_steps(r["games"], u["batch_size"])
            round_seconds = (r["games"] * 300 / r["scheduled_per_s"]
                             + steps * u["batch_size"] / u["samples_per_s"])
            # Full graph stays resident during updates, and evaluation uses two graphs.
            # Count a full replay window plus the next chunk. This is a planning estimate.
            replay = 17 * r["games"] * (300 * (304 * 8 + 151 * 4 + 8 + 1) + 150 * 4 + 2) / 2**20
            peak = r.get("allocated_mib", 0)
            budget = max(2 * peak, peak + u.get("allocated_mib", 0) + replay)
            rows.append(dict(preset=report["preset"], simulations=r["simulations"], games=r["games"],
                             batch_size=u["batch_size"], search_per_s=r["scheduled_per_s"],
                             training_per_s=u["samples_per_s"], search_hours=search, update_hours=update,
                             hours=search + update, estimated_mib=budget,
                             steps=steps, round_seconds=round_seconds, hours_for_360_rounds=round_seconds * 360 / 3600,
                             headroom_ok=budget < report["free_mib"] * .85 if report["free_mib"] else None))
    return rows


def recommend(rows):
    """Prefer the smaller working set among configurations within 3% of the fastest."""
    result = []
    for sims in sorted({r["simulations"] for r in rows}):
        good = [r for r in rows if r["simulations"] == sims and r["headroom_ok"] is not False]
        if good:
            threshold = min(r["hours"] for r in good) * 1.03
            result.append(min((r for r in good if r["hours"] <= threshold),
                              key=lambda r: (r["estimated_mib"], r["hours"])))
    return result


def sweep(device, directory, preset, batches, simulations, update_batches, repeats, seed=37):
    cuda = device.type == "cuda"
    if min(*batches, *update_batches, repeats) < 1 or any(n % 4 for n in batches):
        raise ValueError("Expected positive sizes, with self-play batches divisible by four")
    torch.manual_seed(seed)
    start = time.perf_counter()
    directory.mkdir(parents=True, exist_ok=True)
    architecture, width, blocks = PRESETS[preset]
    report = dict(preset=preset, device=torch.cuda.get_device_name() if cuda else "CPU",
                  torch=torch.__version__, cuda=torch.version.cuda, seed=seed, repeats=repeats,
                  free_mib=torch.cuda.mem_get_info()[0] / 2**20 if cuda else None,
                  backend="triton" if cuda else "torch", graph=cuda, root_candidates=16,
                  inference="float16" if cuda else "float32", training="float32",
                  search=[], updates=[], errors={})
    game = TensorGame(5, device, 5.5, liberty_planes=True)
    cfg = ModelConfig(architecture=architecture, board_side=5, channels=width, residual_blocks=blocks,
                      global_feature_count=9, action_size=151)
    model = build_model(cfg, liberty_planes=True).to(device).eval()
    report.update(model=vars(cfg), parameters=sum(p.numel() for p in model.parameters()))
    net = deepcopy(model).half().requires_grad_(False) if cuda else model
    # A common pool keeps all GPU runs comparable even when optional batches are enabled.
    state, noise = positions(game, max(1024 if cuda else 4, max(batches)), seed + 1)
    print(f"{preset}  {report['device']}  {report['parameters']:,} 参数", flush=True)

    def save():
        rows = estimates(report)
        report["recommendations"] = recommend(rows)
        report["elapsed_seconds"] = time.perf_counter() - start
        temp = directory / f"{preset}.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        temp.replace(directory / f"{preset}.json")
        if rows:
            with (directory / f"{preset}.csv").open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)

    def attempt(name, fn):
        print(f"开始 {preset} / {name}", flush=True)
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        try:
            row, payload = fn()
            row.update(start_unix=t, end_unix=time.time())
            if cuda:
                row.update(allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                           reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            return row, payload
        except Exception as exc:
            report["errors"][name] = traceback.format_exc()
            print(f"本项失败，继续其余配置。{exc}", flush=True)
            save()
            return None

    def engine(sims):
        return TensorSearch(game, net, sims, backend=report["backend"], rescale_q=True, root_candidates=16)

    def search_once(search, x, g):
        row, actions, pi = measure_search(search, x, g, repeats)
        return row, (actions, pi)

    save()
    # Run the reference shape first, then each budget on common prefixes of the same boards.
    for sims in simulations:
        reference = None
        search = engine(sims)
        for batch in batches:
            x, g = state[:batch], noise[:batch]
            result = attempt(f"search_{batch}_{sims}", lambda: search_once(search, x, g))
            if result is None:
                continue
            row, (actions, pi) = result
            if reference is None:
                reference = actions, pi
            common = min(batch, len(reference[0]))
            row.update(reference_games=len(reference[0]), compared=common,
                       **compare((reference[0][:common], reference[1][:common]), actions[:common], pi[:common]))
            report["search"].append(row)
            print(f"{batch} 盘 × {sims} 模拟  {row['live_per_s']:.1f} 手/秒  "
                  f"{row['ms']:.1f} ms/批  峰值 {row.get('allocated_mib', 0):.0f} MiB", flush=True)
            save()
            if "reference" in report:
                continue
            report["reference"] = dict(games=batch, simulations=sims)
            # Use the original targets; the update probe trains only a temporary copy.
            for size in update_batches:
                def update():
                    torch.manual_seed(seed + 2)
                    u = update_probe(game, model, x, pi, repeats, 4 if cuda else 1, size)
                    u["samples_per_s"] = size * 1000 / u["ms_per_step"]
                    return u, None
                trial = attempt(f"update_{size}", update)
                if trial:
                    u = trial[0]
                    report["updates"].append(u)
                    print(f"更新批量 {size}  {u['samples_per_s']:.1f} 样本/秒  "
                          f"峰值 {u.get('allocated_mib', 0):.0f} MiB", flush=True)
                    save()
            def trace():
                info = component_samples(search, x, g, (actions, pi), repeats, cuda)
                info["timing_ratio"] = info["median_ms"]["total"] / row["ms"]
                return info, None
            diagnostic = attempt("components", trace)
            if diagnostic:
                report["components"] = diagnostic[0]
            if preset == "base":
                keep = batch * 3 // 4
                padded = finish_tail(game, x, keep)
                full = attempt("padded", lambda: search_once(search, padded, g))
                compact = attempt("compact", lambda: search_once(search, x[:keep], g[:keep]))
                if full and compact:
                    report["padding"] = dict(padded=full[0], compact=compact[0],
                                             saved_fraction=1 - compact[0]["ms"] / full[0]["ms"],
                                             **compare((full[1][0][:keep], full[1][1][:keep]), *compact[1]))
            save()
    save()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preset", choices=PRESETS, default="base")
    parser.add_argument("--batches", nargs="+", type=int, default=[128, 64, 32, 256, 512])
    parser.add_argument("--simulations", type=int, nargs="+", choices=[64, 128, 256], default=[128, 64])
    parser.add_argument("--update-batches", nargs="+", type=int, default=[128, 256, 512, 1024])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    results = sweep(torch.device("cuda"), args.output, args.preset, args.batches, args.simulations,
                    args.update_batches, args.repeats)
    if not results["search"] or not results["updates"]:
        raise SystemExit("本组未完成有效的搜索与更新测速，详见 JSON")
