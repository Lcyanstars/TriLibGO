"""Compare Transformer inference kernels using equal weights and complete search graphs."""

import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
from statistics import median
import time
import traceback

import torch

from .config import ModelConfig
from .model import build_model
from .tensor_game import TensorGame
from .tensor_profile import compare, positions, timed_calls
from .tensor_search import TensorSearch
from .tensor_sweep import PRESETS
from .tensor_train import decision_fn, sync


def recommend(rows):
    """Require a 3% gain over the control and screen out numerically suspect variants."""
    control = rows[0]
    good = [r for r in rows if r["agreement"] >= .98 and r["mean_tv"] <= .002
            and r["speedup"] >= 1.03]
    return max(good, key=lambda r: r["speedup"], default=control)["mode"]


@torch.no_grad()
def check_outputs(reference, model, features):
    expected = reference.policy_value(features.planes, features.globals)
    actual = model.policy_value(features.planes, features.globals)
    torch.testing.assert_close(actual, expected, atol=.01, rtol=.01)
    return dict(logit_max_error=float((actual[0] - expected[0]).abs().max()),
                value_max_error=float((actual[1] - expected[1]).abs().max()))


@torch.no_grad()
def measure(game, control, state, noise, mode, sims, repeats):
    cuda = state.is_cuda
    start = time.perf_counter()
    model = deepcopy(control)
    if mode != "off":
        from .tensor_fusion import configure
        configure(model, mode)
    features = game.features(state)
    check = check_outputs(control, model, features)
    search = TensorSearch(game, model, sims, backend="triton" if cuda else "torch",
                          rescale_q=True, root_candidates=16)
    sync(state.device)
    init = time.perf_counter() - start
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    decide = decision_fn(search, len(state), cuda)
    sync(state.device)
    setup = time.perf_counter() - start
    samples = timed_calls(state.device, lambda: decide(state, noise), repeats)
    ms = median(samples)
    row = dict(mode=mode, validation_seconds=init, setup_seconds=setup, samples_ms=samples, ms=ms,
               hands_per_second=len(state) * 1000 / ms, **check)
    if cuda:
        row.update(allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                   reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    out = decide(state, noise)
    if not features.legal.gather(1, out.action[:, None]).all():
        raise RuntimeError("Illegal move in search")
    torch.testing.assert_close(out.next_state, game.step(state, out.action, features.liberties))
    torch.testing.assert_close(out.target.sum(1), torch.ones_like(out.target[:, 0]), atol=1e-5, rtol=1e-5)
    saved = (out.action.clone(), out.target.clone())

    # Reload learned frequencies after capture. Same graph must now see the new tables.
    updated = deepcopy(control)
    for block in updated.blocks:
        for layer in block.layers:
            layer.frequency.add_(.25)
    model.load_state_dict(updated.state_dict())
    row["after_reload"] = check_outputs(updated, model, features)
    replay = decide(state, noise)
    eager = search.decide(state, noise)
    torch.testing.assert_close(replay, eager, atol=1e-5, rtol=1e-5)
    if mode in ("rope", "combined", "all"):
        for block in model.blocks:
            for layer in block.layers:
                phase = (model.xy @ layer.frequency).view_as(layer.rope_cos)
                torch.testing.assert_close(layer.rope_cos, phase.cos())
                torch.testing.assert_close(layer.rope_sin, phase.sin())
    return row, saved


def run(device, output, preset, games, sims, repeats, modes=("off", "rope", "gate", "combined", "all")):
    if not modes or modes[0] != "off" or min(games, repeats) < 1:
        raise ValueError("Positive games/repeats and an unfused control are required")
    torch.manual_seed(37)
    arch, width, blocks = PRESETS[preset]
    game = TensorGame(5, device, 5.5, liberty_planes=True)
    cfg = ModelConfig(architecture=arch, board_side=5, channels=width, residual_blocks=blocks,
                      global_feature_count=9, action_size=151)
    model = build_model(cfg, liberty_planes=True).to(device).eval().requires_grad_(False)
    cuda = device.type == "cuda"
    if cuda:
        model.half()
    state, noise = positions(game, max(1024, games) if cuda else games, 38)
    output.parent.mkdir(exist_ok=True, parents=True)
    report = dict(preset=preset, games=games, simulations=sims, repeats=repeats,
                  gpu=torch.cuda.get_device_name() if cuda else None, torch=torch.__version__,
                  cuda=torch.version.cuda, rows=[], errors={})
    for mode in modes:
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        print(f"{preset} / {mode}", flush=True)
        try:
            row, outputs = measure(game, model, state[:games], noise[:games], mode, sims, repeats)
            if mode == "off":
                reference, baseline = outputs, row["ms"]
            row.update(speedup=baseline / row["ms"], **compare(reference, *outputs))
            report["rows"].append(row)
            report["recommended"] = recommend(report["rows"])
            print(f"{row['hands_per_second']:.1f} 手/秒  {row['speedup']:.3f}x  "
                  f"动作一致 {row['agreement']:.2%}  策略 TV {row['mean_tv']:.6f}", flush=True)
        except Exception:
            report["errors"][mode] = traceback.format_exc()
            print(report["errors"][mode], flush=True)
            if mode == "off":
                raise
        finally:
            output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(f"{preset} 建议 fusion = {report['recommended']}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preset", choices=("small", "base", "large"), default="small")
    parser.add_argument("--games", type=int, default=128)
    parser.add_argument("--simulations", type=int, choices=(64, 128, 256), default=128)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    run(torch.device("cuda"), args.output, args.preset, args.games, args.simulations, args.repeats)
