"""Estimate transformer work for one batch of tensor search from a side-five sweep ZIP.

Run with python -m python.tools.tensor_operator_cost <profile.zip>.
Counts logical FP16 activation accesses, not hardware transactions or elapsed time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from python.rl.config import ModelConfig
from python.rl.model import build_model
from python.rl.tensor_game import TensorGame
from python.rl.tensor_search import TensorSearch


@torch.no_grad()
def analyze(report):
    """Validate model dimensions with a one-board CPU forward, then scale by search stages."""
    cfg = ModelConfig(**report["model"])
    if cfg.architecture != "transformer" or report["inference"] != "float16":
        raise ValueError("Expected an FP16 transformer sweep")
    measured = report["reference"]
    games, sims = measured["games"], measured["simulations"]
    game = TensorGame(cfg.board_side, torch.device("cpu"), liberty_planes=True)
    model = build_model(cfg, liberty_planes=True).eval()
    if sum(p.numel() for p in model.parameters()) != report["parameters"]:
        raise ValueError("Model no longer matches the measured parameter count")
    search = TensorSearch(game, model, sims, root_candidates=report["root_candidates"])
    batches = [(games, 1)] + [(games * width, visits) for width, visits in search.stages]
    positions = sum(size * calls for size, calls in batches)
    if positions != games * (1 + sims):
        raise ValueError("Unexpected search schedule")
    components = report["components"]
    if sum(calls for _, calls in batches) != components["calls"]["network"]:
        raise ValueError("Measured network calls disagree with the current search schedule")

    # Count the actual linear layers used by policy_value. Training heads are skipped.
    linear = {}

    def count(module, inputs, output):
        linear[module] = 2 * inputs[0].numel() * output.shape[-1]

    handles = [m.register_forward_hook(count) for m in model.modules()
               if isinstance(m, torch.nn.Linear)]
    try:
        f = game.features(game.new(1))
        model.policy_value(f.planes, f.globals)
    finally:
        for handle in handles:
            handle.remove()

    n = game.n
    inner = [layer for block in model.blocks for layer in block.layers]
    d = sum(layer.qkv.in_features for layer in inner)
    h = sum(layer.down.in_features for layer in inner)
    attention = 4 * n * n * d  # Q K^T and softmax(Q K^T) V, excluding softmax itself
    ffn = sum(linear[layer.gate_up] + linear[layer.down] for layer in inner)
    flops = dict(attention_products=attention, swiglu_projections=ffn,
                 other_linear=sum(linear.values()) - ffn)
    total = sum(flops.values())
    # For Q or K, split-half RoPE reads/writes 4d in multiplications, 3d in
    # add/sub, 2d in concatenation. A fused kernel needs 2d. Omit tiny trig tables.
    saved = dict(rope_qk=14 * d, rope_qkv_copying_v=12 * d,
                 swiglu_pointwise=2 * h, swiglu_including_projection=6 * h,
                 residual_norm_one_read=2 * d + len(model.blocks) * cfg.channels)
    trace = components["median_ms"]
    row = next(r for r in report["search"] if (r["games"], r["simulations"]) == (games, sims))
    result = dict(preset=report["preset"], positions=positions, batches_and_calls=batches,
                  flops_per_position=flops, total_flops_per_position=total,
                  search_batch_tflop=positions * total / 1e12,
                  network_effective_tflops=positions * total / trace["network"] / 1e9,
                  logical_gb_saved_per_batch={k: v * n * positions * 2 / 1e9 for k, v in saved.items()})
    # Use the uninstrumented search median, with the network share from the component trace.
    share = trace["network"] / trace["total"]
    result["hands_per_second_if_network_20pct_faster"] = row["scheduled_per_s"] / (1 - share + share / 1.2)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ZipFile(args.archive) as archive:
        for name in sorted(archive.namelist()):
            if name.endswith(".json"):
                report = json.loads(archive.read(name))
                if report.get("model", {}).get("architecture") == "transformer" and report.get("components"):
                    print(json.dumps(analyze(report), indent=2))


if __name__ == "__main__":
    main()
