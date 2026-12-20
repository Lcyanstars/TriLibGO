"""Counterfactual continuation of capped games under the final raw policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from python.rl.config import ExperimentConfig, _apply_updates
from python.rl.model import build_model
from python.rl.tensor_game import TensorGame
from python.rl.game import Stone
from python.rl.game_lifecycle import new_game_from_config
from python.tools.audit_endings import score_variants


@torch.inference_mode()
def continuations(archive, model, cfg, device, seed=37):
    tg = TensorGame(cfg.model.board_side, device, cfg.rules.komi, cfg.rules.opening_no_pass_moves)
    records = [json.loads(line) for n in sorted(archive.namelist())
               if n.startswith("selfplay/") and n.endswith(".jsonl") for line in archive.read(n).splitlines()]
    horizon = cfg.selfplay.max_moves
    s = tg.new(len(records))
    for t in range(horizon):
        actions = torch.tensor([g["moves"][t]["action"] if t < len(g["moves"]) else tg.n
                                for g in records], device=device)
        f = tg.features(s)
        if not (f.legal.gather(1, actions[:, None])[:, 0] | (s[:, -3] >= 2)).all():
            raise ValueError(f"Illegal move at turn {t + 1}")
        s = tg.step(s, actions, f.liberties)
    board = torch.tensor([g["final_board"] for g in records], device=device)
    original = tg.ownership(s)
    margins = original.sum(1) - tg.komi
    if not (torch.equal(s[:, :tg.n].sign(), (board == 1).long() - (board == 2).long())
            and torch.equal(margins, torch.tensor([g["score_margin_black_minus_white"] for g in records], device=device))):
        raise ValueError("Batched replay disagrees with original positions")
    cap = s[:, -3] < 2
    print("Capped boards", cap.sum().item(), flush=True)
    outputs = []
    test_state = new_game_from_config(cfg)
    for mode in ("policy", "greedy", "leader_pass"):
        rng = torch.Generator(device=device).manual_seed(seed)
        current = s
        for k in range(1, horizon + 1):
            f = tg.features(current)
            if mode != "greedy":
                logits = model(f.planes, f.globals).policy_logits
            else:
                captures = tg.captures(current, f.liberties).float()
                logits = torch.cat([captures, torch.zeros_like(captures[:, :1])], 1)
                logits += torch.rand(logits.shape, device=device, generator=rng)
            action = logits.masked_fill(~f.legal, -1e8).argmax(1)
            if mode == "leader_pass":
                action = torch.where(current[:, -4] * margins > 0, tg.n, action)
            current = tg.step(current, action, f.liberties)
            if k not in (8, 32, horizon):
                continue
            own = tg.ownership(current)
            diff = own.sum(1) - tg.komi
            flips = (diff * margins < 0) & cap
            summary = dict(mode=mode, extra=k, flips=int(flips.sum()), finished=int(((current[:, -3] >= 2) & cap).sum()),
                           mean_change=float((diff-margins).abs()[cap].mean()),
                           ownership_changes=float((own != original).float().sum(1)[cap].mean()),
                           flip_cases=[(records[j]["iteration"], records[j]["game_index"], float(diff[j]))
                                       for j in torch.where(flips)[0].tolist()])
            outputs.append(summary)
            print(str(summary)[:400], flush=True)
            if k == horizon:
                summary["final"] = [
                    dict(iteration=g["iteration"], game=g["game_index"], margin=float(d),
                         finished=bool(t), board=b)
                    for g, d, t, b in zip(records, diff.tolist(), (current[:, -3] >= 2).tolist(),
                                          current[:, :tg.n].sign().tolist())
                    if g["end_reason"] == "max_moves"
                ]
                for end in summary["final"]:
                    test_state.board = [Stone.BLACK if c == 1 else Stone.WHITE if c == -1 else Stone.EMPTY
                                        for c in end["board"]]
                    end["secure_margin"] = score_variants(test_state)["secure"]["margin"]
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("weights", type=Path, help="Pure model state dict for the final iteration")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    with ZipFile(args.archive) as z:
        cfg = _apply_updates(ExperimentConfig(), json.loads(z.read("config.json")))
        model = build_model(cfg.model).to(device).eval()
        model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
        result = continuations(z, model, cfg, device)
    args.weights.with_suffix(".continuation.json").write_text(json.dumps(result), encoding="utf-8")
