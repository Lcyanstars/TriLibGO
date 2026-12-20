"""Paired games against reproducible, non-learning opponents."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import random

import torch

from .config import ExperimentConfig, action_size_for_side, load_experiment_config
from .eval import opening_position
from .game import Move, Stone
from .game_lifecycle import finalize_game
from .mcts import MCTS, SearchTask
from .model import build_model


@dataclass
class Outcome:
    color: Stone
    margin: float
    capped: bool


def play(search: MCTS, cfg: ExperimentConfig, color: Stone, opponent: str, seed: int) -> SearchTask[Outcome]:
    state = opening_position(cfg, seed)
    rng = random.Random(seed + 1_000_000)
    while not state.finished and len(state.move_history) < cfg.selfplay.max_moves:
        if state.to_play == color:
            if search.config.simulations:
                action = (yield from search.search(state)).best_action()
            else:
                logits, _, _, legal = (yield [state])[0]
                action = legal[int(logits[legal].argmax())]
            move = Move.pass_turn() if action == state.topology.vertex_count else Move.place(action)
        else:
            moves = state.legal_moves()
            if opponent == "greedy":
                captures = [state.capture_count_for_move(m.index) for m in moves]
                best = max(captures)
                moves = [m for m, n in zip(moves, captures) if n == best]
            move = rng.choice(moves)
        state.apply_move(move)
    final = finalize_game(state, cfg)
    margin = final.result.black - final.result.white
    return Outcome(color, margin if color == Stone.BLACK else -margin, final.end_reason == "max_moves")


def benchmark(model: torch.nn.Module, cfg: ExperimentConfig, opponent: str,
              pairs: int, simulations: int, seed: int) -> dict:
    if pairs < 1 or simulations < 0 or opponent not in ("random", "greedy"):
        raise ValueError("Invalid arena settings")
    search = MCTS(model, replace(cfg.mcts, simulations=simulations), next(model.parameters()).device,
                  cfg.model.input_history, root_noise_enabled=False)
    results = []
    for start in range(0, pairs, 8):
        tasks = [
            play(search, cfg, color, opponent, seed + i)
            for i in range(start, min(start + 8, pairs))
            for color in (Stone.BLACK, Stone.WHITE)
        ]
        results.extend(search.run_tasks(tasks))
    return {
        "opponent": opponent,
        "games": len(results),
        "wins_black": sum(r.color == Stone.BLACK and r.margin > 0 for r in results),
        "wins_white": sum(r.color == Stone.WHITE and r.margin > 0 for r in results),
        "draws": sum(r.margin == 0 for r in results),
        "mean_margin": sum(r.margin for r in results) / len(results),
        "capped_games": sum(r.capped for r in results),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, nargs="*", default=[])
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=90001)
    parser.add_argument("--simulations", type=int, default=0, help="Zero uses the raw legal policy.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = load_experiment_config(args.config)
    cfg.model.action_size = action_size_for_side(cfg.model.board_side)
    torch.manual_seed(cfg.seed)
    model = build_model(cfg.model).to(args.device).eval()
    for path in [None, *args.checkpoint]:
        if path:
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
        for opponent in ("random", "greedy"):
            report = benchmark(model, cfg, opponent, args.pairs, args.simulations, args.seed)
            print(json.dumps({"model": str(path or "untrained"), **report}), flush=True)
