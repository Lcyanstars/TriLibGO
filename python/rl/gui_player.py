"""Local tensor-search opponents for the Qt desktop app."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from .config import ModelConfig
from .model import build_model
from .tensor_game import TensorGame
from .tensor_search import TensorSearch


def make_player(weights: Path, side: int = 3) -> TensorSearch:
    if side == 5:
        config = ModelConfig(architecture="transformer", board_side=5, channels=256,
                             residual_blocks=3, global_feature_count=9, action_size=151,
                             boundary_features=True)
        komi, simulations, roots = 4.5, 128, 16
    elif side == 3:
        config = ModelConfig(architecture="honeycomb", board_side=3, channels=64,
                             residual_blocks=6, global_feature_count=9, action_size=55)
        komi, simulations, roots = 11.5, 64, 8
    else:
        raise ValueError("Expected a side 3 or side 5 opponent")
    game = TensorGame(side, torch.device("cpu"), komi, liberty_planes=True)
    model = build_model(config, liberty_planes=True)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return TensorSearch(game, model.eval(), simulations=simulations, root_candidates=roots, rescale_q=True)


@torch.inference_mode()
def reply(player: TensorSearch, moves: list[int]) -> int:
    # A complete history makes undo and restarting mid-search independent of the worker.
    game = player.game
    state = game.new(1)
    for ply, action in enumerate(moves):
        features = game.features(state)
        if type(action) is not int or not 0 <= action <= game.n or not features.legal[0, action]:
            raise ValueError(f"Illegal move at turn {ply + 1}")
        state = game.step(state, torch.tensor([action]), features.liberties)
    if state[0, -3] >= 2:
        raise ValueError("Game already finished")
    decision = player.decide(state, torch.zeros(1, game.n + 1))
    return int(decision.action.item())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--side", type=int, choices=(3, 5), default=3)
    args = parser.parse_args()
    torch.set_num_threads(3 if args.side == 5 else 1)
    player = make_player(args.weights, args.side)
    budget = sum(width * visits for width, visits in player.stages)
    print(json.dumps(dict(ready=True, side=args.side, komi=player.game.komi, simulations=budget)), flush=True)
    for line in sys.stdin:
        response = {}
        try:
            request = json.loads(line)
            response["id"] = request["id"]
            response["action"] = reply(player, request["moves"])
        except (KeyError, ValueError, RuntimeError, TypeError) as error:
            response["error"] = str(error)
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
