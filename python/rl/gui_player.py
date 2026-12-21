"""Local side-three tensor-search opponent for the Qt desktop app."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from .config import ModelConfig
from .model import HoneycombNet
from .tensor_game import TensorGame
from .tensor_search import TensorSearch


def make_player(weights: Path) -> TensorSearch:
    game = TensorGame(3, torch.device("cpu"), 11.5, liberty_planes=True)
    config = ModelConfig(architecture="honeycomb", board_side=3, channels=64,
                         residual_blocks=6, global_feature_count=9, action_size=55)
    model = HoneycombNet(config, liberty_planes=True)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return TensorSearch(game, model.eval(), simulations=64, rescale_q=True)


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
    torch.set_num_threads(1)
    player = make_player(Path(sys.argv[1]))
    print(json.dumps({"ready": True}), flush=True)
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