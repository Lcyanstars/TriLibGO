"""Play paired-komi games with one frozen tensor checkpoint on CPU."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from python.rl.config import ModelConfig
from python.rl.model import HoneycombNet
from python.rl.tensor_game import TensorGame
from python.rl.tensor_search import TensorSearch
from python.tools.export_tensor_replays import replay_rows, write_rows


@torch.inference_mode()
def mirror(archive, output, komis, openings=6, seed=73019, iteration=None):
    with ZipFile(archive) as z:
        cfg = json.loads(z.read("settings.json"))
        iteration = iteration or cfg["iterations"]
        model = HoneycombNet(ModelConfig(**cfg["model"]), liberty_planes=cfg["liberty_planes"])
        weights = torch.load(BytesIO(z.read(f"model_{iteration}.pt")), map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        model.eval()
    rows = []
    for komi in komis:
        game = TensorGame(cfg["side"], torch.device("cpu"), komi, liberty_planes=cfg["liberty_planes"])
        search = TensorSearch(game, model, cfg["simulations"], rescale_q=cfg["baseline"],
                              root_candidates=cfg.get("root_candidates", 8))
        rng = torch.Generator().manual_seed(seed)
        state = game.new(openings)
        zero = torch.zeros(openings, game.n + 1)
        actions = []
        for t in range(cfg["horizon"] or 2 * game.n):
            decision = search.decide(state, zero)
            if t < 4:
                # First game starts from an empty board. Reuse the same other
                # openings at each komi, matching the arena's sampling procedure.
                f = game.features(state)
                act = torch.rand(openings, game.n + 1, generator=rng).masked_fill(~f.legal, -1).argmax(1)
                act[0] = decision.action[0]
                state = game.step(state, act, f.liberties)
            else:
                act, state = decision.action, decision.next_state
            actions.append(act)
            if (state[:, -3] >= 2).all():
                break
        games, colors = replay_rows(cfg["side"], komi, torch.stack(actions, 1), f"mirror r{iteration} K{komi}")
        for i, record in enumerate(games):
            record.update(opening_plies=4 if i else 0, seed=seed, simulations=cfg["simulations"],
                          inference_dtype="float32")
        print(komi, colors, flush=True)
        rows.extend(games)
    write_rows(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--komi", type=float, nargs="+", default=[2.5, 9.5])
    parser.add_argument("--openings", type=int, default=6)
    parser.add_argument("--iteration", type=int)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    mirror(args.archive, args.output, args.komi, args.openings, iteration=args.iteration)
