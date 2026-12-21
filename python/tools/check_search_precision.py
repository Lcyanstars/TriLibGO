"""Compare FP32 and FP16 search on the same saved self-play positions."""

import argparse
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import statistics
import time
from zipfile import ZipFile

import torch

from python.rl.config import ModelConfig, action_size_for_side
from python.rl.model import HoneycombNet
from python.rl.tensor_game import TensorGame
from python.rl.tensor_search import TensorSearch
from python.rl.tensor_train import live_positions, sync


def sample_states(game, actions):
    """Pick three live decisions per game, excluding post-game padding."""
    batch = actions.shape[0]
    state = game.new(batch)
    states = []
    for move in actions.T:
        f = game.features(state)
        if not (f.legal.gather(1, move[:, None]).flatten() | (state[:, -3] >= 2)).all():
            raise ValueError("Illegal action in saved trajectory")
        states.append(state)
        state = game.step(state, move, f.liberties)
    return live_positions(torch.stack(states))


@torch.no_grad()
def compare(game, model, states, simulations, batch, seed, root_candidates=8):
    full = TensorSearch(game, model, simulations, rescale_q=game.liberty_planes,
                        root_candidates=root_candidates)
    half = TensorSearch(game, deepcopy(model).half(), simulations, rescale_q=game.liberty_planes,
                        root_candidates=root_candidates)
    rng = torch.Generator(device=game.device).manual_seed(seed)
    for mode in ("selfplay", "evaluation"):
        for phase, positions in states.items():
            noise = torch.zeros(len(positions), game.n + 1, device=game.device)
            if mode == "selfplay":
                noise.exponential_(generator=rng).log_().neg_()
            differences, distances = [], []
            for x, g in zip(positions.split(batch), noise.split(batch)):
                a = full.decide(x, g)
                b = half.decide(x, g)
                legal = game.features(x).legal
                for decision in (a, b):
                    if not legal.gather(1, decision.action[:, None]).all():
                        raise ValueError("Search returned an illegal move")
                    torch.testing.assert_close(decision.target.sum(1), torch.ones_like(g[:, 0]))
                differences.append(a.action != b.action)
                distances.append((a.target - b.target).abs().sum(1) / 2)
            tv = torch.cat(distances)
            yield dict(mode=mode, phase=phase, samples=len(positions),
                       different=int(torch.cat(differences).sum()), mean_tv=float(tv.mean()),
                       p95_tv=float(tv.quantile(.95)), max_tv=float(tv.max()))


@torch.no_grad()
def sweep_batches(game, model, states, simulations, seed, sizes=(256, 512, 1024), root_candidates=8):
    """Replay identical decisions in rotating order. Time search only."""
    if any(len(states) % n for n in sizes):
        raise ValueError("The sample count must be divisible by each batch size")
    search = TensorSearch(game, model, simulations, rescale_q=game.liberty_planes,
                          root_candidates=root_candidates)
    rng = torch.Generator(device=game.device).manual_seed(seed)
    noise = -torch.empty(len(states), game.n + 1, device=game.device).exponential_(generator=rng).log()
    search.decide(states[:32], noise[:32])
    reference = None
    rates = {size: [] for size in sizes}
    for trial in range(len(sizes)):
        for batch in sizes[trial:] + sizes[:trial]:
            sync(game.device)
            start = time.perf_counter()
            choices = [search.decide(x, g) for x, g in zip(states.split(batch), noise.split(batch))]
            sync(game.device)
            seconds = time.perf_counter() - start
            moves = torch.cat([c.action for c in choices])
            probs = torch.cat([c.target for c in choices])
            if reference is None:
                reference = moves, probs
            rates[batch].append(len(states) / seconds)
            yield dict(trial=trial + 1, batch=batch, positions=len(states), seconds=seconds,
                       rate=rates[batch][-1], median=statistics.median(rates[batch]),
                       different=int((moves != reference[0]).sum()),
                       max_tv=float((probs - reference[1]).abs().sum(1).max() / 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--simulations", type=int, help="Defaults to the archived search budget")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--batch-sweep", action="store_true",
                        help="Time FP32 on 1024 saved midgames in batches of 256, 512 and 1024.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    with ZipFile(args.archive) as archive:
        cfg = json.loads(archive.read("settings.json"))
        side, iteration = cfg["side"], cfg["iterations"]
        roots = cfg.get("root_candidates", 8)
        if args.simulations is None:
            args.simulations = cfg.get("simulations", 64)
        komi = cfg["komi"]
        if cfg.get("auto_komi"):
            komi = json.loads(archive.read("metrics.jsonl").splitlines()[-1])["komi"]
        game = TensorGame(side, device, komi, liberty_planes=cfg.get("liberty_planes", False))
        shape = (ModelConfig(**cfg["model"]) if "model" in cfg else
                 ModelConfig(architecture="honeycomb", board_side=side, channels=64,
                             residual_blocks=4, action_size=action_size_for_side(side)))
        model = HoneycombNet(shape, liberty_planes=game.liberty_planes)
        model.load_state_dict(torch.load(BytesIO(archive.read(f"model_{iteration}.pt")),
                                         map_location="cpu", weights_only=True))
        trajectories = []
        for i in range(iteration, cfg.get("start_round", 0), -1):
            trajectories.append(torch.load(BytesIO(archive.read(f"actions_{i}.pt")),
                                           map_location=device, weights_only=True))
            if not args.batch_sweep or sum(len(a) for a in trajectories) >= 1024:
                break
    actions = torch.cat(trajectories[::-1])
    model.to(device).eval()
    if args.batch_sweep:
        if len(actions) < 1024:
            raise ValueError("At least 1024 games required for the batch sweep")
        middle = sample_states(game, actions[-1024:])["middle"]
        rows = sweep_batches(game, model, middle, args.simulations, args.seed, root_candidates=roots)
    else:
        rows = compare(game, model, sample_states(game, actions), args.simulations, args.batch, args.seed, roots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(archive=args.archive.name, iteration=iteration, seed=args.seed, device=str(device),
                  simulations=args.simulations, root_candidates=roots,
                  batch=None if args.batch_sweep else args.batch,
                  threads=torch.get_num_threads(), torch=torch.__version__, rows=[])
    for row in rows:
        print(row, flush=True)
        result["rows"].append(row)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
