"""CPU-only controlled auxiliary training probes on saved self-play trajectories."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from torch import nn
import torch.nn.functional as F

from python.rl.config import ModelConfig
from python.rl.model import HoneycombNet
from python.rl.tensor_game import TensorGame


def replay(archive, rounds=None):
    """Yield verified time-major states before moves and the final position."""
    with ZipFile(archive) as z:
        cfg = json.loads(z.read("settings.json"))
        metrics = [json.loads(line) for line in z.read("metrics.jsonl").splitlines()]
        game = TensorGame(cfg["side"], torch.device("cpu"), cfg["komi"], liberty_planes=True)
        for r in metrics[:rounds]:
            game.set_komi(r.get("komi", cfg["komi"]))
            data = z.read(f"actions_{r['iteration']}.pt")
            moves = torch.load(BytesIO(data), map_location="cpu", weights_only=True).T
            state = game.new(moves.shape[1])
            states = []
            for action in moves:
                f = game.features(state)
                if not ((state[:, -3] >= 2) | f.legal.gather(1, action[:, None]).flatten()).all():
                    raise ValueError("Illegal move in archive")
                states.append(state)
                state = game.step(state, action, f.liberties)
            ended = state[:, -3] >= 2
            known = ended | game.certified(state)
            if int(ended.sum()) != r["double_pass"] or int((~known).sum()) != r["unresolved_caps"]:
                raise ValueError("Replay disagrees with archived results")
            yield game, r["iteration"], torch.stack(states), moves, state, known


def chain_sizes(board):
    ids = board.abs()
    sizes = board.new_zeros(len(board), board.size(1) + 1)
    sizes.scatter_add_(1, ids, (ids != 0).long())
    return sizes.gather(1, ids)


def dataset(archive, rounds):
    parts = []
    offset = 0
    for game, iteration, states, moves, final, known in replay(archive, rounds):
        # Fixed plies prevent the sample time from encoding the length of a game.
        times = torch.arange(12, len(states), 19)
        t, row = torch.where(states[times, :, -3] < 2)
        ply = times[t]
        state = states[ply, row]
        f = game.features(state)
        size = chain_sizes(state[:, :game.n]).float().log1p() / 4
        owner = game.ownership(final)[row]
        margin = (owner.sum(1) - game.komi) * state[:, -4]
        parts.append(dict(x=torch.cat((f.planes, size[:, None]), 1), g=f.globals, legal=f.legal,
                          action=moves[ply, row], owner=owner * state[:, -4, None], margin=margin,
                          known=known[row], ended=final[row, -3] >= 2, game_id=row + offset,
                          iteration=torch.full_like(row, iteration), ply=ply))
        offset += len(final)
    if not parts:
        raise ValueError("No recorded rounds to sample")
    return {key: torch.cat([p[key] for p in parts]) for key in parts[0]}


VARIANTS = {
    "basic": (False, False, False),
    "liberties": (True, False, False),
    "liberties_aux": (True, True, False),
    "liberties_aux_size": (True, True, True),
}


def train_probe(d, side, split, variant, seed, steps, batch):
    """Hold the architecture, optimizer, initialization and sampled rows fixed."""
    liberties, auxiliary, size = VARIANTS[variant]
    torch.manual_seed(seed)
    model = HoneycombNet(ModelConfig(board_side=side, channels=64, residual_blocks=6,
                                     global_feature_count=9), liberty_planes=True)
    model.stem = nn.Linear(13, 64)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    x = d["x"].clone()
    if not liberties:
        x[:, 6:12] = 0
    if not size:
        x[:, 12] = 0
    train = torch.where(d["iteration"] <= split)[0]
    test = torch.where(d["iteration"] > split)[0]
    if not len(train) or not len(test) or not d["known"][test].any():
        raise ValueError("Need training games and a disjoint test set with known outcomes")
    batches = train[torch.randint(len(train), (steps, batch))]

    def forward(idx):
        out = model(x[idx], d["g"][idx])
        logits = out.policy_logits.masked_fill(~d["legal"][idx], -1e9)
        # Archives contain sampled actions, not the original improved distributions.
        nll = F.cross_entropy(logits, d["action"][idx], reduction="none")
        mse = (out.value - d["margin"][idx].sign()).square()
        return out, nll, mse

    for idx in batches:
        out, nll, mse = forward(idx)
        objective = nll + mse * d["known"][idx]
        if auxiliary:
            own = (out.ownership - d["owner"][idx]).square().mean(1)
            score = F.smooth_l1_loss(out.score / 12, d["margin"][idx] / 12, reduction="none")
            objective = objective + d["ended"][idx] * (.5 * own + .25 * score)
        opt.zero_grad(set_to_none=True)
        objective.mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()

    model.eval()
    with torch.no_grad():
        outputs = [forward(idx) for idx in test.split(128)]
        nll = torch.cat([r[1] for r in outputs])
        mse = torch.cat([r[2] for r in outputs])
        values = torch.cat([r[0].value for r in outputs])
        known = d["known"][test]
        correct = values.sign() == d["margin"][test].sign()
        return dict(seed=seed, variant=variant, action_nll=float(nll.mean()),
                    value_mse=float(mse[known].mean()), accuracy=float(correct[known].float().mean()),
                    mse_by_ply={str(int(t)): float(mse[known & (d["ply"][test] == t)].mean())
                                for t in d["ply"][test][known].unique()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--split", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=[37, 71, 109])
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with ZipFile(args.archive) as z:
        side = json.loads(z.read("settings.json"))["side"]
    d = dataset(args.archive, args.rounds)
    train = d["iteration"] <= args.split
    result = dict(archive=args.archive.name, side=side, rounds=len(d["iteration"].unique()), split=args.split,
                  train_positions=int(train.sum()), test_positions=int((~train).sum()),
                  test_known=int((~train & d["known"]).sum()), train_games=len(d["game_id"][train].unique()),
                  test_games=len(d["game_id"][~train].unique()), steps=args.steps, batch=args.batch, rows=[])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    print(result, flush=True)
    for seed in args.seeds:
        for variant in VARIANTS:
            row = train_probe(d, side, args.split, variant, seed, args.steps, args.batch)
            print(row, flush=True)
            result["rows"].append(row)
            args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
