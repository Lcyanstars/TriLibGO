"""Fixed-network, forward-in-time calibration check on archived tensor self-play."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from python.rl.tensor_game import TensorGame
from python.tools.audit_transfer import load_net, load_tensor


@torch.no_grad()
def replay_round(z, game, row):
    game.set_komi(row["komi"])
    actions = load_tensor(z, f"actions_{row['iteration']}.pt")
    state = game.new(len(actions))
    history = []
    for move in actions.T:
        history.append(state)
        f = game.features(state)
        state = game.step(state, move, f.liberties)
    terminal = state[:, -3] >= 2
    known = terminal | game.certified(state)
    margin = game.ownership(state).sum(1) - game.komi
    if int(known.sum()) != row["colors"]["known"] or int(((margin > 0) & known).sum()) != row["colors"]["black_wins"]:
        raise ValueError("Recorded winners differ from replay")
    start = torch.zeros(len(actions), dtype=torch.long)
    count = row["opening_games"]["random"]
    if count:
        start[-count:] = row["random_plies"]
    return torch.stack(history), start, state[:, -2] - 1, known, terminal, margin


@torch.no_grad()
def collect(z, game, net, row):
    boards, start, last, known, _, margin = replay_round(z, game, row)
    rows = torch.arange(len(start))
    phases = []
    for t in (start, (start+last)//2, last):
        pos = boards[t, rows]
        f = game.features(pos)
        _, value = net.policy_value(f.planes, f.globals)
        phases.append(torch.stack((value, margin.sign()*pos[:, -4]), 1)[known])
    return torch.stack(phases)


def evaluate(train, test):
    results = {}
    for phase, fit, hold in zip(("first", "middle", "last"), train, test):
        # Fit one multiplicative slope with no color bias. The optimum is constrained to [0,1].
        x, y = fit.T
        slope = ((x*y).sum() / x.square().sum().clamp_min(1e-12)).clamp(0., 1.)
        v, y = hold.T
        error = (v-y).square()
        wrong = (v*y < 0) & (v.abs() > .9)
        results[phase] = dict(n=len(v), value_mse=error.mean().item(), shrunk_mse=((v*slope-y)**2).mean().item(),
                              slope=slope.item(), accuracy=(v*y > 0).float().mean().item(),
                              mean_abs=v.abs().mean().item(), confident_errors=int(wrong.sum()),
                              confident_error_share=(error[wrong].sum()/error.sum().clamp_min(1e-12)).item())
    return results


def run(archive, reference, fit_rounds, holdout_rounds):
    with ZipFile(archive) as z:
        settings = json.loads(z.read("settings.json"))
        if not settings.get("liberty_planes") or not settings.get("mixed_openings"):
            raise ValueError("Expected a mixed-opening tensor baseline with komi features")
        records = {r["iteration"]: r for r in map(json.loads, z.read("metrics.jsonl").splitlines())}
        net = load_net(z, f"model_{reference}.pt")
        game = TensorGame(settings["side"], torch.device("cpu"), liberty_planes=True)
        data = []
        for i in range(reference+1, reference+1+fit_rounds+holdout_rounds):
            if i not in records:
                raise ValueError(f"Missing self-play round {i}")
            data.append(collect(z, game, net, records[i]))
        return evaluate(torch.cat(data[:fit_rounds], dim=1), torch.cat(data[fit_rounds:], dim=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--reference", type=int, default=15)
    parser.add_argument("--fit-rounds", type=int, default=2)
    parser.add_argument("--holdout-rounds", type=int, default=3)
    args = parser.parse_args()
    if min(args.fit_rounds, args.holdout_rounds) < 1:
        parser.error("Use at least one round in each split")
    torch.set_num_threads(2)
    print(json.dumps(run(args.archive, args.reference, args.fit_rounds, args.holdout_rounds), indent=2))
