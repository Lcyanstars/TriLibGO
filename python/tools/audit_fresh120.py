"""Audit frozen side-five checkpoints on later games from the same fresh R120 run."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from python.rl.tensor_game import TensorGame
from python.tools.audit_transfer import load_net, load_tensor

CHECKPOINTS = (20, 60, 80, 100, 115)
PLIES = (40, 80, 110, 140)


def replay(archive, game):
    """One position per live, resolved game per phase. Alternate the side to move."""
    stats = {row["iteration"]: row for row in map(json.loads, archive.read("metrics.jsonl").splitlines())}
    batches = {t: [] for t in PLIES}
    for r in range(116, 121):
        row = stats[r]
        game.set_komi(row["komi"])
        actions = load_tensor(archive, f"actions_{r}.pt")
        state = game.new(len(actions))
        ids = torch.arange(len(actions))
        positions = {}
        for t, move in enumerate(actions.T):
            if t in batches or t - 1 in batches:
                positions[t] = state
            f = game.features(state)
            live = state[:, -3] < 2
            if not f.legal[ids[live], move[live]].all():
                raise ValueError(f"Illegal move at R{r}, ply {t + 1}")
            state = game.step(state, move, f.liberties)
        ended = state[:, -3] >= 2
        known = ended | game.certified(state)
        margin = game.ownership(state).sum(1) - game.komi
        colors = row["colors"]
        if (int(known.sum()) != colors["known"]
                or int(((margin > 0) & known).sum()) != colors["black_wins"]):
            raise ValueError(f"Replay disagrees with logged outcomes at R{r}")
        for t in PLIES:
            pos = torch.where((ids % 2 == 0)[:, None], positions[t], positions[t + 1])
            keep = (pos[:, -3] < 2) & known & (margin != 0)
            batches[t].append(tuple(x[keep] for x in (
                pos, torch.full_like(margin, game.komi), actions[ids, t + ids % 2],
                ended, margin.sign() * pos[:, -4], torch.full_like(ids, r))))
    return batches


def calibration(aligned, rounds):
    """Fit a contraction on two rounds, then measure it on the other three."""
    test = rounds >= 118
    fit = aligned[~test]
    scale = (fit.mean() / fit.square().mean().clamp_min(1e-12)).clamp(0, 1)
    return dict(scale=float(scale), test_games=int(test.sum()),
                test_mse=float((aligned[test] - 1).square().mean()),
                scaled_mse=float((scale * aligned[test] - 1).square().mean()))


@torch.inference_mode()
def compare(archive):
    game = TensorGame(5, torch.device("cpu"), liberty_planes=True)
    batches = replay(archive, game)
    models = {r: load_net(archive, f"model_{r}.pt") for r in CHECKPOINTS}
    rng = torch.Generator().manual_seed(73249)
    for t, batch in batches.items():
        pos, komi, actions, ended, result, rounds = (torch.cat(x) for x in zip(*batch))
        f = game.features(pos, komi[:, None])
        indices = torch.randint(len(pos), (5000, len(pos)), generator=rng)
        errors = {}
        for r, net in models.items():
            parts = [net(x, g) for x, g in zip(f.planes.split(32), f.globals.split(32))]
            value = torch.cat([p.value for p in parts])
            logits = torch.cat([p.policy_logits for p in parts])
            logp = logits.masked_fill(~f.legal, -1e9).log_softmax(1)
            aligned = value * result
            errors[r] = (aligned - 1).square()
            diff = errors[r] - errors[20]
            lo, hi = diff[indices].mean(1).quantile(torch.tensor([0.025, 0.975]))
            yield dict(checkpoint=r, ply=t, known=len(pos), double_pass=int(ended.sum()),
                       accuracy=float((aligned > 0).float().mean()), mse=float(errors[r].mean()),
                       delta_vs_20=float(diff.mean()), low=float(lo), high=float(hi),
                       confident=int((aligned.abs() > .9).sum()), confident_errors=int((aligned < -.9).sum()),
                       top1=float((logp.argmax(1) == actions).float().mean()),
                       nll=float(-logp.gather(1, actions[:, None]).mean()),
                       **calibration(aligned, rounds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with ZipFile(args.archive) as archive:
        rows = list(compare(archive))
    with args.output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
