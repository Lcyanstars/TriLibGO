"""Separate repeat-to-repeat target variation from mean search improvement on CPU."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import json

import torch

from python.rl.tensor_game import TensorGame
from python.rl.tensor_search import TensorSearch
from python.tools.audit_transfer import load_net
from python.tools.probe_value_calibration import replay_round


def divergence(p, q):
    return (p * (p.clamp_min(1e-30).log() - q.clamp_min(1e-30).log())).sum(-1)


def summary(prior, targets):
    mean = targets.mean(0)
    total = divergence(targets, prior).mean()
    variation = divergence(targets, mean).mean()
    shift = divergence(mean, prior).mean()
    if not torch.isclose(total, shift + variation, atol=1e-6):
        raise ValueError("KL decomposition failed")
    top = targets.argmax(-1)
    i, j = torch.triu_indices(len(top), len(top), 1)
    return dict(kl=total.item(), variation=variation.item(), mean_shift=shift.item(),
                repeat_top1=(top[i] == top[j]).float().mean().item())


@torch.no_grad()
def run(archive, count=12, repeats=4):
    game = TensorGame(5, torch.device("cpu"), liberty_planes=True)
    with ZipFile(archive) as z:
        net = load_net(z, "model_15.pt")
        row = next(r for r in map(json.loads, z.read("metrics.jsonl").splitlines()) if r["iteration"] == 20)
        hist, start, last, *_ = replay_round(z, game, row)
    g = torch.Generator().manual_seed(7346)
    rows = torch.randperm(len(last), generator=g)[:count]
    if len(rows) != count or (last[rows] - start[rows] < 12).any():
        raise ValueError("Need enough distinct games and non-forced positions")
    times = torch.stack([start + 8, (start+last)//2, last - 4])
    states = hist[times[:, rows], rows].flatten(0, 1)
    # The same Gumbels are used for both budgets, independent across repetitions.
    noise = -torch.empty(repeats, len(states), game.n+1).exponential_(generator=g).log()
    results = {}
    for budget in (64, 128):
        engine = TensorSearch(game, net, budget, root_candidates=16, rescale_q=True)
        prior = engine.masked_policy_value(game.features(states))[0].softmax(1)
        targets = []
        for i, n in enumerate(noise):
            outputs = [engine.decide(s, a).target for s, a in zip(states.split(6), n.split(6))]
            targets.append(torch.cat(outputs))
            print(budget, i+1, flush=True)
        phases = torch.stack(targets).split(count, 1)
        results[budget] = {k: summary(p, t) for k, p, t in
                           zip(("early", "middle", "late"), prior.split(count), phases)}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    print(json.dumps(run(args.archive), indent=2))
