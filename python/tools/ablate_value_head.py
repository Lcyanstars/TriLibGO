"""CPU ablation on fixed transfer self-play positions, split by complete games."""
import argparse
import copy
import json
from pathlib import Path
from zipfile import ZipFile

import torch
import torch.nn.functional as F

from python.rl.tensor_game import TensorGame
from python.tools.audit_transfer import load_net
from python.tools.probe_value_calibration import replay_round


@torch.no_grad()
def extract(z, game, net, row, bins=12):
    history, start, last, known, terminal, margin = replay_round(z, game, row)
    # One random position per equal-length stratum per game. No game overlaps splits.
    rng = torch.Generator().manual_seed(7320 + row["iteration"])
    fractions = (torch.arange(bins) + torch.rand(len(start), bins, generator=rng)) / bins
    ply = start[:, None] + ((last - start + 1)[:, None] * fractions).long()
    positions = history[ply, torch.arange(len(start))[:, None]][known].flatten(0, 1)
    features = []
    for batch in positions.split(64):
        f = game.features(batch)
        features.append(net._encode(f.planes, f.globals).mean(1))
    signed = positions[:, -4] * margin[known].repeat_interleave(bins)
    return torch.cat(features), signed, terminal[known].repeat_interleave(bins)


def dataset(archive, bins=12):
    with ZipFile(archive) as z:
        settings = json.loads(z.read("settings.json"))
        net = load_net(z, "model_15.pt")
        game = TensorGame(settings["side"], torch.device("cpu"), liberty_planes=True)
        rows = {r["iteration"]: r for r in map(json.loads, z.read("metrics.jsonl").splitlines())}
        data = []
        for i in range(16, 21):
            data.append(extract(z, game, net, rows[i], bins))
            print("R", i, len(data[-1][0]), flush=True)
    return net.pooled, [tuple(map(torch.cat, zip(*part))) for part in (data[:2], data[2:])]


def objective(out, margin, terminal, mode):
    _, raw, score = out.unbind(1)
    y = margin.sign()
    mse = (raw.tanh() - y).square()
    bce = F.binary_cross_entropy_with_logits(2 * raw, (1 + y) / 2, reduction="none")
    value = {"mse": mse, "bce": bce, "mix": .5 * (mse + bce),
             "mse_only": mse, "bce2": 2 * bce}[mode]
    aux = F.smooth_l1_loss(score / 12, margin / 12, reduction="none")
    return (value + (0. if mode == "mse_only" else .25) * terminal * aux).mean()


def fit(head, data, mode, order, lr):
    x, margin, terminal = data
    head = copy.deepcopy(head)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=.01)
    for batch in order:
        opt.zero_grad(set_to_none=True)
        objective(head(x[batch]), margin[batch], terminal[batch], mode).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        opt.step()
    return head


@torch.no_grad()
def metrics(head, data, bins):
    x, margin, terminal = data
    y = margin.sign()
    _, u, score = head(x).unbind(1)
    v = u.tanh()
    mse = (v - y).square().view(-1, bins)
    return dict(mse=mse.mean(), mid=mse[:, bins//3:2*bins//3].mean(),
                nll=F.softplus(-2*y*u).mean(), acc=(v*y > 0).float().mean(),
                high_wrong=((v*y < 0) & (v.abs() > .9)).float().mean(),
                score_mae=(score-margin).abs()[terminal].mean()), mse.mean(1)


@torch.no_grad()
def calibration_controls(head, data, bins=12):
    """Fit one global scale by NLL on training games, without phase or future features."""
    train, test = data
    raw = head(train[0])[:, 1]
    y = train[1].sign()
    scales = torch.arange(1, 201, dtype=raw.dtype) / 100
    controls = {}
    for name, logits in (("value", raw), ("score", head(train[0])[:, 2] / 12)):
        nll = F.softplus(-2 * scales[:, None] * logits * y).mean(1)
        scale = scales[nll.argmin()]

        def scaled(x):
            out = head(x)
            out[:, 1] = scale * (out[:, 1] if name == "value" else out[:, 2] / 12)
            return out

        stats, _ = metrics(scaled, test, bins)
        controls[name] = dict(scale=scale.item(), **{k: float(v) for k, v in stats.items()})
    return controls


def batches(size, seed, epochs):
    g = torch.Generator().manual_seed(seed)
    return torch.cat([torch.randperm(size, generator=g) for _ in range(epochs)]).split(128)


def extended(head, data, bins=12):
    """Check fixed step budgets and unintended changes to the shared pass logit."""
    train, test = data
    results = {}
    with torch.no_grad():
        initial_pass = head(test[0])[:, 0]
    for lr in (.00015, .0006):
        for mode in ("mse", "bce"):
            stats = []
            for seed in (72, 73, 74, 75, 76):
                order = batches(len(train[0]), seed, 16)
                h = fit(head, train, mode, order, lr)
                row, _ = metrics(h, test, bins)
                with torch.no_grad():
                    delta = h(test[0])[:, 0] - initial_pass
                    row.update(pass_mae=delta.abs().mean(), pass_shift=delta.mean())
                stats.append(row)
            results[f"{lr}_{mode}"] = {k: torch.stack([r[k] for r in stats]).mean().item() for k in stats[0]}
    return results


def compare(head, data, bins=12):
    train, test = data
    base, _ = metrics(head, test, bins)
    results = {"untrained": {k: float(v) for k, v in base.items()}}
    results.update(calibration_controls(head, data, bins))
    rng = torch.Generator().manual_seed(3621)
    resample = torch.randint(len(test[0]) // bins, (2000, len(test[0]) // bins), generator=rng)
    for lr in (.00015, .0006):
        runs = {}
        for seed in (72, 73, 74, 75, 76):
            order = batches(len(train[0]), seed, 4)
            for mode in ("mse", "bce", "mix", "mse_only", "bce2"):
                h = fit(head, train, mode, order, lr)
                runs.setdefault(mode, []).append(metrics(h, test, bins))
        for mode, records in runs.items():
            stats = {k: torch.stack([r[k] for r, _ in records]).mean().item() for k in base}
            diff = torch.stack([a-b for (_, a), (_, b) in zip(records, runs["mse"])])
            stats.update(delta=diff.mean().item(), favorable_seeds=int((diff.mean(1) < 0).sum()),
                         paired_ci=diff.mean(0)[resample].mean(1).quantile(torch.tensor([.025, .975])).tolist())
            results[f"{lr}_{mode}"] = stats
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--extended", action="store_true", help="Compare MSE and BCE for 16 epochs")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    original, splits = dataset(args.archive)
    torch.set_num_threads(1)
    experiment = extended if args.extended else compare
    print(json.dumps(experiment(original, splits), indent=2))
