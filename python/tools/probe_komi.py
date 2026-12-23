"""Measure black-perspective value sensitivity on fixed positions from saved games."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from python.rl.config import ModelConfig
from python.rl.tensor_distill import MaskedStudent
from python.rl.tensor_game import TensorGame
from python.tools.audit_transfer import load_net, load_tensor


KOMI = (0.5, 4.5, 5.5, 9.5, 10.5, 11.5, 12.5, 15.5)


def positions(game, actions, mid):
    states = game.new(len(actions))
    yield 0, states[:1]
    for ply, moves in enumerate(actions.T[:mid + 1], 1):
        states = game.step(states, moves, game.features(states).liberties)
        if ply in (8, 9, mid, mid + 1):
            yield ply, states[states[:, -3] < 2]


def probe(game, states, model, name, ply):
    previous = None
    for komi in KOMI:
        features = game.features(states, torch.tensor(komi))
        _, value = model.policy_value(features.planes, features.globals)
        black = value.flatten() * states[:, -4]
        row = dict(model=name, ply=ply, positions=len(states), komi=komi,
                   mean_black_value=round(black.mean().item(), 6),
                   increases=None, decreases=None, sign_flips=None)
        if previous is not None:
            delta = black - previous
            row.update(increases=int((delta > 1e-5).sum()), decreases=int((delta < -1e-5).sum()),
                       sign_flips=int((black.sign() != previous.sign()).sum()))
        previous = black
        yield row


@torch.no_grad()
def sweep(teacher, student, cold):
    config = ModelConfig(**json.loads(student.read("settings.json"))["model"])
    masked = MaskedStudent(config)
    masked.load_state_dict(load_tensor(student, "student.pt"))
    for side, archive, iteration, mid, models in [
        (3, teacher, 240, 40, {"teacher": load_net(teacher, "model_240.pt"), "masked": masked.eval()}),
        (5, cold, 20, 120, {"transfer": load_net(student, "student.pt"), "cold": load_net(cold, "model_20.pt")}),
    ]:
        game = TensorGame(side, torch.device("cpu"), liberty_planes=True)
        actions = load_tensor(archive, f"actions_{iteration}.pt")[:128]
        for ply, states in positions(game, actions, mid):
            if len(states):
                for name, net in models.items():
                    yield from probe(game, states, net, name, ply)


@torch.no_grad()
def windows(teacher):
    """Measure changes to the same two predictions around every five-round switch."""
    game = TensorGame(3, torch.device("cpu"), liberty_planes=True)
    metrics = {row["iteration"]: row for row in map(json.loads, teacher.read("metrics.jsonl").splitlines())}
    actions = load_tensor(teacher, "actions_240.pt")
    state = game.new(len(actions))
    for moves in actions.T[:12]:
        state = game.step(state, moves, game.features(state).liberties)
    states = torch.cat([state, state])
    komi = torch.tensor([11.5, 12.5]).repeat_interleave(len(state))[:, None]
    f = game.features(states, komi)
    for end in range(180, 241, 5):
        model = load_net(teacher, f"model_{end}.pt")
        _, value = model.policy_value(f.planes, f.globals)
        low, high = value.reshape(2, -1)
        rows = [metrics[r] for r in range(end - 4, end + 1)]
        assert len({r["komi"] for r in rows}) == 1
        yield dict(start=end-4, end=end, train_komi=rows[0]["komi"],
                   black_wins=sum(r["colors"]["black_wins"] for r in rows),
                   known=sum(r["colors"]["known"] for r in rows),
                   unresolved=sum(r["colors"]["unresolved"] for r in rows),
                   black_value_11_5=round(low.mean().item(), 6),
                   black_value_12_5=round(high.mean().item(), 6),
                   sign_flips=int((low.sign() != high.sign()).sum()))


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "student", "cold", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with ZipFile(args.teacher) as teacher, ZipFile(args.student) as student, ZipFile(args.cold) as cold:
        rows = list(sweep(teacher, student, cold))
        save(args.output.with_name(args.output.stem + "-windows.csv"), list(windows(teacher)))
    save(args.output, rows)
