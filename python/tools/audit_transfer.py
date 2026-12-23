"""Replay teacher matches and probe the unmasked student against the cold R20 on CPU."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from python.rl.config import ModelConfig
from python.rl.model import build_model
from python.rl.tensor_game import TensorGame
from python.rl.tensor_match import audit_match, checkpoint_match
from python.rl.tensor_search import TensorSearch
from python.rl.tensor_train import opening_probe


def load_tensor(archive, name):
    return torch.load(BytesIO(archive.read(name)), map_location="cpu", weights_only=True)


def load_net(archive, name):
    config = json.loads(archive.read("settings.json"))
    model = build_model(ModelConfig(**config["model"]), liberty_planes=True)
    model.load_state_dict(load_tensor(archive, name))
    return model.eval()


def replay(game, actions, summary):
    """Check legal moves, then count pairs only when both games were adjudicated."""
    state = game.new(len(actions))
    passes = 0
    for t, move in enumerate(actions.T):
        features = game.features(state)
        live = state[:, -3] < 2
        if not features.legal[live].gather(1, move[live, None]).all():
            raise ValueError(f"Illegal move at ply {t + 1}")
        if t < 20:
            passes += int((live & (move == game.n)).sum())
        state = game.step(state, move, features.liberties)
    known = (state[:, -3] >= 2) | game.certified(state)
    margin = game.ownership(state).sum(1) - game.komi
    margin[1::2] *= -1
    results = dict(wins=int((known & (margin > 0)).sum()), losses=int((known & (margin < 0)).sum()),
                   draws=int((known & (margin == 0)).sum()), unresolved=int((~known).sum()))
    if any(summary[key] != value for key, value in results.items()):
        raise ValueError(f"Replayed results disagree with saved results: {results}")
    complete = known.view(-1, 2).all(1)
    pairs = margin.sign().view(-1, 2)[complete].sum(1)
    return dict(**results, passes_first_20=passes, incomplete_pairs=int((~complete).sum()),
                pair_score_counts={str(i): int((pairs == i).sum()) for i in range(-2, 3)})


@torch.no_grad()
def audit(student, control, games):
    cpu = torch.device("cpu")
    teacher = TensorGame(3, cpu, json.loads(student.read("settings.json"))["komi"], liberty_planes=True)
    summaries = json.loads(student.read("matches.json"))
    report = {label: replay(teacher, load_tensor(student, f"match_{label}.pt"), summaries[label])
              for label in ("raw", "search")}
    game = TensorGame(5, cpu, 5.5, liberty_planes=True)
    nets = [load_net(student, "student.pt"), load_net(control, "model_20.pt")]
    report["probe"] = {label: opening_probe(game, model) for label, model in zip(("student", "cold"), nets)}
    engines = [TensorSearch(game, model, 128, root_candidates=16, rescale_q=True) for model in nets]
    result, actions = checkpoint_match(*engines, None, None, games, 300, False)
    result.update(audit_match(game, actions))
    report["side5_raw"] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--games", default=32, type=int)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with ZipFile(args.student) as student, ZipFile(args.control) as control:
        print(json.dumps(audit(student, control, args.games), indent=2))
