"""One-ply drills sampled from legal games. These are local heuristics, not solved positions."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from .config import ExperimentConfig, action_size_for_side, load_experiment_config
from .encoder import encode_state, liberty_global_features, liberty_target_classes
from .game import GameState, Move, Stone
from .game_lifecycle import new_game_from_config
from .mcts import MCTS
from .model import build_model


@dataclass
class Drill:
    state: GameState
    kind: str
    answers: tuple[int, ...]


def classify(state: GameState, legal: list[int]) -> Drill | None:
    """Accept captures that leave 2+ liberties, or extensions when no capture exists."""
    threats: set[int] = set()
    captures: set[int] = set()
    seen: set[int] = set()
    for vertex, stone in enumerate(state.board):
        if stone == Stone.EMPTY or vertex in seen:
            continue
        chain, liberties = state.collect_group_with_liberties(vertex)
        seen.update(chain)
        if len(liberties) == 1:
            (threats if stone == state.to_play else captures).update(liberties)
    captures.intersection_update(legal)
    candidates = captures or threats.intersection(legal)
    answers = []
    for action in sorted(candidates):
        after = state.copy()
        after.apply_move(Move.place(action))
        if after.collect_group(action)[1] >= 2:
            answers.append(action)
    if not answers:
        return None
    return Drill(state.copy(), "capture" if captures else "extend", tuple(answers))


def drills(cfg: ExperimentConfig, count: int, seed: int) -> list[Drill]:
    """Balance both tasks and sample only distinct positions beyond the opening."""
    rng = random.Random(seed)
    quotas = Counter(capture=(count + 1) // 2, extend=count // 2)
    result = []
    seen = set()
    if count < 1 or cfg.model.board_side < 2:
        raise ValueError("drills require a positive count and board side >= 2")
    for _ in range(max(50, count * 2)):
        state = new_game_from_config(cfg)
        for turn in range(state.topology.vertex_count):
            legal = [m.index for m in state.legal_moves() if m.kind == "place"]
            if not legal:
                break
            if turn >= 8 and len(legal) >= 5:
                drill = classify(state, legal)
                key = (state.to_play, bytes(state.board))
                if drill and quotas[drill.kind] and key not in seen:
                    result.append(drill)
                    seen.add(key)
                    quotas[drill.kind] -= 1
                    if len(result) == count:
                        return result
            state.apply_move(Move.place(rng.choice(legal)))
    raise RuntimeError(f"could not generate enough drills, remaining {quotas}")


def encode(batch: list[Drill], history: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    planes = np.stack([encode_state(d.state, history) for d in batch])
    globals_ = np.stack([liberty_global_features(d.state) for d in batch])
    targets = np.zeros((len(batch), planes.shape[-1] + 1), dtype=np.float32)
    for row, drill in enumerate(batch):
        targets[row, list(drill.answers)] = 1 / len(drill.answers)
    liberty = np.stack([liberty_target_classes(d.state) for d in batch])
    return tuple(torch.from_numpy(a).to(device) for a in (planes, globals_, targets, liberty))


def warm_start(model: torch.nn.Module, cfg: ExperimentConfig, device: torch.device) -> None:
    """Initialize only policy, liberty and shared features. RL starts with fresh Adam moments."""
    train = cfg.training
    data = drills(cfg, train.tactic_positions, cfg.seed)
    planes, globals_, targets, liberty = encode(data, cfg.model.input_history, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train.tactic_learning_rate)
    model.train()
    for _ in range(train.tactic_steps):
        rows = torch.randint(len(data), (train.batch_size,), device=device)
        outputs = model(planes[rows], globals_[rows])
        loss = F.cross_entropy(outputs.policy_logits, targets[rows])
        if outputs.liberty_logits is not None:
            loss = loss + train.liberty_loss_weight * F.cross_entropy(outputs.liberty_logits, liberty[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if train.gradient_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train.gradient_clip_norm)
        optimizer.step()


@torch.inference_mode()
def measure(model: torch.nn.Module, cfg: ExperimentConfig, data: list[Drill],
            device: torch.device, simulations: int = 0) -> dict[str, float]:
    was_training = model.training
    model.eval()
    hits = Counter()
    totals = Counter()
    search = MCTS(model, replace(cfg.mcts, simulations=simulations), device,
                  cfg.model.input_history, root_noise_enabled=False)
    for start in range(0, len(data), 128):
        batch = data[start:start + 128]
        planes, globals_, _, _ = encode(batch, cfg.model.input_history, device)
        logits = model(planes, globals_).policy_logits.cpu().numpy()
        for row, d in zip(logits, batch):
            legal = [m.index if m.kind == "place" else len(row) - 1 for m in d.state.legal_moves()]
            totals[d.kind] += 1
            hits[d.kind] += legal[int(row[legal].argmax())] in d.answers
            if simulations:
                hits[d.kind + "_search"] += search.run(d.state).best_action() in d.answers
    model.train(was_training)
    metrics = {}
    for kind, total in totals.items():
        metrics[kind + "_n"] = total
        metrics[kind + "_top1"] = hits[kind] / total
        if simulations:
            metrics[kind + "_search_top1"] = hits[kind + "_search"] / total
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--positions", type=int, default=256)
    parser.add_argument("--simulations", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = load_experiment_config(args.config)
    cfg.model.action_size = action_size_for_side(cfg.model.board_side)
    torch.manual_seed(cfg.seed)
    device = torch.device(args.device)
    model = build_model(cfg.model).to(device)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
    held_out = drills(cfg, args.positions, cfg.seed + 1)
    print(json.dumps(measure(model, cfg, held_out, device, args.simulations)))
