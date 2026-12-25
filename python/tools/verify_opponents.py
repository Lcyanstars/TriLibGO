"""Check the public R240 and R120 weights and replay the human game."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from python.rl.game import GameConfig, GameState, Move
from python.rl.gui_player import make_player, reply


ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = {
    "r240": (3, "8204e23e0c999578f5965086c2f40e7bc1f9ea21c9cb33a9704ce4eb1ae9b23f"),
    "r120": (5, "a46b61be1711a333e364cf5b16f4f2f29acd4ec80f8dd44c366a2d415b868e81"),
}


def verify_replay() -> None:
    path = ROOT / "records/r120_vs_human_white.jsonl"
    text = path.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != "56cea3d78617afe597237509ca64b25bb37d1c6607b86966533930dc45e54d13":
        raise ValueError("Unexpected SHA-256 for the public replay")
    data = json.loads(text)
    game = GameState(GameConfig(side_length=5, komi=4.5, opening_no_pass_moves=8,
                                cleanup_dead_stones=False))
    header = (data["format"], data["side_length"], data["komi"], data["allow_suicide"],
              data["move_count"], len(data["moves"]))
    if header != ("trilibgo-replay-v2", 5, 4.5, False, 233, 233):
        raise ValueError("Unexpected replay header or move count")
    for turn, row in enumerate(data["moves"], 1):
        action = row["action"]
        move = Move.pass_turn() if action == len(game.board) else Move.place(action)
        label = "pass" if move.kind == "pass" else game.topology.labels[action]
        if (row["turn"], row["player"], row["move"]) != (turn, game.to_play.name[0], label):
            raise ValueError(f"Move metadata mismatch at turn {turn}")
        if game.finished or not game.is_legal(move):
            raise ValueError(f"Illegal move at turn {turn}")
        game.apply_move(move)
    if (not game.finished or game.score_margin_black_minus_white() != -62.5
            or data["result"] != "White wins by 62.500000"):
        raise ValueError("Expected a finished game with White ahead by 62.5")
    print("Replay OK: R120 vs human, 233 moves, W+62.5")


def main() -> None:
    verify_replay()
    for name, (side, expected) in WEIGHTS.items():
        path = ROOT / f"artifacts/tensor/gui/{name}.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}")
        torch.set_num_threads(1 if side == 3 else 3)
        player = make_player(path, side)
        action = reply(player, [])
        game = GameState(GameConfig(side_length=side, opening_no_pass_moves=8))
        if not game.is_legal(Move.place(action)):
            raise ValueError(f"Illegal opening from {name}")
        print(f"{name.upper()} OK: side {side}, first move {game.topology.labels[action]}")


if __name__ == "__main__":
    main()
