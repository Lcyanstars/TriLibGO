"""Verify exported tensor games independently and count recurring play and missed wins."""

import argparse
from collections import Counter
import json
from pathlib import Path

from python.rl.game import GameConfig, GameState, Move


def inspect_game(record):
    game = GameState(GameConfig(side_length=record["side_length"], komi=record["komi"],
                                cleanup_dead_stones=False))
    n = game.topology.vertex_count
    moves = record["moves"]
    actions = [m["action"] for m in moves]
    if not actions or record["move_count"] != len(actions):
        raise ValueError("Invalid move count")
    seen = {}
    repeat = None
    missed = []
    winning = []
    for i, move in enumerate(moves):
        action = actions[i]
        played = Move.pass_turn() if action == n else Move.place(action)
        if not game.is_legal(played) or (i < 8 and action == n):
            raise ValueError(f"Illegal move at {i+1}")
        label = "pass" if action == n else game.topology.labels[action]
        if (move["turn"], move["player"], move["move"]) != (i+1, "BW"[i % 2], label):
            raise ValueError(f"Wrong move metadata at {i+1}")
        if i >= 8 and repeat is None:
            # Ply only affects the opening pass ban. Keep ko history and the
            # last move because two equal stone diagrams alone are insufficient.
            key = (bytes(game.board), bytes(game.board_history[-2]), game.to_play,
                   game.consecutive_passes, actions[i-1])
            start = seen.get(key)
            if start is not None and actions[i:] == actions[start:start+len(actions)-i]:
                repeat = (start+1, i-start)
            seen[key] = i
        if game.consecutive_passes == 1:
            score = game.score_margin_black_minus_white() * (1 if i % 2 == 0 else -1)
            if score > 0:
                winning.append(i+1)
                if action != n:
                    missed.append(i+1)
        game.apply_move(played)
        if game.last_move_captures != move["captures"]:
            raise ValueError(f"Wrong capture count at {i+1}")
    if game.finished != (record["end_reason"] == "double_pass"):
        raise ValueError("Incorrect double-pass status")
    if game.score_margin_black_minus_white() != record["board_margin"]:
        raise ValueError("Incorrect area score")
    return repeat, winning, missed


def audit(path):
    counts = Counter()
    opening, periods, reasons = Counter(), Counter(), Counter()
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            repeat, winning, missed = inspect_game(record)
            counts.update(games=1, moves=record["move_count"], winning_passes=len(winning),
                          missed=len(missed), missed_games=int(bool(missed)))
            opening[record["moves"][0]["move"]] += 1
            if repeat:
                start, period = repeat
                periods[period] += 1
                reasons[record["end_reason"]] += 1
                if record["move_count"] - start + 1 >= 2 * period:
                    counts["two_full_cycles"] += 1
    return dict(counts, first_move_count=len(opening), common=opening.most_common(6),
                repeats_by_period=periods, repeats_by_result=reasons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    for path in parser.parse_args().files:
        print(path.name, json.dumps(audit(path)), flush=True)
