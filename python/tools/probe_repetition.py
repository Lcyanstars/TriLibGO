"""Offline threefold draw experiment for tensor replays. No change to training rules."""

import argparse
from collections import Counter
import json
from pathlib import Path

from python.rl.game import GameConfig, GameState, Move


def position_key(game: GameState) -> tuple:
    """Encode position and move rights, including simple ko, without chain IDs."""
    ko = -1
    if game.last_move_captures == 1:
        previous = game.board_history[-2]
        point = next(v for v, stone in enumerate(previous) if stone and not game.board[v])
        # Distinguish a true ko from a one-stone capture with a legal recapture
        # or an otherwise forbidden suicide.
        trial = game.copy()
        trial.apply_move(Move.place(point))
        if trial.board == previous:
            ko = point
    opening = max(0, game.config.opening_no_pass_moves - len(game.move_history))
    return bytes(game.board), game.to_play, game.consecutive_passes, ko, opening


def action_warnings(game: GameState, visits: Counter) -> list[int]:
    """CPU reference. 0 = ordinary, 1 = returns once, 2 = triggers draw.

    Last slot represents pass. Double pass always goes to area scoring.
    """
    n = game.topology.vertex_count
    flags = [0] * (n + 1)
    for move in game.legal_moves():
        if move.kind == "pass" and game.consecutive_passes:
            continue
        child = game.copy()
        child.apply_move(move)
        flags[n if move.kind == "pass" else move.index] = min(2, visits[position_key(child)])
    return flags


def first_draw(record, check_warnings=False):
    """Return the three plies reaching the first triply visited position."""
    game = GameState(GameConfig(side_length=record["side_length"], komi=record["komi"],
                                opening_no_pass_moves=8, cleanup_dead_stones=False))
    start = position_key(game)
    visits = Counter({start: 1})
    times = {start: [0]}
    n = game.topology.vertex_count
    for ply, item in enumerate(record["moves"], 1):
        action = item["action"]
        move = Move.pass_turn() if action == n else Move.place(action)
        if not game.is_legal(move) or (action == n and ply <= 8):
            raise ValueError(f"Illegal move at {ply}")
        predicted = action_warnings(game, visits)[action] if check_warnings else None
        game.apply_move(move)
        if game.finished:
            return None
        key = position_key(game)
        if check_warnings and predicted != visits[key]:
            raise AssertionError(f"Incorrect repetition warning at {ply}")
        visits[key] += 1
        times.setdefault(key, []).append(ply)
        if visits[key] == 3:
            return times[key]
    return None


def probe(path):
    prior = Counter()
    former = Counter()
    plies = []
    games = 0
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            games += 1
            hit = first_draw(record)
            if hit:
                plies.append(hit[-1])
                prior[record["end_reason"]] += 1
                if record["end_reason"] != "unresolved_cap":
                    margin = record["board_margin"]
                    former["Black" if margin > 0 else "White" if margin < 0 else "Draw"] += 1
    return dict(games=games, draws=len(plies), previous_endings=prior, previous_results=former,
                mean_draw_ply=sum(plies) / len(plies) if plies else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    for path in parser.parse_args().files:
        print(path.name, json.dumps(probe(path)), flush=True)
