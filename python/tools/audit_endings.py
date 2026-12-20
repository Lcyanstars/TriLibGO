"""Replay a side-agnostic, no-cleanup run and audit area scoring and horizon sensitivity."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

from python.rl.config import ExperimentConfig, _apply_updates
from python.rl.game import GameState, Move, Stone
from python.rl.game_lifecycle import new_game_from_config, finalize_game


def area(state: GameState) -> tuple[int, int, int]:
    """Independent two-source reachability, without GameState's region scoring."""
    reached = []
    for color in (Stone.BLACK, Stone.WHITE):
        seen = {v for v, c in enumerate(state.board) if c == color}
        frontier = list(seen)
        while frontier:
            for v in state.topology.adjacency[frontier.pop()]:
                if v not in seen and state.board[v] == Stone.EMPTY:
                    seen.add(v)
                    frontier.append(v)
        reached.append(seen)
    black, white = reached
    b, w = len(black - white), len(white - black)
    return b, w, len(state.board) - b - w


def secure_core(state: GameState, color: Stone) -> tuple[set[int], set[int]]:
    """Conservative Benson-style subset: count stones and single-point eyes only.

    Every retained chain has at least two distinct points bordered entirely by
    retained stones. Neither of these points can be filled by the opponent
    before the first capture. Assumes the defender always passes, no suicide.
    """
    chains = []
    seen = set()
    for v, c in enumerate(state.board):
        if c == color and v not in seen:
            chain, liberties = state.collect_group_with_liberties(v)
            chains.append((chain, liberties))
            seen.update(chain)
    while True:
        eyes = {v for v, c in enumerate(state.board) if c == Stone.EMPTY
                and seen.issuperset(state.topology.adjacency[v])}
        keep = [(s, libs) for s, libs in chains if len(libs & eyes) >= 2]
        if len(keep) == len(chains):
            return seen, eyes
        chains = keep
        seen = {v for s, _ in chains for v in s}


def secure_floor(state: GameState, color: Stone) -> int:
    stones, eyes = secure_core(state, color)
    return len(stones) + len(eyes)


def enclosed_dead(state: GameState, owner: Stone) -> set[int]:
    """One sufficient condition, not a full adjudicator.

    Remove the owner's secured wall from the graph. In any remaining
    component with only enemy stones and one empty point, filling that
    point would be suicide for the enemy, and the wall cannot be taken.
    The owner can capture the entire pocket in one move after ko expires.
    """
    wall, _ = secure_core(state, owner)
    if not wall:
        return set()
    rest = set(range(len(state.board))) - wall
    dead = set()
    while rest:
        stack = [rest.pop()]
        component = set(stack)
        while stack:
            for v in state.topology.adjacency[stack.pop()]:
                if v in rest:
                    rest.remove(v)
                    component.add(v)
                    stack.append(v)
        empty = {v for v in component if state.board[v] == Stone.EMPTY}
        if len(empty) == 1 and all(state.board[v] != owner for v in component):
            dead.update(component - empty)
    return dead


def score_variants(state: GameState) -> dict:
    data = {}
    for mode in ("raw", "secure", "simple"):
        variant = state.copy()
        if mode == "simple":
            variant._remove_obvious_dead_groups(variant.board)
        if mode == "secure":
            for v in enclosed_dead(state, Stone.BLACK) | enclosed_dead(state, Stone.WHITE):
                variant.board[v] = Stone.EMPTY
        b, w, neutral = area(variant)
        bs, ws = variant.board.count(Stone.BLACK), variant.board.count(Stone.WHITE)
        data[mode] = dict(bs=bs, ws=ws, bt=b-bs, wt=w-ws, neutral=neutral,
                          margin=b-w-state.config.komi, board=list(map(int, variant.board)))
    return data


def audit(game, cfg):
    state = new_game_from_config(cfg, komi=game["komi"])
    margins = []
    repeat = 0
    positions = set()
    for move in game["moves"]:
        action = move["action"]
        m = Move.pass_turn() if action == len(state.board) else Move.place(action)
        if m not in state.legal_moves():
            raise ValueError((game["iteration"], game["game_index"], move))
        state.apply_move(m)
        if m.kind != "pass" and state.hash_history[-1] in positions:
            repeat += 1
        positions.add(state.hash_history[-1])
        b, w, neutral = area(state)
        margins.append(b - w - game["komi"])
    before = state.copy()
    result = finalize_game(state, cfg)
    if not (state.board == game["final_board"] and len(margins) == game["move_count"]
            and b == result.result.black == game["black_score"]
            and w + game["komi"] == result.result.white == game["white_score"]
            and result.end_reason == game["end_reason"]
            and game["result_value"] == result.result.value
            and state.ownership_map().sum() == b - w):
        raise ValueError((game["iteration"], game["game_index"], "replay mismatch"))
    diff = margins[-1]
    lead = Stone.BLACK if diff > 0 else Stone.WHITE
    floor = secure_floor(state, lead)
    secure = 2 * floor - len(state.board) > (game["komi"] if lead == Stone.BLACK else -game["komi"])
    simple = state.copy()
    removed = simple._remove_obvious_dead_groups(simple.board)
    sb, sw, _ = area(simple)
    row = dict(iteration=game["iteration"], game=game["game_index"], end=game["end_reason"],
               length=len(margins), black=b, white=w, neutral=neutral, komi=game["komi"],
               margin=diff, secure=secure, floor=floor, repeats=repeat, removed=removed,
               simple_margin=sb - sw - game["komi"], board=game["final_board"],
               last8=margins[-9:], flips8=any(d * diff < 0 for d in margins[-9:-1]),
               flipped_last=margins[-2] * diff < 0, last=game["moves"][-1]["move"],
               passes=game["total_passes"], captures=game["total_captured_stones"])
    if not before.finished:
        # The clock is removed only for this experiment. Preserve turn and ko.
        sign = 1 if before.to_play == Stone.BLACK else -1
        options = []
        for move in before.legal_moves():
            if move.kind == "pass":
                continue
            child = before.copy()
            child.apply_move(move)
            cb, cw, _ = area(child)
            delta = cb - cw - game["komi"]
            options.append((delta * sign, child.last_move_captures, move.index, child))
        row.update(loser_next=sign * diff < 0, flip=False, robust=False, max_capture=0)
        if options:
            score, captures, index, best = max(options)
            flip = sign * diff < 0 < score
            row.update(flip=flip, best=index, best_label=state.topology.labels[index],
                       after=list(map(int, best.board)), after_margin=score * sign, taken=captures,
                       max_capture=max(o[1] for o in options))
            if flip:
                replies = []
                for m in best.legal_moves():
                    child = best.copy()
                    child.apply_move(m)
                    cb, cw, _ = area(child)
                    replies.append(sign * (cb - cw - game["komi"]))
                row.update(robust=min(replies) > 0, reply_margin=min(replies) * sign)
    row["scores"] = score_variants(state)
    return row


def read_run(path):
    with ZipFile(path) as z:
        cfg = _apply_updates(ExperimentConfig(), json.loads(z.read("config.json")))
        if cfg.rules.cleanup_dead_stones or cfg.rules.allow_suicide or cfg.rules.komi % 1 == 0:
            raise ValueError("Expected no cleanup, no suicide and fractional komi")
        metrics = [json.loads(l) for l in z.read(f"checkpoints/{cfg.name}_metrics.jsonl").splitlines()]
        metrics = [r for r in metrics if r.get("event") != "best_update"]
        rows = [audit(json.loads(line), cfg) for n in sorted(z.namelist())
                if n.startswith("selfplay/") and n.endswith(".jsonl") for line in z.read(n).splitlines()]
        arena = [json.loads(l) for l in z.read("arena.log").splitlines() if l.startswith(b"{")]
    if len(rows) != sum(m["selfplay_games"] for m in metrics):
        raise ValueError("Incomplete self-play logs")
    return dict(side=cfg.model.board_side, rows=rows, metrics=metrics, arena=arena)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/audit/endings.json"))
    args = parser.parse_args()
    report = read_run(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print(Counter(r["end"] for r in report["rows"]))
