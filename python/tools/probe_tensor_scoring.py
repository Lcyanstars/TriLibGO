"""Audit pass decisions and conservative area bounds on recorded tensor games."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from python.rl.tensor_match import color_results
from python.rl.tensor_train import adjust_komi
from python.tools.probe_tensor_learning import replay


def margin_floor(board, adjacency, color):
    """Lower bound on own area minus opponent area when only opponent plays.

    A region includes enemy stones. A chain needs two distinct regions where
    every empty point touches it. All enclosing chains must survive pruning.
    """
    alive = {x for x in board if x * color > 0}
    unseen = {v for v, x in enumerate(board) if x not in alive}
    regions = []
    while unseen:
        todo = [unseen.pop()]
        boundary = set()
        vital = None
        for v in todo:
            adjacent = {board[w] for w in adjacency[v] if board[w] in alive}
            boundary.update(adjacent)
            if board[v] == 0:
                vital = adjacent if vital is None else vital & adjacent
            for w in adjacency[v]:
                if w in unseen:
                    unseen.remove(w)
                    todo.append(w)
        if vital:
            regions.append((boundary, vital, len(todo)))
    while True:
        regions = [r for r in regions if r[0] <= alive]
        counts = Counter(chain for _, vital, _ in regions for chain in vital)
        keep = {chain for chain in alive if counts[chain] >= 2}
        if keep == alive:
            break
        alive = keep
    # Singletons remain owned. In larger regions at least one point stays
    # empty and touches a protected chain, so at worst it is neutral.
    stones = sum(x in alive for x in board)
    return 2 * stones - len(board) + sum(2 if size == 1 else 1 for _, _, size in regions)


def margin(game, states):
    return torch.cat([game.ownership(chunk).sum(1) for chunk in states.split(512)]) - game.komi


def pass_stats(game, states, moves, final, scores):
    """Truncate each line at its first winning response pass, including the move itself."""
    lengths = (states[:, :, -3] < 2).sum(0)
    counts = Counter(moves=int(lengths.sum()))
    new_scores = scores.clone()
    changed = torch.zeros_like(scores, dtype=torch.bool)
    t, rows = torch.where(states[:, :, -3] == 1)
    if not len(t):
        return counts, new_scores, changed
    before = states[t, rows]
    immediate = margin(game, before)
    relative = immediate * before[:, -4]
    passed = moves[t, rows] == game.n
    missed = (relative > 0) & ~passed
    lost = (before[:, -4] * scores[rows] < 0) & (final[rows, -3] >= 2)
    losing_pass = before[passed & (relative < 0)]
    first = torch.full_like(lengths, len(states))
    first.scatter_reduce_(0, rows[missed], t[missed], reduce="amin")
    stop = missed & (first[rows] == t)
    changed[rows[stop]] = True
    new_scores[rows[stop]] = immediate[stop]
    counts.update(after_pass=len(rows), winning_passes=int((relative > 0).sum()),
                  missed=int(missed.sum()), missed_games=int(changed.sum()),
                  missed_then_lost_games=len(rows[missed & lost].unique()),
                  first_then_lost=int((stop & lost).sum()),
                  saved_moves=int((lengths[changed] - first[changed] - 1).sum()),
                  losing_passes=len(losing_pass))
    if len(losing_pass):
        f = game.features(losing_pass)
        row, act = torch.where(f.legal[:, :-1])
        if len(row):
            alt = game.step(losing_pass[row], act, f.liberties[row])
            flip = margin(game, alt) * losing_pass[row, -4] > 0
            counts["immediate_reversals"] = len(row[flip].unique())
            capture = game.captures(losing_pass, f.liberties)[row, act] > 0
            counts["capture_reversals"] = len(row[flip & capture].unique())
    return counts, new_scores, changed


def challenge(game, state, scores):
    """Try to falsify bounds. The leader passes, attacker maximizes captures."""
    if not len(state):
        return Counter()
    for _ in range(2 * game.n):
        f = game.features(state)
        gain = game.captures(state, f.liberties)
        priority = gain.float() + torch.rand_like(gain, dtype=torch.float)
        legal = f.legal[:, :-1]
        move = priority.masked_fill(~legal, -1).argmax(1)
        attack = (state[:, -4] * scores < 0) & legal.any(1)
        state = game.step(state, torch.where(attack, move, game.n), f.liberties)
        if (state[:, -3] >= 2).all():
            break
    ended = state[:, -3] >= 2
    result = margin(game, state) * scores
    return Counter(games=len(state), ended=int(ended.sum()), flipped=int(((result < 0) & ended).sum()),
                   lost_lead=int((result <= 0).sum()))


def audit(archive, rounds):
    torch.manual_seed(37)
    passes = Counter()
    attacks = {k: Counter() for k in ("old", "added", "uncertain")}
    examples = {}
    windows = []
    records = []
    for game, iteration, states, moves, final, known in replay(archive, rounds):
        adjacency = [a[mask].tolist() for a, mask in zip(game.adj, game.edge)]
        scores = margin(game, final)
        ended = final[:, -3] >= 2
        counts, early_scores, changed = pass_stats(game, states, moves, final, scores)
        passes.update(counts)
        passes.update(resolved_caps=int((~known & changed).sum()),
                      ended_caps=int((~ended & changed).sum()),
                      changed_known_winners=int((known & (scores * early_scores < 0)).sum()))
        floor = torch.tensor([[margin_floor(b, adjacency, c) for c in (1, -1)]
                              for b in final[:, :game.n].tolist()])
        expanded = (floor[:, 0] > game.komi) | (floor[:, 1] > -game.komi)
        if ((known & ~ended & ~expanded) | (scores < floor[:, 0] - game.komi)
                | (-scores < floor[:, 1] + game.komi)).any():
            raise AssertionError("Inconsistent area bounds")
        for key, mask in (("old", known & ~ended), ("added", ~known & expanded),
                          ("uncertain", ~known & ~expanded)):
            attacks[key].update(challenge(game, final[mask], scores[mask]))
            if key == "added":
                for row in torch.where(mask)[0].tolist():
                    color = "black" if scores[row] > 0 else "white"
                    examples.setdefault(color, dict(iteration=iteration, row=row, margin=float(scores[row]),
                                                    floors=floor[row].tolist(), komi=game.komi))
        if records and (records[0][1] != game.komi or len(records) == 5):
            windows.append(window(records, game.n))
            records = []
        records.append((iteration, game.komi, scores, ended, known, known | expanded, early_scores, changed))
    if records:
        windows.append(window(records, game.n))
    return dict(archive=archive.name, passes=passes, attacks=attacks, examples=examples, windows=windows)


def window(records, n):
    komi = records[0][1]
    scores, ended, known, expanded, early_scores, changed = map(torch.cat, list(zip(*records))[2:])
    report = dict(start=records[0][0], end=records[-1][0], komi=komi)
    for key, valid, outcome in (("ended", ended, scores), ("known", known, scores),
                                ("expanded", expanded, scores), ("raw", torch.ones_like(known), scores),
                                ("win_pass", known | changed, early_scores),
                                ("both", expanded | changed, early_scores)):
        stat = color_results(outcome, valid)
        stat["proposed_komi"] = adjust_komi(komi, [stat], n)
        report[key] = stat
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = audit(args.archive, args.rounds)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
