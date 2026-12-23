"""Export recorded tensor matches and self-play as Qt Load Replay JSONL."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from python.rl.tensor_game import TensorGame
from python.rl.tensor_match import color_results
from python.rl.topology import BoardTopology


def replay_rows(side, komi, actions, source, players=None):
    """Replay legal moves once and discard all padding after double pass."""
    game = TensorGame(side, torch.device("cpu"), komi)
    labels = BoardTopology(side).labels
    labels[game.n] = "pass"
    state = game.new(len(actions))
    captures = []
    for turn, act in enumerate(actions.T, 1):
        features = game.features(state)
        valid = features.legal.gather(1, act[:, None]).flatten()
        if ((state[:, -3] < 2) & ~valid).any():
            raise ValueError(f"Illegal move in {source} at turn {turn}")
        nxt = game.step(state, act, features.liberties)
        captures.append(((state[:, :game.n] != 0) & (nxt[:, :game.n] == 0)).sum(1))
        state = nxt
    ended = state[:, -3] >= 2
    known = ended | game.certified(state)
    margins = game.ownership(state).sum(1) - komi
    rows = []
    for i, (line, taken) in enumerate(zip(actions.tolist(), torch.stack(captures, 1).tolist())):
        count = int(state[i, -2])
        moves = [dict(turn=t + 1, player="BW"[t % 2], action=a, move=labels[a], captures=taken[t])
                 for t, a in enumerate(line[:count])]
        margin = float(margins[i])
        winner = "Black" if margin > 0 else "White" if margin < 0 else "Draw"
        if ended[i]:
            reason = "double_pass"
            result = f"{winner} +{abs(margin):g}" if margin else winner
        elif known[i]:
            reason, result = "certified_cap", f"{winner} (certified at cap)"
        else:
            reason, result = "unresolved_cap", "Unresolved at cap"
        name = source
        if players:
            black, white = players if i % 2 == 0 else players[::-1]
            name += f" B{black} W{white}"
        rows.append(dict(format="trilibgo-replay-v2", source=name, game_number=i+1,
                         side_length=side, komi=komi, allow_suicide=False, move_count=count,
                         moves=moves, result=result, end_reason=reason, board_margin=margin))
    return rows, color_results(margins, known)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in rows:
            file.write(json.dumps(record, separators=(",", ":")) + "\n")


def export(archive, output, rounds=None):
    with ZipFile(archive) as z:
        cfg = json.loads(z.read("settings.json"))
        metrics = {row["iteration"]: row for row in map(json.loads, z.read("metrics.jsonl").splitlines())}
        jobs = []
        for suffix in ("", "_cold", "_initial_cold"):
            summary = f"matches{suffix}.json"
            if summary not in z.namelist():
                continue
            for mode, info in json.loads(z.read(summary)).items():
                candidate, anchor = info["candidate_round"], info["anchor_round"]
                if cfg.get("distillation"):
                    # Equal round numbers can belong to two different training runs.
                    candidate = f"T{candidate}"
                    anchor = ("C" if suffix else "T") + str(anchor)
                jobs.append((f"match{suffix}_{mode}", info, (candidate, anchor)))
        for number in rounds or [max(metrics)]:
            jobs.append((f"actions_{number}", metrics[number], None))
        for key, info, players in jobs:
            data = torch.load(BytesIO(z.read(key + ".pt")), map_location="cpu", weights_only=True)
            rows, colors = replay_rows(cfg["side"], info.get("komi", cfg["komi"]), data, key, players)
            if sum(r["end_reason"] == "double_pass" for r in rows) != info["double_pass"]:
                raise ValueError(f"{key} double-pass count differs from archive")
            if "colors" in info and colors != info["colors"]:
                raise ValueError(f"{key} outcomes differ from archive")
            if not players and cfg.get("mixed_openings"):
                start = 0
                counts = info.get("opening_games") or cfg["opening_games"]
                for name in ("normal", "explore", "random"):
                    stop = start + counts[name]
                    for row in rows[start:stop]:
                        row.update(opening=name, opening_plies=info.get("random_plies", 2) if name == "random" else 0)
                        row["source"] += f" {name}"
                    start = stop
                if start != len(rows):
                    raise ValueError(f"{key} opening counts differ from archive")
            if players:
                if len(rows) % 2 or not torch.equal(data[::2, :4], data[1::2, :4]):
                    raise ValueError(f"{key} does not contain paired openings")
                wins = sum(r["end_reason"] != "unresolved_cap" and r["board_margin"] * (-1)**i > 0
                           for i, r in enumerate(rows))
                if wins != info["wins"]:
                    raise ValueError(f"{key} seat assignment differs from archive")
            write_rows(output / (key + ".jsonl"), rows)
            print(key, colors, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, nargs="+", help="Self-play rounds, default last round")
    args = parser.parse_args()
    torch.set_num_threads(1)
    export(args.archive, args.output, args.rounds)
