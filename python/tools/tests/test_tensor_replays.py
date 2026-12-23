import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import torch

from python.tools.audit_tensor_replays import inspect_game
from python.tools.export_tensor_replays import export, replay_rows


class TensorReplayTests(unittest.TestCase):
    def test_review_games_and_four_move_cycle(self):
        path = Path(__file__).resolve().parents[3] / "records/baseline1_review.jsonl"
        games = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
        audits = [inspect_game(r) for r in games]
        self.assertEqual(len(audits), 10)
        self.assertIn(34, audits[0][2])
        self.assertEqual(audits[6][0], (87, 4))
        self.assertEqual(games[6]["end_reason"], "unresolved_cap")

    def test_padding_komi_and_colors(self):
        line = list(range(8)) + [54, 54, 0, 0]
        actions = torch.tensor([line, line])
        rows, stats = replay_rows(3, 9.5, actions, "search", (120, 10))
        self.assertEqual(stats["known"], 2)
        self.assertEqual(rows[0]["move_count"], 10)
        self.assertEqual(rows[0]["moves"][-1]["move"], "pass")
        self.assertEqual(rows[0]["moves"][-1]["player"], "W")
        self.assertEqual(rows[0]["komi"], 9.5)
        self.assertEqual(rows[0]["source"], "search B120 W10")
        self.assertEqual(rows[1]["source"], "search B10 W120")

    def test_export_distinguishes_transfer_from_cold_at_same_round(self):
        actions = torch.tensor([list(range(8)) + [54, 54]] * 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pt = root / "moves.pt"
            torch.save(actions, pt)
            with ZipFile(root / "run.zip", "w") as z:
                z.writestr("settings.json", json.dumps(dict(side=3, komi=2.5, distillation={"epoch": 8})))
                z.writestr("metrics.jsonl", json.dumps(dict(iteration=20, double_pass=2)))
                z.write(pt, "actions_20.pt")
                for suffix, a, b in [("", 20, 0), ("_cold", 20, 20), ("_initial_cold", 0, 20)]:
                    stats = dict(candidate_round=a, anchor_round=b, wins=1, double_pass=2)
                    z.writestr(f"matches{suffix}.json", json.dumps({"search": stats}))
                    z.write(pt, f"match{suffix}_search.pt")
            export(root / "run.zip", root)
            for suffix, black, white in [("", "T20", "T0"), ("_cold", "T20", "C20"),
                                         ("_initial_cold", "T0", "C20")]:
                key = f"match{suffix}_search"
                rows = [json.loads(line) for line in (root / f"{key}.jsonl").read_text().splitlines()]
                self.assertEqual(rows[0]["source"], f"{key} B{black} W{white}")
                self.assertEqual(rows[1]["source"], f"{key} B{white} W{black}")

    def test_cutoff_keeps_the_board_without_claiming_a_win(self):
        rows, stats = replay_rows(3, 2.5, torch.tensor([[0, 1]]), "round")
        self.assertEqual(stats["known"], 0)
        self.assertEqual(rows[0]["end_reason"], "unresolved_cap")
        self.assertEqual(rows[0]["move_count"], 2)
        self.assertEqual(rows[0]["board_margin"], -2.5)

    def test_illegal_move_rejected(self):
        with self.assertRaisesRegex(ValueError, "turn 2"):
            replay_rows(3, 2.5, torch.tensor([[0, 0]]), "round")
