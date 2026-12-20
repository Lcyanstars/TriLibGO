import json
from pathlib import Path
import unittest

import torch

from python.tools.audit_tensor_replays import inspect_game
from python.tools.export_tensor_replays import replay_rows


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

    def test_cutoff_keeps_the_board_without_claiming_a_win(self):
        rows, stats = replay_rows(3, 2.5, torch.tensor([[0, 1]]), "round")
        self.assertEqual(stats["known"], 0)
        self.assertEqual(rows[0]["end_reason"], "unresolved_cap")
        self.assertEqual(rows[0]["move_count"], 2)
        self.assertEqual(rows[0]["board_margin"], -2.5)

    def test_illegal_move_rejected(self):
        with self.assertRaisesRegex(ValueError, "turn 2"):
            replay_rows(3, 2.5, torch.tensor([[0, 0]]), "round")
