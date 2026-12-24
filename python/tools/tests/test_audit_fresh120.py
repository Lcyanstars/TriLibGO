import json
import unittest
from io import BytesIO
from unittest.mock import patch
from zipfile import ZipFile

import torch

from python.rl.tensor_game import TensorGame
from python.tools import audit_fresh120 as audit


class FixedPositionTests(unittest.TestCase):
    def test_scale_only_uses_earlier_rounds(self):
        rounds = torch.tensor([116, 117, 118, 119, 120])
        values = torch.tensor([1., -.5, 1., 1., 1.])
        report = audit.calibration(values, rounds)
        self.assertAlmostEqual(report["scale"], .4)
        self.assertEqual(report["test_games"], 3)
        self.assertEqual(report["test_mse"], 0.)
        self.assertAlmostEqual(report["scaled_mse"], .36)
        self.assertEqual(audit.calibration(-values, rounds)["scale"], 0.)

    def test_alternating_turns_and_finished_games(self):
        game = TensorGame(2, torch.device("cpu"), opening=0)
        # Same two passes for both games. At t=1 the odd game has already ended.
        data = BytesIO()
        torch.save(torch.full((2, 4), game.n), data)
        with ZipFile(BytesIO(), "w") as archive, patch.object(audit, "PLIES", (0, 1)):
            rows = []
            for r in range(116, 121):
                archive.writestr(f"actions_{r}.pt", data.getvalue())
                rows.append(json.dumps(dict(iteration=r, komi=4.5,
                                            colors=dict(known=2, black_wins=0))))
            archive.writestr("metrics.jsonl", "\n".join(rows))
            batches = audit.replay(archive, game)
        self.assertEqual(len(batches[0]), 5)
        self.assertEqual(batches[0][0][4].tolist(), [-1., 1.])
        self.assertEqual(batches[1][0][4].tolist(), [1.])
