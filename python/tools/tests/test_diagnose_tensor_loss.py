import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import torch

from python.tools.diagnose_tensor_loss import decompose, read_rows
from python.tools.probe_value_calibration import evaluate


class TensorLossTests(unittest.TestCase):
    def test_replay_entropy_and_masks(self):
        stats = dict(samples=10, known_samples=8, terminal_samples=5, value_mse=.5,
                     ownership_mse=.4, score_loss=1.6, target_entropy=2., policy_ce=2.2,
                     grad_norm_mean=2., grad_norm_max=3., grad_clip_fraction=1.)
        row = dict(iteration=5, komi=3.5, target_entropy=1.5, loss=2.9, learner=stats)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf8")
            archive = path.with_suffix(".zip")
            with ZipFile(archive, "w") as z:
                z.write(path, "metrics.jsonl")
            result = read_rows(path)
            self.assertEqual(read_rows(archive), result)
        self.assertAlmostEqual(result[0]["loss_minus_entropy"], .9)
        self.assertAlmostEqual(result[0]["weighted_ownership"], .1)
        self.assertAlmostEqual(result[0]["weighted_score"], .2)
        row["loss"] += .01
        with self.assertRaises(ValueError):
            decompose(row)
        stats.update(terminal_samples=0, known_samples=0, score_loss=None, value_mse=None, ownership_mse=None)
        row["loss"] = 2.2
        self.assertAlmostEqual(decompose(row)["loss_minus_entropy"], .2)

    def test_calibration_slope_uses_only_fit_games(self):
        fit = torch.tensor([[1., 1.], [1., -1.]]).repeat(3, 1, 1)
        hold = torch.tensor([[-1., -1.], [.95, -1.], [0., 1.]]).repeat(3, 1, 1)
        for result in evaluate(fit, hold).values():
            self.assertEqual(result["slope"], 0.)
            self.assertEqual(result["confident_errors"], 1)
            self.assertAlmostEqual(result["shrunk_mse"], 1.)
