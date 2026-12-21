import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from python.rl.tensor_metrics import LearnerStats, fresh_predictions, game_summary
from python.rl.tensor_sweep import PRESETS, estimates, recommend, sweep
from python.rl.tensor_train import Chunk, arguments


class TensorMetricsTests(unittest.TestCase):
    def test_masks_and_gradients(self):
        stats = LearnerStats()
        stats.record(torch.tensor([1., 3.]), torch.eye(2), torch.ones(2), torch.tensor([1., 0.]),
                     torch.tensor([0., 1.]), torch.tensor([8., .5]), torch.tensor([5., .1]),
                     torch.tensor([7., -2.]))
        stats.norms.extend([torch.tensor(1.), torch.tensor(3.)])
        row = stats.summary(2)
        self.assertEqual(row["policy_kl"], 2)
        self.assertEqual(row["value_mse"], .5)
        self.assertEqual(row["ownership_mse"], .5)
        self.assertEqual(row["score_mae"], 2)
        self.assertEqual(row["grad_clip_fraction"], .5)

    def test_fresh_labels_repetitions_and_padding(self):
        state = torch.zeros(8, 2, 8, dtype=torch.long)
        state[:, :, -4] = 1
        state[1::2, :, -4] = -1
        state[:, :, 0] = torch.arange(1, 9)[:, None]
        state[4:, 0, -3] = 2  # Only four active plies, no threefold with the same player.
        trainable = state[:, :, -3] < 2
        trainable[:2, 1] = False
        pi = torch.zeros(8, 2, 3)
        pi[:, :, 0] = trainable.float()
        actual = torch.zeros(8, 2, dtype=torch.long)
        actual[2:, 0] = 2
        chunk = Chunk(state, pi, torch.ones(2, 2), torch.tensor([True, False]),
                      torch.zeros(2, dtype=torch.bool), actual, torch.tensor(.5), trainable)
        summary = game_summary(chunk, {"normal": slice(0, 1)})
        self.assertEqual(summary["all"]["threefold_games"], 1)
        self.assertEqual(summary["all"]["threefold_unresolved"], 1)
        self.assertEqual(summary["normal"]["passes"], 2)
        self.assertEqual(summary["all"]["mean_black_margin"], 1.5)
        samples = []
        def predict(x):
            samples.append(x[:, 0].tolist())
            return torch.tensor([[2., 1., 0.], [1., 2., 0.]]), torch.tensor([1., -1.])
        search = SimpleNamespace(game=SimpleNamespace(features=lambda x, k: x), masked_policy_value=predict)
        fresh = fresh_predictions(search, chunk)
        self.assertEqual(samples, [[1, 3], [2, 5], [4, 8]])
        self.assertEqual(fresh["first"]["top1_agreement"], .5)
        self.assertEqual(fresh["first"]["value_accuracy"], 1.)
        self.assertEqual(fresh["last"]["value_accuracy"], 0.)
        self.assertEqual(fresh["last"]["known"], 1)

    def test_budget_and_ranking(self):
        args = ["--baseline", "--side", "5", "--games", "256", "--batch-size", "512", "--output", "out"]
        self.assertEqual(arguments(args).steps, 178)
        self.assertEqual(arguments(args + ["--steps", "10"]).steps, 10)
        report = dict(preset="base", free_mib=10000, search=[
            dict(games=b, simulations=128, scheduled_per_s=s, allocated_mib=m)
            for b, s, m in [(32, 80, 50), (64, 98, 100), (128, 100, 150), (256, 200, 5000)]],
            updates=[dict(batch_size=256, samples_per_s=2000, allocated_mib=500)])
        rows = estimates(report)
        self.assertEqual(rows[2]["steps"], 178)
        self.assertAlmostEqual(rows[2]["hours_for_360_rounds"], rows[2]["hours"])
        self.assertFalse(rows[-1]["headroom_ok"])
        self.assertEqual(recommend(rows)[0]["games"], 64)
        self.assertEqual(recommend(rows[-1:]), [])

    def test_cpu_sweep(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
                patch.dict(PRESETS, base=("transformer", 64, 1)):
            path = Path(folder)
            sweep(torch.device("cpu"), path, "base", [4], [64], [4], 1)
            report = json.loads((path / "base.json").read_text())
            self.assertEqual(report["errors"], {})
            self.assertEqual(report["search"][0]["agreement"], 1)
            self.assertEqual(report["recommendations"][0]["batch_size"], 4)
            self.assertGreater(report["components"]["median_ms"]["network"], 0.)
            self.assertTrue((path / "base.csv").is_file())
