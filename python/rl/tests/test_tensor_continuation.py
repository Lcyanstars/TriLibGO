from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

from python.rl.config import ModelConfig
from python.rl.model import HoneycombNet
from python.rl.tensor_train import arguments, baseline_lr, load_baseline, run


class ContinuationTests(unittest.TestCase):
    def test_restart_schedule(self):
        self.assertAlmostEqual(baseline_lr(1, 120, 1.5e-4), 3e-5)
        self.assertAlmostEqual(baseline_lr(5, 120, 1.5e-4), 1.5e-4)
        self.assertAlmostEqual(baseline_lr(120, 120, 1.5e-4), 6e-5)

    def test_continue_at_last_komi_and_evaluate_after_adjustment(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        model = HoneycombNet(ModelConfig(board_side=2, channels=64, residual_blocks=1,
                                         global_feature_count=9), liberty_planes=True)
        weights = BytesIO()
        torch.save(model.state_dict(), weights)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "prior.zip"
            output = Path(tmp) / "run"
            with ZipFile(archive, "w") as z:
                z.writestr("settings.json", json.dumps(dict(baseline=True, iterations=120, blocks=1, side=2)))
                z.writestr("metrics.jsonl", json.dumps(dict(iteration=120, next_komi=9.5)))
                z.writestr("model_120.pt", weights.getvalue())
            args = arguments(["--device", "cpu", "--baseline", "--output", str(output),
                              "--side", "2", "--blocks", "1", "--continue-from", str(archive),
                              "--iterations", "6", "--games", "4", "--horizon", "6", "--simulations", "16",
                              "--steps", "1", "--batch-size", "4"])
            windows = []

            def adjust(komi, records, vertices):
                windows.append(list(records))
                return 10.5

            with patch("python.rl.tensor_train.adjust_komi", side_effect=adjust), redirect_stdout(StringIO()):
                run(args)
            rows = list(map(json.loads, (output / "metrics.jsonl").read_text().splitlines()))
            self.assertEqual([r["iteration"] for r in rows], list(range(121, 127)))
            self.assertEqual([r["komi"] for r in rows], [9.5] * 5 + [10.5])
            self.assertEqual(windows, [[r["opening_colors"]["normal"] for r in rows[:5]]])
            self.assertEqual([group["games"] for group in rows[0]["opening_colors"].values()], [1, 1, 2])
            self.assertTrue(all(r["training_moves"] == r["moves"] - 4 for r in rows))
            for match in json.loads((output / "matches.json").read_text()).values():
                self.assertEqual((match["anchor_round"], match["candidate_round"]), (120, 126))
                self.assertEqual(match["komi"], 10.5)
            self.assertTrue(all(r["komi"] == 10.5 for r in json.loads((output / "arena.json").read_text())))
            origin = torch.load(output / "model_120.pt", weights_only=True)
            torch.testing.assert_close(model.state_dict(), origin)
            next_archive = Path(tmp) / "next.zip"
            with ZipFile(next_archive, "w") as z:
                for name in ("settings.json", "metrics.jsonl", "model_126.pt", "optimizer_126.pt"):
                    z.write(output / name, name)
            optimizer = torch.optim.AdamW(model.parameters())
            self.assertEqual(load_baseline(next_archive, model, optimizer), (126, 10.5, True))
            self.assertEqual(optimizer.state[model.stem.weight]["step"].item(), 6)
