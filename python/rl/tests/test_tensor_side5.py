import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from zipfile import ZipFile

import torch

from python.rl.tensor_game import TensorGame
from python.rl.tensor_search import TensorSearch
from python.rl.tensor_train import arguments, baseline_lr, opening_plan, run
from python.tools.export_tensor_replays import export


class SideFiveTests(unittest.TestCase):
    def test_defaults_and_phase_boundaries(self):
        opts = arguments(["--baseline", "--side", "5", "--output", "unused"])
        self.assertEqual(opts.architecture, "transformer")
        self.assertEqual((opts.channels, opts.blocks, opts.root_candidates, opts.simulations), (384, 5, 16, 128))
        gnn = arguments(["--baseline", "--side", "5", "--architecture", "honeycomb", "--output", "unused"])
        self.assertEqual((gnn.channels, gnn.blocks), (96, 10))
        self.assertEqual((opts.games, opts.steps, opts.iterations, opts.curriculum_rounds), (128, 178, 360, 360))
        self.assertEqual([opening_plan(i, 360) for i in (1, 120, 121, 240, 241, 360)],
                         [(0.5, 4, 8)] * 2 + [(0.25, 2, 6)] * 2 + [(0.125, 2, 4)] * 2)
        old = arguments(["--baseline", "--output", "unused"])
        self.assertEqual((old.channels, old.blocks, old.root_candidates, old.simulations), (64, 6, 8, 64))
        self.assertEqual(opening_plan(1, old.curriculum_rounds), (0.5, 2, 4))

    def test_search_evaluates_128_leaves_per_game(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        game = TensorGame(5, torch.device("cpu"))
        calls = []

        class CountLeaves(torch.nn.Module):
            def policy_value(self, planes, features):
                calls.append(len(planes))
                return planes.new_zeros(len(planes), 151), planes.new_zeros(len(planes))

        model = CountLeaves()
        search = TensorSearch(game, model, 128, root_candidates=16, rescale_q=True)
        d = search.decide(game.new(2), torch.zeros(2, 151))
        self.assertEqual(calls, [2] + [32] * 2 + [16] * 4 + [8] * 8 + [4] * 16)
        torch.testing.assert_close(d.target.sum(1), torch.ones(2))
        self.assertTrue((d.action < game.n).all())
        with self.assertRaises(ValueError):
            TensorSearch(game, model, 96, root_candidates=16)

    def test_mixed_training_export_and_resume(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            checkpoint = root / "latest.zip"
            common = ["--baseline", "--side", "5", "--architecture", "honeycomb",
                      "--device", "cpu", "--games", "8",
                      "--horizon", "6", "--steps", "1", "--batch-size", "8", "--blocks", "1",
                      "--channels", "8", "--simulations", "64", "--curriculum-rounds", "3",
                      "--checkpoint", str(checkpoint)]
            first, second = root / "first", root / "second"
            args = arguments(common + ["--iterations", "2", "--output", str(first)])
            args.evaluate = False
            run(args)
            with ZipFile(checkpoint) as z:
                self.assertEqual(json.loads(z.read("settings.json"))["iterations"], 2)
                self.assertIn("optimizer_2.pt", z.namelist())
                self.assertEqual(len(z.read("metrics.jsonl").splitlines()), 2)
            archive = shutil.make_archive(str(root / "run"), "zip", first)
            export(archive, root, [1, 2])
            for i, forced in [(1, [4] * 4), (2, [2] * 2)]:
                rows = (root / f"actions_{i}.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual([r["opening_plies"] for r in map(json.loads, rows) if r["opening"] == "random"],
                                 forced)
            args = arguments(common + ["--iterations", "1", "--output", str(second),
                                       "--continue-from", str(checkpoint)])
            args.evaluate = False
            run(args)
            cfg = json.loads((second / "settings.json").read_text())
            self.assertEqual(cfg["start_round"], 2)
            self.assertTrue(cfg["optimizer_restored"])
            rows = [json.loads(line) for path in (first, second)
                    for line in (path / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["training_moves"] for r in rows], [32, 44, 46])
            self.assertEqual([r["opening_games"]["normal"] for r in rows], [2, 4, 5])
            for i, r in enumerate(rows, 1):
                self.assertEqual(r["lr"], baseline_lr(i, 3))
                self.assertGreaterEqual(r["policy_kl"], -1e-5)
                self.assertIsNone(r["value_mse"])
                self.assertEqual(r["learner"]["samples"], 8)
                self.assertEqual(r["fresh"]["middle"]["samples"], 8)
                self.assertIsNone(r["fresh"]["last"]["value_accuracy"])
                self.assertEqual(r["games_summary"]["all"]["mean_plies"], 6)
                self.assertEqual(r["forced_moves"], 48 - r["training_moves"])
                self.assertGreaterEqual(r["overhead_seconds"], 0)
