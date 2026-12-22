from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile
from unittest.mock import patch

import torch

from python.rl.config import ModelConfig
from python.rl.model import build_model
from python.rl.tensor_game import TensorGame
from python.rl.tensor_reuse import InferenceBatches, ReuseSearch
from python.rl.tensor_search import TensorSearch
from python.rl.tensor_train import arguments, run
from python.rl.tensor_reuse_profile import summarize, windows


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(37)
        self.game = TensorGame(3, torch.device("cpu"), liberty_planes=True)
        cfg = ModelConfig(architecture="transformer", board_side=3, channels=64,
                          residual_blocks=1, global_feature_count=9, action_size=55)
        self.model = build_model(cfg, liberty_planes=True).eval()
        self.search = TensorSearch(self.game, self.model, 64, root_candidates=16, rescale_q=True)

    def test_fresh_search_targets_and_exact_match_boundaries(self):
        game, search = self.game, self.search
        modes = {mode: ReuseSearch(search, mode, InferenceBatches(search, 2))
                 for mode in ("split", "compact", "cache", "both")}
        state = game.new(4)
        state[3, -3] = 2
        for t in range(6):
            noise = torch.randn(4, 55)
            expected = search.decide(state, noise)
            for mode, decider in modes.items():
                decider.clear_counts()
                actual = decider(state, noise)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
                stats = decider.counts()
                self.assertEqual(stats["scheduled"], 260)
                self.assertGreaterEqual(stats["terminal"], 65)
                if mode in ("both", "compact"):
                    self.assertLess(stats["executed"], 260)
                if mode in ("cache", "both"):
                    self.assertEqual(stats["root_hits"], (0, 3, 2, 0, 0, 3)[t])
                    if t == 1:
                        self.assertGreater(stats["hits"], 3)
                else:
                    self.assertEqual(stats["hits"], 0)
            state = expected.next_state
            if t == 1:
                state[0, -1] = game.n  # Same board, distinct last-move plane.
            elif t == 2:
                game.set_komi(4.5)
            elif t == 3:
                with torch.no_grad():
                    self.model.stem.weight.add_(.001)
        modes["both"].reset()
        modes["both"](state, noise)
        self.assertEqual(modes["both"].counts()["hits"], 0)

    def test_train_with_reuse_resets_round_counters_and_saves_evaluation(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "run"
            checkpoint = Path(directory) / "latest.zip"
            args = arguments(["--baseline", "--side", "5", "--device", "cpu", "--games", "4",
                              "--channels", "64", "--blocks", "1", "--simulations", "64",
                              "--steps", "1", "--batch-size", "8", "--iterations", "2", "--horizon", "6",
                              "--reuse", "both", "--verify-search", "--output", str(output),
                              "--checkpoint", str(checkpoint)])
            run(args)
            with ZipFile(checkpoint) as archive:
                settings = json.loads(archive.read("settings.json"))
                self.assertEqual(settings["reuse"], "both")
                self.assertEqual(settings["curriculum_rounds"], 360)
                self.assertIn("optimizer_2.pt", archive.namelist())
                metrics = [json.loads(line) for line in archive.read("metrics.jsonl").splitlines()]
            self.assertEqual(len(metrics), 2)
            for row in metrics:
                counts = row["reuse"]
                self.assertEqual(counts["scheduled"], 4 * 6 * 65)
                self.assertGreater(counts["root_hits"], 0)
                self.assertAlmostEqual(counts["saved_fraction"], counts["hit_fraction"] +
                                       counts["terminal_fraction"] - counts["padding_fraction"])
            matches = json.loads((output / "matches.json").read_text())
            self.assertEqual(matches["search"]["anchor_round"], 1)
            self.assertEqual(matches["search"]["candidate_round"], 2)

    def test_all_finished_skips_inference(self):
        state = self.game.new(4)
        state[:, -3] = 2
        d = ReuseSearch(self.search, "both")
        a = d(state, torch.zeros(4, 55))
        self.assertEqual(d.counts()["executed"], 0)
        self.assertTrue((a.action == self.game.n).all())
        self.assertEqual(float(a.target.sum()), 0.)
        torch.testing.assert_close(a.next_state, state)

    def test_bucket_rounding(self):
        batches = InferenceBatches(self.search)
        self.assertEqual(batches.bucket(0, 128), 0)
        self.assertEqual(batches.bucket(1598, 2048), 1792)
        for n in range(1, 2049):
            self.assertTrue(n <= batches.bucket(n, 2048) <= 2048)

    def test_graph_like_output_aliases_do_not_change_search(self):
        batches = InferenceBatches(self.search, 4)
        original = batches._forward
        buffers = {}

        def static_forward(planes, globals_):
            result = original(planes, globals_)
            return buffers.setdefault(len(result), torch.empty_like(result)).copy_(result)

        state = self.game.new(4)
        state[2:, -3] = 2
        # At width 2 the four live leaves reuse the root's output buffer.
        with patch.object(batches, "_forward", static_forward):
            decide = ReuseSearch(self.search, "compact", batches)
            for _ in range(2):
                noise = torch.randn(4, 55)
                expected = self.search.decide(state, noise)
                actual = decide(state, noise)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
                state = expected.next_state

    def test_stress_is_excluded_from_timing(self):
        self.assertEqual(windows(300, 0), [("full", 0, 300)])
        self.assertEqual(windows(300, 8)[-1], ("late", 292, 300))
        row = dict(seconds=1., active=40, changed=0, mean_tv=0., scheduled=100,
                   hits=20, terminal=10, padding=5, executed=75)
        result = summarize(dict(early=row, stress_25=dict(row, changed=40, seconds=9.)))
        self.assertEqual(result["action_agreement"], 1.)
        self.assertEqual(result["hands_per_second"], 40)
        self.assertEqual(result["saved_fraction"], .25)
        self.assertEqual(result["hit_fraction"], .2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    @torch.no_grad()
    def test_cuda_bucket_replay(self):
        game = TensorGame(3, torch.device("cuda"), liberty_planes=True)
        from python.rl.tensor_fusion import configure
        model = self.model.cuda().half().requires_grad_(False)
        configure(model, "all")
        search = TensorSearch(game, model, 64, backend="triton",
                              root_candidates=16, rescale_q=True)
        d = ReuseSearch(search, "both")
        d.batches.warmup(search, 8)
        state = game.new(8)
        state[-2:, -3] = 2
        for t in range(3):
            noise = torch.randn(8, 55, device="cuda")
            ref = search.decide(state, noise)
            actual = d(state, noise)
            self.assertLess(float((ref.target - actual.target).abs().sum(1).mean()), .02)
            state = ref.next_state
        self.assertGreater(d.counts()["hits"], 0)
        updated = {name: t.clone() for name, t in model.state_dict().items()}
        updated["stem.weight"].mul_(.5)
        model.load_state_dict(updated)
        d.clear_counts()
        ref = search.decide(state, noise)
        actual = d(state, noise)
        self.assertEqual(d.counts()["hits"], 0)
        self.assertLess(float((ref.target - actual.target).abs().sum(1).mean()), .02)
