import unittest

import torch

from python.rl.config import ModelConfig
from python.rl.model import HoneycombNet
from python.rl.tensor_game import TensorGame
from python.rl.tensor_match import by_seat, checkpoint_match, color_results, match_summary
from python.rl.tensor_search import Decision, TensorSearch, completed_advantage
from python.rl.tensor_train import adjust_komi, arguments, baseline_lr, collect, loss, opening_groups


class BaselineTests(unittest.TestCase):
    def test_defaults(self):
        args = arguments(["--baseline", "--output", "unused"])
        self.assertEqual((args.blocks, args.simulations, args.iterations, args.window), (6, 64, 120, 16))
        self.assertTrue(args.evaluate)
        self.assertTrue(args.auto_komi)
        self.assertTrue(args.mixed_openings)
        self.assertFalse(arguments(["--baseline", "--no-mixed-openings", "--output", "unused"]).mixed_openings)
        self.assertFalse(arguments(["--baseline", "--no-auto-komi", "--output", "unused"]).auto_komi)
        self.assertAlmostEqual(baseline_lr(5, 120), 6e-4)
        self.assertAlmostEqual(baseline_lr(120, 120), 6e-5)
        legacy = arguments(["--output", "unused"])
        self.assertFalse(legacy.baseline)
        self.assertEqual((legacy.blocks, legacy.simulations), (4, 16))

    def test_liberty_inputs_are_chain_id_invariant(self):
        game = TensorGame(3, torch.device("cpu"), liberty_planes=True)
        state = game.new(2)
        a, b = 0, game.adj[0, 0].item()
        state[0, [a, b]] = a + 1
        state[1, [a, b]] = b + 1
        features = game.features(state)
        self.assertEqual(features.planes.shape, (2, 12, 54))
        torch.testing.assert_close(features.planes[0], features.planes[1])
        torch.testing.assert_close(features.globals[0], features.globals[1])
        torch.testing.assert_close(features.planes[:, 6:].sum(1), features.planes[:, :2].sum(1))

    def test_completion_ignores_unvisited_and_bounds_tiny_differences(self):
        logp = torch.zeros(1, 3).log_softmax(1)
        visits = torch.tensor([[4., 4., 0.]])
        advantage = completed_advantage(logp, torch.zeros(1), torch.tensor([[.001, -.001, 99.]]), visits)
        torch.testing.assert_close(advantage, torch.tensor([[.0054, -.0054, 0.]]))
        empty = completed_advantage(logp, torch.ones(1), torch.zeros_like(logp), torch.zeros_like(logp))
        self.assertEqual(empty.abs().sum(), 0)

    def test_baseline_search_targets_and_gradients(self):
        torch.manual_seed(2)
        game = TensorGame(2, torch.device("cpu"), opening=0, liberty_planes=True)
        model = HoneycombNet(ModelConfig(board_side=2, channels=16, residual_blocks=1,
                                          global_feature_count=9), liberty_planes=True)
        engine = TensorSearch(game, model, 16, rescale_q=True)
        chunk = collect(game, engine.decide, 4, 4)
        active = chunk.state[:, :, -3] < 2
        torch.testing.assert_close(chunk.target.sum(-1), active.float())
        objective = loss(model, game, chunk, torch.arange(4))
        address = game.device_komi.data_ptr()
        game.set_komi(5.5)
        self.assertEqual(address, game.device_komi.data_ptr())
        self.assertEqual(float(chunk.komi), 2.5)
        torch.testing.assert_close(loss(model, game, chunk, torch.arange(4)), objective)
        objective.backward()
        self.assertTrue(torch.isfinite(objective))
        self.assertTrue(torch.isfinite(model.stem.weight.grad).all())
        self.assertIsNone(model.liberties)

    def test_mixed_openings_with_reused_graph_outputs(self):
        game = TensorGame(3, torch.device("cpu"), liberty_planes=True)
        batch = 256
        self.assertEqual(opening_groups(batch, True), {
            "normal": slice(0, 64), "explore": slice(64, 128), "random": slice(128, 256)})
        buffer = game.new(batch)
        noises = []

        def decide(state, noise):
            noises.append(noise.clone())
            f = game.features(state)
            action = f.legal.long().argmax(1)
            target = torch.zeros_like(noise).scatter_(1, action[:, None], 1.)
            buffer.copy_(game.step(state, action, f.liberties))
            return Decision(action, target, buffer)

        torch.manual_seed(42)
        plain = collect(game, decide, batch, 6)
        original = noises.copy()
        noises.clear()
        torch.manual_seed(42)
        mixed = collect(game, decide, batch, 6, mixed_openings=True)
        self.assertTrue(plain.trainable.all())
        self.assertEqual(int(mixed.trainable.sum()), 6 * batch - 256)
        self.assertFalse(mixed.trainable[:2, 128:].any())
        torch.testing.assert_close(mixed.target.sum(-1), mixed.trainable.float())
        self.assertGreater(mixed.actions[0, 128:].unique().numel(), 30)
        for ply, noise in enumerate(noises):
            if ply < 4:
                original[ply][64:128] *= 2
            torch.testing.assert_close(noise, original[ply])
            state = mixed.state[ply]
            f = game.features(state)
            action = mixed.actions[ply]
            self.assertTrue(f.legal.gather(1, action[:, None]).all())
            if ply < 2:
                expected = noise[128:, :-1].masked_fill(~f.legal[128:, :-1], -torch.inf).argmax(1)
                torch.testing.assert_close(action[128:], expected)
            else:
                torch.testing.assert_close(action, f.legal.long().argmax(1))
            if ply + 1 < len(noises):
                torch.testing.assert_close(game.step(state, action, f.liberties), mixed.state[ply + 1])

    def test_color_rates_exclude_unresolved_and_keep_draws(self):
        known = torch.tensor([True, True, True, False])
        margin = torch.tensor([1., -1., 0., 1.])
        stats = color_results(margin, known)
        self.assertEqual((stats["black_win_rate"], stats["white_win_rate"]), (1/3, 1/3))
        self.assertEqual((stats["draws"], stats["unresolved"]), (1, 1))
        self.assertIsNone(color_results(margin, ~torch.ones_like(known))["black_win_rate"])
        seats = by_seat(margin, known, torch.tensor([1, -1, 1, -1]))
        self.assertEqual(seats["as_black"]["win_rate"], .5)
        self.assertEqual(seats["as_white"]["win_rate"], 0)
        self.assertEqual(seats["as_white"]["unresolved"], 1)

    def test_komi_adjustment_direction_and_minimum_coverage(self):
        records = [dict(known=200, black_wins=120, draws=0, games=256)]
        self.assertEqual(adjust_komi(2.5, records, 54), 3.5)
        records[0]["black_wins"] = 100
        self.assertEqual(adjust_komi(2.5, records, 54), 2.5)
        records[0]["black_wins"] = 80
        self.assertEqual(adjust_komi(2.5, records, 54), 1.5)
        records[0]["known"] = 90
        self.assertEqual(adjust_komi(2.5, records, 54), 2.5)

    def test_swapping_identical_models_cannot_pass(self):
        game = TensorGame(2, torch.device("cpu"))
        model = HoneycombNet(ModelConfig(board_side=2, channels=16, residual_blocks=1)).eval()
        engine = TensorSearch(game, model)
        stats, record = checkpoint_match(engine, engine, None, None, 128, 24, False)
        torch.testing.assert_close(record[::2], record[1::2])
        self.assertEqual(stats["wins"], stats["losses"])
        self.assertFalse(stats["passed"])
        known = torch.ones(128, dtype=torch.bool)
        self.assertTrue(match_summary(torch.ones(128), known, 37)["passed"])
        known[::2] = False
        result = match_summary(torch.ones(128), known, 37)
        self.assertEqual(result["unresolved"], 64)
        self.assertFalse(result["passed"])
