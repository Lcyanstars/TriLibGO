import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from python.rl.gui_player import make_player, reply
from python.rl.tensor_game import TensorGame
from python.rl.tensor_search import Decision


class RecordedPlayer:
    def __init__(self):
        self.game = TensorGame(3, torch.device("cpu"), 11.5, liberty_planes=True)

    def decide(self, state, noise):
        self.state = state
        self.noise = noise
        return Decision(torch.tensor([32]), torch.zeros_like(noise), state)


class GuiPlayerTests(unittest.TestCase):
    def test_profiles_and_search_budget(self):
        with patch("python.rl.gui_player.torch.load"), patch("python.rl.gui_player.build_model") as build:
            for side, architecture, komi, roots, budget in (
                    (3, "honeycomb", 11.5, 8, 64), (5, "transformer", 4.5, 16, 128)):
                player = make_player(Path("weights.pt"), side)
                config = build.call_args.args[0]
                self.assertEqual(config.architecture, architecture)
                self.assertEqual(config.board_side, side)
                self.assertEqual(config.boundary_features, side == 5)
                self.assertEqual(config.action_size, player.game.n + 1)
                self.assertEqual(player.game.komi, komi)
                self.assertEqual(player.root_candidates, roots)
                self.assertEqual(sum(n * k for n, k in player.stages), budget)
                self.assertTrue(player.rescale_q)
            with self.assertRaises(ValueError):
                make_player(Path("weights.pt"), 4)

    def test_large_board_replay_and_pass(self):
        player = RecordedPlayer()
        player.game = TensorGame(5, torch.device("cpu"), 4.5, liberty_planes=True)
        reply(player, [149, 137, 1, 8, 12, 16, 20, 26, 150])
        self.assertEqual(player.state[0, -4:].tolist(), [-1, 1, 9, 150])
        self.assertEqual(tuple(player.noise.shape), (1, 151))
        self.assertEqual(player.noise.count_nonzero(), 0)

    def test_reconstructs_history_without_search_noise(self):
        player = RecordedPlayer()
        self.assertEqual(reply(player, [30]), 32)
        self.assertEqual(player.state[0, 30], 31)
        self.assertEqual(player.state[0, -4:].tolist(), [-1, 0, 1, 30])
        self.assertEqual(tuple(player.noise.shape), (1, 55))
        self.assertEqual(player.noise.count_nonzero(), 0)
        reply(player, [])
        self.assertEqual(player.state[0, :54].count_nonzero(), 0)

    def test_rejects_bad_actions_and_early_pass(self):
        for moves in ([-1], [55], [30, 30], [54], [True]):
            with self.subTest(moves=moves), self.assertRaises(ValueError):
                reply(RecordedPlayer(), moves)

    def test_pass_and_game_end(self):
        player = RecordedPlayer()
        moves = [30, 32, 19, 20, 7, 31, 39, 10, 54]
        reply(player, moves)
        self.assertEqual(player.state[0, -3:].tolist(), [1, 9, 54])
        with self.assertRaisesRegex(ValueError, "finished"):
            reply(player, moves + [54])
