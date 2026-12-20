from io import BytesIO
import json
import math
import unittest
from zipfile import ZipFile

import torch

from python.rl.tensor_game import TensorGame
from python.tools.probe_tensor_learning import chain_sizes, dataset, train_probe
from python.tools.probe_tensor_scoring import margin, margin_floor, pass_stats, window


class TensorProbeTests(unittest.TestCase):
    def test_replay_preserves_per_round_komi_and_excludes_padding(self):
        archive = BytesIO()
        game = TensorGame(2, torch.device("cpu"))
        state = game.new(1)
        actions = []
        for _ in range(12):
            f = game.features(state)
            action = f.legal.long().argmax(1)
            actions.append(int(action[0]))
            state = game.step(state, action, f.liberties)
        data = BytesIO()
        torch.save(torch.tensor([actions + [game.n] * 22]), data)
        with ZipFile(archive, "w") as z:
            z.writestr("settings.json", json.dumps(dict(side=2, komi=2.5)))
            metrics = []
            for i, komi in enumerate((2.5, 1.5), start=1):
                z.writestr(f"actions_{i}.pt", data.getvalue())
                metrics.append(json.dumps(dict(iteration=i, komi=komi, double_pass=1, unresolved_caps=0)))
            z.writestr("metrics.jsonl", "\n".join(metrics))
        samples = dataset(archive, 2)
        self.assertEqual(samples["game_id"].tolist(), [0, 1])
        self.assertEqual(samples["ply"].tolist(), [12, 12])
        self.assertAlmostEqual(float(samples["margin"].diff()[0]), 1.)
        self.assertAlmostEqual(float(samples["g"][:, -1].diff()[0]), 1 / 12)
        report = train_probe(samples, 2, 1, "liberties_aux_size", seed=37, steps=1, batch=1)
        self.assertTrue(math.isfinite(report["value_mse"]))

    def test_sizes_do_not_encode_representative(self):
        boards = torch.tensor([[1, 1, -3, 0, 0], [2, 2, -3, 0, 0]])
        self.assertEqual(chain_sizes(boards).tolist(), [[2, 2, 1, 0, 0]] * 2)

    def test_two_paired_eyes_only_guarantee_one_neutral_point_each(self):
        # Four stones on a path, with a pair of empties on each end.
        graph = [[1, 4], [0, 2, 5], [1, 3, 6], [2, 7], [0, 5], [1, 4], [2, 7], [3, 6]]
        for color in (1, -1):
            board = [color] * 4 + [0] * 4
            self.assertEqual(margin_floor(board, graph, color), 2)
            board[4] = -5 * color
            self.assertEqual(margin_floor(board, graph, color), 2)
            self.assertEqual(margin_floor(board, graph, -color), -8)

    def test_two_liberties_in_one_region_do_not_protect(self):
        graph = [[1, 3], [0, 2], [1, 3], [2, 0]]
        self.assertEqual(margin_floor([1, 1, 0, 0], graph, 1), -4)

    def test_shared_eye_requires_all_boundary_chains_to_survive(self):
        graph = [[1, 2], [0], [0, 3], [2]]
        self.assertEqual(margin_floor([1, 0, 0, 4], graph, 1), -4)

    def test_singleton_eyes_keep_full_area(self):
        graph = [[1, 2], [0], [0]]
        self.assertEqual(margin_floor([1, 0, 0], graph, 1), 3)

    def test_first_win_stops_only_the_winning_row(self):
        game = TensorGame(2, torch.device("cpu"))
        state = game.new(2)
        state[:, 0] = 1
        state[:, -4] = torch.tensor([1, -1])
        state[:, -3] = 1
        state[:, -2] = 11
        # Black can win immediately. White loses by passing but could play.
        states = []
        moves = torch.tensor([[1, game.n], [game.n, game.n], [2, game.n]])
        for act in moves:
            states.append(state)
            f = game.features(state)
            state = game.step(state, act, f.liberties)
        stats, early, changed = pass_stats(game, torch.stack(states), moves, state, margin(game, state))
        self.assertEqual(stats["missed"], 2)
        self.assertEqual(stats["missed_games"], 1)
        self.assertEqual(stats["saved_moves"], 2)
        self.assertEqual(stats["immediate_reversals"], 1)
        self.assertEqual(changed.tolist(), [True, False])
        self.assertEqual(early.tolist(), [game.n - game.komi] * 2)

    def test_unknown_games_excluded_from_komi(self):
        scores = torch.tensor([1.] * 40 + [-1.] * 88 + [1.] * 128)
        mask = torch.arange(256) < 128
        changed = ~mask
        report = window([(1, 2.5, scores, mask, mask, mask, scores, changed)], 54)
        self.assertEqual(report["known"]["proposed_komi"], 1.5)
        self.assertEqual(report["win_pass"]["proposed_komi"], 3.5)
