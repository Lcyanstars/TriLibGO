from __future__ import annotations

import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from python.rl.arena import benchmark
from python.rl.config import ExperimentConfig, MCTSConfig
from python.rl.eval import evaluate_candidate
from python.rl.game import GameConfig, GameState, Move, Stone
from python.rl.mcts import MCTS
from python.rl.model import build_model
from python.rl.selfplay import generate_concurrent_games
from python.rl.tactics import drills, measure, warm_start
from python.rl.train import resolve_device


class HoneycombTests(unittest.TestCase):
    def setUp(self):
        cfg = ExperimentConfig()
        cfg.model.architecture = "honeycomb"
        cfg.model.board_side = 2
        cfg.model.channels = 16
        cfg.model.residual_blocks = 2
        cfg.rules.cleanup_dead_stones = False
        cfg.rules.opening_no_pass_moves = 4
        cfg.evaluation.opening_moves = 4
        cfg.selfplay.max_moves = 10
        cfg.mcts.simulations = 4
        cfg.mcts.simulation_batch_size = 2
        self.cfg = cfg
        self.cpu = torch.device("cpu")
        self.model = build_model(cfg.model)

    def test_fast_legality_matches_full_trials(self):
        rng = random.Random(71)
        for suicide in (True, False):
            state = GameState(GameConfig(side_length=2, allow_suicide=suicide, cleanup_dead_stones=False))
            for _ in range(60):
                if state.finished:
                    break
                expected = []
                for vertex, stone in enumerate(state.board):
                    if stone != Stone.EMPTY:
                        continue
                    trial = state.copy()
                    trial.apply_move(Move.place(vertex))
                    if not suicide and trial.collect_group(vertex)[1] == 0:
                        continue
                    if len(state.hash_history) >= 2 and trial.compute_hash() == state.hash_history[-2]:
                        continue
                    expected.append(Move.place(vertex))
                self.assertEqual(state.legal_moves(), expected + [Move.pass_turn()])
                state.apply_move(rng.choice(expected or [Move.pass_turn()]))

    def test_rotation_permutes_local_outputs_and_preserves_global_outputs(self):
        state = GameState(GameConfig(side_length=2))
        positions = state.topology.positions
        perm = [min(range(len(positions)), key=lambda i: abs(positions[i].x + p.x)
                    + abs(positions[i].y + p.y)) for p in positions]
        planes = torch.randn(2, 6, len(positions))
        globals_ = torch.randn(2, 8)
        normal = self.model(planes, globals_)
        rotated = self.model(planes[:, :, perm], globals_)
        torch.testing.assert_close(normal.policy_logits[:, perm + [-1]], rotated.policy_logits)
        torch.testing.assert_close(normal.liberty_logits[:, :, perm], rotated.liberty_logits)
        torch.testing.assert_close(normal.ownership[:, perm], rotated.ownership)
        torch.testing.assert_close(normal.value, rotated.value)
        torch.testing.assert_close(normal.score, rotated.score)

    def test_batched_search_matches_single_search_and_coalesces_requests(self):
        states = [GameState(GameConfig(side_length=2)) for _ in range(3)]
        states[1].apply_move(Move.place(0))
        search = MCTS(self.model, self.cfg.mcts, self.cpu, root_noise_enabled=False)
        expected = [search.run(s) for s in states]
        with patch.object(search, "_evaluate_many", wraps=search._evaluate_many) as evaluate:
            results = search.run_tasks([search.search(s) for s in states])
        self.assertEqual([len(call.args[0]) for call in evaluate.call_args_list], [3, 6, 6])
        for a, b in zip(expected, results):
            np.testing.assert_allclose(a.policy, b.policy)
        self.assertEqual(results[1].policy[0], 0)

    def test_gumbel_uses_each_candidate_once_and_backs_up_opponent_values(self):
        state = GameState(GameConfig(side_length=2, opening_no_pass_moves=4))
        cfg = MCTSConfig(simulations=4, simulation_batch_size=4, gumbel_candidates=4)
        search = MCTS(self.model, cfg, self.cpu, root_noise_enabled=False)
        visited = []

        def evaluate(states):
            outputs = []
            for s in states:
                action = s.move_history[-1].index if s.move_history else -1
                if action >= 0:
                    visited.append(action)
                outputs.append((np.zeros(25, dtype=np.float32), -1 if action == 2 else 0, 0, list(range(24))))
            return outputs

        with patch.object(search, "_evaluate_many", side_effect=evaluate):
            result = search.run(state)
        self.assertEqual(sorted(visited), [0, 1, 2, 3])
        self.assertEqual(result.best_action(), 2)
        self.assertGreater(result.policy[2], result.policy[1])
        self.assertGreater(result.policy[10], 0)
        self.assertEqual(result.policy[-1], 0)
        self.assertAlmostEqual(float(result.policy.sum()), 1, places=5)

    def test_gumbel_noise_is_excluded_from_policy_target(self):
        state = GameState(GameConfig(side_length=2))
        cfg = MCTSConfig(simulations=2, gumbel_candidates=2, gumbel_q_scale=0)
        search = MCTS(self.model, cfg, self.cpu)
        with patch("numpy.random.gumbel", return_value=np.eye(25)[3] * 100):
            a = search.run(state)
        with patch("numpy.random.gumbel", return_value=np.eye(25)[5] * 100):
            b = search.run(state)
        self.assertEqual((a.best_action(), b.best_action()), (3, 5))
        np.testing.assert_allclose(a.policy, b.policy)

    def test_paired_evaluation(self):
        with patch("python.rl.eval.play_match", return_value=1) as match:
            result = evaluate_candidate(self.model, self.model, self.cfg, games_override=4, opening_seed=7)
        self.assertEqual([call.args[-1] for call in match.call_args_list], [7, 7, 8, 8])
        self.assertEqual((result.wins, result.losses), (2, 2))
        for opponent in ("random", "greedy"):
            report = benchmark(self.model, self.cfg, opponent, 2, 0, 12)
            self.assertEqual(report, benchmark(self.model, self.cfg, opponent, 2, 0, 12))
            self.assertEqual(report["games"], 4)

    def test_drills_are_legal_and_local(self):
        data = drills(self.cfg, 12, 31)
        for d in data:
            for answer in d.answers:
                state = d.state.copy()
                self.assertTrue(state.is_legal(Move.place(answer)))
                state.apply_move(Move.place(answer))
                self.assertEqual(state.last_move_captures > 0, d.kind == "capture")
                self.assertGreaterEqual(state.collect_group(answer)[1], 2)
        self.cfg.training.tactic_steps = 1
        self.cfg.training.tactic_positions = 8
        warm_start(self.model, self.cfg, self.cpu)
        self.assertEqual(measure(self.model, self.cfg, data, self.cpu)["extend_n"], 6)

    def test_no_silent_cuda_fallback(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), self.cpu)
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                resolve_device("cuda")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_selfplay(self):
        device = torch.device("cuda")
        games = generate_concurrent_games(self.model.to(device), self.cfg, device, 2, 1, 1)
        self.assertEqual(len(games), 2)
        self.assertTrue(all(samples for samples, _ in games))
