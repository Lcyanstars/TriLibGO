from __future__ import annotations

import unittest

from python.rl.config import ExperimentConfig
from python.rl.game import Move, Stone
from python.rl.game_lifecycle import finalize_game, game_config_from_experiment, new_game_from_config


class GameLifecycleTests(unittest.TestCase):
    def test_game_config_from_experiment_maps_rules_once(self) -> None:
        cfg = ExperimentConfig()
        cfg.model.board_side = 3
        cfg.rules.komi = 2.5
        cfg.rules.allow_suicide = True
        cfg.rules.opening_no_pass_moves = 4
        cfg.rules.cleanup_dead_stones = True
        cfg.rules.cleanup_dead_stones_mode = "simple"
        cfg.rules.cleanup_candidate_max_liberties = 2
        cfg.rules.cleanup_local_search_depth = 5
        cfg.rules.cleanup_local_search_nodes = 77
        cfg.rules.cleanup_preserve_seki = False
        cfg.rules.cleanup_mark_unresolved = False

        game_cfg = game_config_from_experiment(cfg)

        self.assertEqual(game_cfg.side_length, 3)
        self.assertEqual(game_cfg.komi, 2.5)
        self.assertTrue(game_cfg.allow_suicide)
        self.assertEqual(game_cfg.opening_no_pass_moves, 4)
        self.assertEqual(game_cfg.cleanup_dead_stones_mode, "simple")
        self.assertEqual(game_cfg.cleanup_candidate_max_liberties, 2)
        self.assertEqual(game_cfg.cleanup_local_search_depth, 5)
        self.assertEqual(game_cfg.cleanup_local_search_nodes, 77)
        self.assertFalse(game_cfg.cleanup_preserve_seki)
        self.assertFalse(game_cfg.cleanup_mark_unresolved)

    def test_new_game_from_config_can_override_komi(self) -> None:
        cfg = ExperimentConfig()
        cfg.model.board_side = 2
        cfg.rules.komi = 1.5

        game = new_game_from_config(cfg, komi=3.25)

        self.assertEqual(game.config.side_length, 2)
        self.assertEqual(game.config.komi, 3.25)

    def test_finalize_game_marks_max_moves_and_cleaned_vertices(self) -> None:
        cfg = ExperimentConfig()
        cfg.model.board_side = 2
        cfg.selfplay.max_moves = 12
        cfg.rules.komi = 0.5
        cfg.rules.cleanup_dead_stones = True
        cfg.rules.cleanup_dead_stones_mode = "simple"
        game = new_game_from_config(cfg)
        board = [Stone.EMPTY] * game.topology.vertex_count
        board[11] = Stone.WHITE
        for index in (1, 5, 10, 14):
            board[index] = Stone.BLACK
        game.board = board
        game.board_history = [board.copy()]
        game.move_history = [Move.place(0)] * cfg.selfplay.max_moves

        finalized = finalize_game(game, cfg)

        self.assertEqual(finalized.end_reason, "max_moves")
        self.assertEqual(finalized.cleaned_dead_vertices, [11])
        self.assertEqual(finalized.board_before_cleanup[11], Stone.WHITE)
        self.assertEqual(game.board[11], Stone.EMPTY)
        self.assertEqual(finalized.result.white, 0.5)
        self.assertGreater(finalized.result.black, 4.0)

    def test_finalize_game_preserves_cleaned_vertices_after_double_pass_cleanup(self) -> None:
        cfg = ExperimentConfig()
        cfg.model.board_side = 2
        cfg.selfplay.max_moves = 12
        cfg.rules.komi = 0.5
        cfg.rules.opening_no_pass_moves = 0
        cfg.rules.cleanup_dead_stones = True
        cfg.rules.cleanup_dead_stones_mode = "simple"
        game = new_game_from_config(cfg)
        board = [Stone.EMPTY] * game.topology.vertex_count
        board[11] = Stone.WHITE
        for index in (1, 5, 10, 14):
            board[index] = Stone.BLACK
        game.board = board
        game.board_history = [board.copy()]
        game.hash_history = [game.compute_hash()]

        game.apply_move(Move.pass_turn())
        game.apply_move(Move.pass_turn())
        finalized = finalize_game(game, cfg)

        self.assertEqual(finalized.end_reason, "double_pass")
        self.assertEqual(game.cleaned_dead_stones, 1)
        self.assertEqual(finalized.cleaned_dead_vertices, [11])
        self.assertEqual(finalized.board_before_cleanup[11], Stone.WHITE)


if __name__ == "__main__":
    unittest.main()
