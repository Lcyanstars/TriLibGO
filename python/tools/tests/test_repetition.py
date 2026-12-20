from collections import Counter
import json
from pathlib import Path
import unittest

from python.rl.game import GameConfig, GameState, Move
from python.tools.probe_repetition import action_warnings, first_draw, position_key


class RepetitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = Path(__file__).resolve().parents[3] / "records/baseline1_review.jsonl"
        cls.records = list(map(json.loads, fixture.read_text(encoding="utf-8").splitlines()))

    def replay(self, number, plies):
        record = self.records[number - 1]
        game = GameState(GameConfig(side_length=3, komi=record["komi"], opening_no_pass_moves=8,
                                    cleanup_dead_stones=False))
        visits = Counter({position_key(game): 1})
        for m in record["moves"][:plies]:
            game.apply_move(Move.pass_turn() if m["action"] == 54 else Move.place(m["action"]))
            visits[position_key(game)] += 1
        return game, visits

    def test_second_visit_and_immediate_draw_are_different(self):
        self.assertEqual(first_draw(self.records[6], check_warnings=True), [86, 90, 94])
        for ply, expected in [(85, 0), (89, 1), (93, 2)]:
            game, visits = self.replay(7, ply)
            flags = action_warnings(game, visits)
            point = self.records[6]["moves"][ply]["action"]
            self.assertEqual(game.topology.labels[point], "A10")
            self.assertEqual(flags[point], expected)
            self.assertEqual(sum(flags), expected)

    def test_warning_includes_pass_but_double_pass_scores(self):
        game, visits = self.replay(7, 92)
        self.assertEqual(action_warnings(game, visits)[-1], 1)
        game.apply_move(Move.pass_turn())
        self.assertEqual(action_warnings(game, visits)[-1], 0)
        self.assertIsNone(first_draw(self.records[3]))

    def test_ko_rights_distinguish_positions(self):
        game, _ = self.replay(4, 34)
        key = position_key(game)
        self.assertEqual(game.topology.labels[key[3]], "F6")
        self.assertFalse(game.is_legal(Move.place(key[3])))
        game.apply_move(Move.pass_turn())
        self.assertEqual(position_key(game)[3], -1)
        self.assertNotEqual(position_key(game), key)
        ordinary, _ = self.replay(4, 17)
        self.assertEqual(ordinary.last_move_captures, 1)
        self.assertEqual(position_key(ordinary)[3], -1)
