import random
import unittest

import numpy as np
import torch

from python.rl.config import ModelConfig
from python.rl.encoder import encode_state, liberty_global_features, liberty_target_classes, move_to_action
from python.rl.game import GameConfig, GameState, Move, Stone
from python.rl.model import build_model
from python.rl.tensor_game import TensorGame
from python.rl.tensor_search import TensorSearch
from python.rl.tensor_train import arena, decision_fn, verify_search
from python.tools.audit_endings import secure_floor, score_variants
from python.tools.check_search_precision import sample_states, sweep_batches


class TensorTests(unittest.TestCase):
    @torch.no_grad()
    def test_fp16_arena_uses_selfplay_weights_for_raw_and_search(self):
        game = TensorGame(2, torch.device("cpu"))
        model = build_model(ModelConfig(architecture="honeycomb", board_side=2,
                                        channels=16, residual_blocks=1)).eval().half()
        engine = TensorSearch(game, model)
        seen = []
        hook = model.stem.register_forward_hook(lambda _, inputs, output: seen.append(output.dtype))
        self.addCleanup(hook.remove)
        for search in (False, True):
            seen.clear()
            rows = arena(engine, engine.decide, 4, 6, search)
            self.assertEqual(set(seen), {torch.float16})
            self.assertEqual({r["inference_dtype"] for r in rows}, {"float16"})
            self.assertEqual({r["search"] for r in rows}, {search})
        f = game.features(game.new(1))
        logits, value = engine.masked_policy_value(f)
        self.assertEqual(logits.dtype, torch.float32)
        self.assertEqual(value.dtype, torch.float32)
        self.assertEqual(float(logits[0, game.n]), -1e9)

    def verify_games(self, device, sides=(2, 3, 4, 5, 6)):
        rng = random.Random(137)
        for side in sides:
            env = TensorGame(side, device)
            states = [GameState(GameConfig(side_length=side, opening_no_pass_moves=8,
                                            cleanup_dead_stones=False)) for _ in range(4)]
            x = env.new(len(states))
            for step in range(min(2 * env.n, 120)):
                f = env.features(x)
                actions = []
                for i, s in enumerate(states):
                    moves = s.legal_moves()
                    self.assertEqual([move_to_action(m, s) for m in moves],
                                     torch.where(f.legal[i])[0].tolist())
                    np.testing.assert_array_equal(encode_state(s), f.planes[i].cpu().numpy())
                    np.testing.assert_allclose(liberty_global_features(s), f.globals[i].cpu().numpy(), atol=1e-6)
                    np.testing.assert_array_equal(liberty_target_classes(s), f.classes[i].cpu().numpy())
                    if s.finished:
                        actions.append(env.n)
                        continue
                    m = Move.pass_turn() if i == 0 and step >= 10 else rng.choice(moves)
                    actions.append(move_to_action(m, s))
                    s.apply_move(m)
                x = env.step(x, torch.tensor(actions, device=device), f.liberties)
            own = env.ownership(x)
            secure = env.secure_points(x)
            for i, s in enumerate(states):
                np.testing.assert_array_equal(own[i].cpu().numpy(), s.ownership_map())
                self.assertEqual((secure[i] == 1).sum().item(), secure_floor(s, Stone.BLACK))
                self.assertEqual((secure[i] == -1).sum().item(), secure_floor(s, Stone.WHITE))

    def test_differential(self):
        self.verify_games(torch.device("cpu"))

    def test_live_samples_exclude_padding_and_keep_last_decision(self):
        game = TensorGame(3, torch.device("cpu"), opening=0)
        actions = torch.tensor([[game.n, game.n, game.n, game.n], [0, 1, 2, 3]])
        sampled = sample_states(game, actions)
        self.assertEqual(sampled["last"][:, -2].tolist(), [1, 3])
        self.assertEqual(sampled["middle"][:, -2].tolist(), [1, 2])
        self.assertTrue(all((state[:, -3] < 2).all() for state in sampled.values()))
        with self.assertRaises(ValueError):
            sample_states(game, torch.tensor([[0, 0]]))

    def test_batch_sweep_rotates_same_positions(self):
        game = TensorGame(2, torch.device("cpu"))
        model = build_model(ModelConfig(architecture="honeycomb", board_side=2,
                                        channels=16, residual_blocks=1)).eval()
        records = list(sweep_batches(game, model, game.new(8), 16, 37, (4, 8)))
        self.assertEqual([r["batch"] for r in records], [4, 8, 8, 4])
        self.assertTrue(all(r["positions"] == 8 and r["rate"] > 0 for r in records))
        self.assertEqual(records[0]["different"], 0)
        self.assertEqual(records[3]["different"], 0)

    def test_shortcuts_preserve_search_and_targets(self):
        torch.manual_seed(37)
        for side, simulations in ((2, 16), (3, 64), (4, 32)):
            game = TensorGame(side, torch.device("cpu"))
            model = build_model(ModelConfig(architecture="honeycomb", board_side=side,
                                            channels=16, residual_blocks=1)).eval()
            search = TensorSearch(game, model, simulations)
            result = verify_search(search, model, search.decide, 8, simulations, False)
            self.assertGreater(result["terminal"], 0)
            self.assertEqual(result["action_agreement"], 1)
            self.assertEqual(result["mean_policy_tv"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_triton_graph_against_reference(self):
        try:
            import triton
        except ImportError:
            self.skipTest("Triton unavailable")
        torch.manual_seed(37)
        for side in (3, 4, 5):
            game = TensorGame(side, torch.device("cuda"))
            model = build_model(ModelConfig(architecture="honeycomb", board_side=side,
                                            channels=64, residual_blocks=4)).cuda().eval()
            search = TensorSearch(game, model, 64, backend="triton", root_candidates=16 if side == 5 else 8)
            decide = decision_fn(search, 16, True)
            result = verify_search(search, model, decide, 16, 64, False)
            self.assertEqual(result["action_agreement"], 1)
            states = game.new(128)
            states[:, :game.n].random_(-1, 2)
            states[:, -3] = 2
            expected = game.ownership(states).sum(1)
            torch.testing.assert_close(search.kernels.terminal_scores(states, search.score_adj), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_gpu(self):
        self.verify_games(torch.device("cuda"), (3, 4))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_graph_replay_matches_eager_with_changing_inputs(self):
        torch.manual_seed(37)
        game = TensorGame(3, torch.device("cuda"))
        model = build_model(ModelConfig(architecture="honeycomb", board_side=3,
                                        channels=64, residual_blocks=4)).cuda().eval()
        search = TensorSearch(game, model)
        replay = decision_fn(search, 4, True)
        state = game.new(4)
        for _ in range(3):
            noise = torch.rand(4, game.n + 1, device=game.device)
            expected = search.decide(state, noise)
            actual = replay(state, noise)
            torch.testing.assert_close(actual, expected)
            state = actual.next_state

    def test_search(self):
        torch.manual_seed(11)
        for side in (2, 4):
            env = TensorGame(side, torch.device("cpu"), opening=0)
            model = build_model(ModelConfig(architecture="honeycomb", board_side=side,
                                            channels=16, residual_blocks=1))
            search = TensorSearch(env, model)
            x = env.new(3)
            x = env.step(x, torch.tensor([0, env.n, env.n]), env.features(x).liberties)
            x = env.step(x, torch.tensor([1, 1, env.n]), env.features(x).liberties)
            # Avoid exact root ties on symmetric boards: last-bit differences
            # in batched matmul can otherwise change the halving survivors.
            noise = torch.rand(3, env.n + 1)
            decision = search.decide(x, noise)
            self.assertTrue((decision.target[~env.features(x).legal] == 0).all())
            torch.testing.assert_close(decision.target.sum(1), torch.tensor([1., 1., 0.]))
            self.assertTrue(torch.equal(decision.next_state[2], x[2]))
            for i in range(2):
                solo = search.decide(x[i:i+1], noise[i:i+1])
                torch.testing.assert_close(decision.target[i], solo.target[0], atol=1e-5, rtol=1e-4)
                self.assertEqual(int(decision.action[i]), int(solo.action[0]))

    def test_ko_and_shared_liberties(self):
        env = TensorGame(3, torch.device("cpu"), opening=0)
        s = GameState(GameConfig(side_length=3, cleanup_dead_stones=False))
        x = env.new(1)
        rng = random.Random(912)
        ko_count = 0
        for _ in range(750):
            f = env.features(x)
            legal = [move_to_action(m, s) for m in s.legal_moves()]
            self.assertEqual(legal, torch.where(f.legal[0])[0].tolist())
            if s.last_move_captures == 1:
                for vertex, stone in enumerate(s.board_history[-2]):
                    if stone != Stone.EMPTY and s.board[vertex] == Stone.EMPTY:
                        ko_count += int(s.capture_count_for_move(vertex) == 1 and vertex not in legal)
            if len(legal) == 1 and s.consecutive_passes:
                x = env.new(1)
                s = GameState(s.config)
                continue
            action = rng.choice(legal[:-1] or legal)
            s.apply_move(Move.pass_turn() if action == env.n else Move.place(action))
            x = env.step(x, torch.tensor([action]), f.liberties)
        self.assertGreater(ko_count, 0)

    def test_large_atari_is_not_secure(self):
        env = TensorGame(3, torch.device("cpu"))
        x = env.new(1)
        x[:, :54] = -1
        x[:, 26] = 0
        x[:, -2] = 108
        self.assertEqual(env.ownership(x).sum().item(), -54)
        self.assertEqual(env.secure_points(x).abs().sum().item(), 0)
        f = env.features(x)
        self.assertTrue(f.legal[0, 26])
        after = env.step(x, torch.tensor([26]), f.liberties)
        self.assertEqual(env.ownership(after).sum().item(), 54)

    def test_two_eyes_and_enclosed_atari(self):
        s = GameState(GameConfig(side_length=3, komi=2.5, cleanup_dead_stones=False))
        # Single white stone adjacent to the pocket's only empty point.
        s.board = [Stone.BLACK] * 54
        for label in ("B7", "A3", "E5"):
            s.board[next(i for i, text in s.topology.labels.items() if text == label)] = Stone.EMPTY
        s.board[52] = Stone.WHITE
        scores = score_variants(s)
        self.assertEqual(scores["secure"]["ws"], 0)
        self.assertEqual(scores["secure"]["margin"], 51.5)

    def test_shared_last_liberty_cannot_certify_either_side(self):
        s = GameState(GameConfig(side_length=3, komi=2.5))
        s.board = [Stone.BLACK] * 54
        s.board[51] = Stone.EMPTY
        s.board[52] = Stone.WHITE
        scores = score_variants(s)
        self.assertEqual(scores["secure"], scores["raw"])
        self.assertEqual(scores["simple"]["neutral"], 54)


if __name__ == "__main__":
    unittest.main()
