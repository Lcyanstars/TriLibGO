import json
import unittest

import torch

from python.rl.model import ModelOutputs
from python.rl.tensor_game import TensorGame
from python.rl.tensor_metrics import LearnerStats
from python.rl.tensor_train import Chunk, loss, replay_steps, replay_weights, stable_komi


def window(komi, wins, state=None, known=100):
    row = dict(games=100, known=known, black_wins=wins, draws=0)
    for _ in range(10):
        komi, state = stable_komi(komi, row, 150, state)
    return komi, state


class FreshRunTests(unittest.TestCase):
    def test_replay_warmup_budget(self):
        steps = [replay_steps(178, n, 16) for n in range(1, 17)]
        self.assertEqual([steps[i-1] for i in (1, 4, 8, 16)], [11, 44, 89, 178])
        self.assertEqual(sum(steps) + 104 * 178, 20025)
        self.assertEqual(replay_steps(1, 1, 16), 1)

    def test_final_sampling_cap_redistributes_within_each_game(self):
        valid = torch.ones(240, 4, dtype=torch.bool)
        valid[:4, 1] = False
        valid[150:, 1] = False
        valid[:, 3] = False
        kl = torch.zeros_like(valid, dtype=torch.float)
        kl[0, 0] = .0001
        kl[4:6, 1] = 1.
        kl[~valid] = 100.
        for fraction in (.25, 1.):
            weights = replay_weights(kl, valid, fraction)
            self.assertEqual(weights[0, 0].item(), 4.)
            self.assertEqual(weights[4, 1].item(), 4.)
            self.assertLessEqual(weights.max().item(), 4.)
            self.assertGreaterEqual(weights[valid].min().item(), 1 - fraction)
            self.assertFalse(weights[~valid].any())
            torch.testing.assert_close(weights.sum(0), valid.float().sum(0))
            torch.testing.assert_close(weights[1:, 0], torch.full((239,), 236 / 239))
            torch.testing.assert_close(weights[:, 2], torch.ones(240))

    def test_stable_komi_uses_persistent_evidence_at_same_komi(self):
        k, state = window(5.5, 44)
        self.assertEqual(k, 5.5)
        k, state = window(k, 44, json.loads(json.dumps(state)))
        self.assertEqual(k, 4.5)
        # One strong but not extreme window cannot immediately reverse a step.
        k, state = window(k, 59, state)
        self.assertEqual(k, 4.5)
        self.assertEqual(window(k, 56, state)[0], 5.5)
        self.assertEqual(window(3.5, 56, state)[0], 3.5)

    def test_stable_komi_coverage_and_direction(self):
        self.assertEqual(window(5.5, 75, known=75)[0], 5.5)
        self.assertEqual(window(5.5, 58)[0], 6.5)
        self.assertEqual(window(5.5, 42)[0], 4.5)
        self.assertEqual(window(149.5, 80)[0], 149.5)
        state = None
        for _ in range(9):
            k, state = stable_komi(5.5, dict(games=32, known=32, black_wins=3, draws=0), 150, state)
            self.assertEqual(k, 5.5)

    def test_bce_uses_raw_logit_and_masks_unresolved(self):
        # Identical black-to-move inputs. First game has a certified black win, second is unresolved.
        game = TensorGame(3, torch.device("cpu"), komi=5.5, liberty_planes=True)
        state = game.new(2)
        flags = torch.tensor([False, False])
        pi = torch.zeros(1, 2, game.n + 1)
        pi[:, :, 0] = 1
        chunk = Chunk(state[None], pi, torch.ones(2, game.n), flags, torch.tensor([True, False]),
                      torch.zeros(1, 2), game.device_komi, torch.ones(1, 2, dtype=torch.bool))
        raw = torch.tensor([-5., -5.], requires_grad=True)

        def model(x, globals_):
            return ModelOutputs(torch.zeros(2, game.n + 1), raw.tanh(), torch.zeros(2, game.n),
                                torch.zeros(2), value_logit=raw)

        model.training = False
        stats = LearnerStats()
        objective = loss(model, game, chunk, torch.arange(2), stats, "bce")
        objective.backward()
        self.assertLess(raw.grad[0].item(), -.99)
        self.assertEqual(raw.grad[1].item(), 0.)
        stats.norms.append(raw.grad.norm())
        row = stats.summary(2)
        self.assertAlmostEqual(row["value_loss"], 10., places=4)
        self.assertAlmostEqual(row["value_mse"], 4., places=3)
        self.assertEqual(row["known_samples"], 1)
        self.assertAlmostEqual(row["policy_ce"] + .5 * row["value_loss"], objective.item(), places=5)

    def test_sampling_masks_and_preserves_game_mass(self):
        valid = torch.tensor([[0, 1, 0], [1, 1, 0], [1, 0, 0]], dtype=torch.bool)
        kl = torch.tensor([[50., 0., 1.], [0., 0., 2.], [1., 1., 0.]])
        weights = replay_weights(kl, valid, .25)
        torch.testing.assert_close(weights.sum(0), valid.float().sum(0))
        torch.testing.assert_close(weights[:, 0], torch.tensor([0., .75, 1.25]))
        torch.testing.assert_close(weights[:, 1], valid[:, 1].float())
        self.assertFalse(weights[~valid].any())
        torch.testing.assert_close(replay_weights(kl, valid, 0.), valid.float())
