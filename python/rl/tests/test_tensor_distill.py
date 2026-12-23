import dataclasses
import json
from pathlib import Path
import tempfile
import unittest

import torch

from python.rl.config import ModelConfig
from python.rl.model import build_model
from python.rl.tensor_distill import MaskedStudent, errors, evaluate, make_examples, train_epoch, validate
from python.rl.tensor_game import TensorGame


class DistillationTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.cfg = ModelConfig(architecture="transformer", board_side=5, channels=64, residual_blocks=1,
                               global_feature_count=9, action_size=151, boundary_features=True)
        self.student = MaskedStudent(self.cfg)
        teacher_cfg = dataclasses.replace(self.cfg, architecture="honeycomb", board_side=3, action_size=55)
        self.teacher = build_model(teacher_cfg, liberty_planes=True).eval().requires_grad_(False)
        self.game = TensorGame(3, torch.device("cpu"), 11.5, liberty_planes=True)

    def test_masked_outputs_and_gradients_match_native_subgraph(self):
        self.assertEqual(int(self.student.active_missing.sum()), 18)
        self.assertEqual(int(self.student.missing_neighbors[self.student.active_ids].sum()), 0)
        with torch.no_grad():
            self.student.boundary_embedding.normal_()
        native = build_model(dataclasses.replace(self.cfg, board_side=3, action_size=55), liberty_planes=True)
        native.load_state_dict(self.student.state_dict())
        x = torch.randn(3, 12, 54)
        g = torch.randn(3, 9)
        for net in (native, self.student):
            out = net(x, g)
            (out.policy_logits.sum() + out.value.sum() + out.ownership.sum()).backward()
        torch.testing.assert_close(native(x, g).as_tuple(), self.student(x, g).as_tuple())
        for a, b in zip(native.parameters(), self.student.parameters()):
            torch.testing.assert_close(a.grad, b.grad)
        full = build_model(self.cfg, liberty_planes=True)
        full.load_state_dict(self.student.state_dict())
        self.assertEqual(int(full.missing_neighbors.sum()), 30)
        self.assertEqual(full(torch.zeros(3, 12, 150), g).policy_logits.shape, (3, 151))

    def test_replay_masks_padding_and_preserves_symmetry_and_komi(self):
        game = self.game
        state = game.new(2)
        actions = []
        for t in range(12):
            f = game.features(state)
            act = f.legal.float().argmax(1) if t < 8 else torch.full((2,), 54)
            actions.append(act)
            state = game.step(state, act, f.liberties)
        a = torch.stack(actions, 1)
        komi = torch.tensor([9.5, 11.5])
        with self.assertRaisesRegex(ValueError, "20 live"):
            make_examples(game, self.teacher, a, komi, 21)
        data = make_examples(game, self.teacher, a, komi, 20)
        b = data.sample(torch.arange(20), self.student.active_symmetries)
        self.assertEqual(int(b.legal[:, -1].sum()), 4)
        torch.testing.assert_close((b.globals[:, -1].abs() * 12).sort().values, komi.repeat_interleave(10))
        self.assertFalse(b.policy[~b.legal].any())
        out = self.teacher(b.planes, b.globals)
        kl, v, own, _ = errors(out, b)
        for e in (kl, v, own):
            torch.testing.assert_close(e, torch.zeros_like(e), atol=1e-6, rtol=0)
        original = self.student.policy.weight.detach().clone()
        opt = torch.optim.AdamW(self.student.parameters())
        train_epoch(self.student, data, opt, 6, 0, 1, 6e-4)
        self.assertFalse(torch.equal(original, self.student.policy.weight))
        self.assertEqual(validate(self.student, data, 7)["early_count"], 4)

    def test_paired_matches_same_opening_by_color_and_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            evaluate(self.game, self.student, self.teacher, 4, 16, path, horizon=6)
            matches = json.loads((path / "matches.json").read_text())
            openings = []
            for key in ("raw", "search"):
                self.assertEqual(matches[key]["unresolved"], 4)
                self.assertEqual(matches[key]["ended_by_12"], 0)
                a = torch.load(path / f"match_{key}.pt", weights_only=True)
                self.assertTrue(torch.equal(a[::2, :4], a[1::2, :4]))
                openings.append(a[:, :4])
            self.assertTrue(torch.equal(*openings))
