import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import torch

from python.rl.config import ModelConfig
from python.rl.model import build_model, honeycomb_geometry
from python.rl.tensor_game import TensorGame
from python.rl.tensor_search import TensorSearch
from python.rl.tensor_train import arguments, load_baseline, run, transform_samples
from python.rl.topology import BoardTopology


class TransformerTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(37)
        self.game = TensorGame(5, torch.device("cpu"), 5.5, liberty_planes=True)

    def model(self, width=64, blocks=1, architecture="transformer"):
        cfg = ModelConfig(architecture=architecture, board_side=5, channels=width,
                          residual_blocks=blocks, global_feature_count=9, action_size=151)
        return build_model(cfg, liberty_planes=True)

    def test_symmetries_preserve_edges_and_align_labels(self):
        game = self.game
        board = BoardTopology(5)
        xy, slots, perms = honeycomb_geometry(board)
        self.assertEqual(xy.shape, (150, 2))
        for i, row in enumerate(slots.view(-1, 4).tolist()):
            self.assertEqual(row[0], i)
            self.assertEqual(set(row[1:]) - {150}, set(board.adjacency[i]))
        self.assertEqual(perms.unique(dim=0).shape, (12, 151))
        for perm in perms.tolist():
            self.assertEqual(sorted(perm), list(range(151)))
            self.assertEqual(perm[-1], 150)
            for i, ns in enumerate(board.adjacency):
                self.assertEqual({perm[j] for j in ns}, set(board.adjacency[perm[i]]))
        state = game.new(12)
        for i in range(8):
            f = game.features(state)
            state = game.step(state, torch.multinomial(f.legal.float(), 1).flatten(), f.liberties)
        f = game.features(state)
        pi = f.legal.float() * torch.rand_like(f.legal, dtype=torch.float32)
        pi /= pi.sum(1, keepdim=True)
        owner = state[:, :150].sign()
        trans, targets, area = transform_samples(f, pi, owner, perms)
        self.assertEqual(int(targets[~trans.legal].count_nonzero()), 0)
        torch.testing.assert_close(targets[:, -1], pi[:, -1])
        original = transform_samples(trans, targets, area, perms.argsort(1))
        torch.testing.assert_close(original, (f, pi, owner))

    def test_base_forward_gradients_and_search_head(self):
        args = arguments(["--baseline", "--side", "5", "--architecture", "transformer", "--output", "unused"])
        self.assertEqual((args.channels, args.blocks, args.root_candidates, args.simulations), (384, 5, 16, 128))
        net = self.model(args.channels, args.blocks)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 5342021)
        f = self.game.features(self.game.new(2))
        out = net(f.planes, f.globals)
        self.assertEqual(out.policy_logits.shape, (2, 151))
        self.assertEqual(out.ownership.shape, (2, 150))
        self.assertIsNone(out.liberty_logits)  # Liberty planes are already inputs.
        sum(y.square().mean() for y in out.as_tuple()).backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(float(net.blocks[0].layers[0].frequency.grad.norm()), 0)
        net.eval()
        with torch.no_grad():
            logits, value = net.policy_value(f.planes, f.globals)
            torch.testing.assert_close(logits, out.policy_logits)
            torch.testing.assert_close(value, out.value)
            half = deepcopy(net).half()
            h, v = half.policy_value(f.planes, f.globals)
            torch.testing.assert_close(h.float(), logits, atol=0.015, rtol=0.01)
            torch.testing.assert_close(v.float(), value, atol=0.015, rtol=0.01)

    def test_tiny_run_checkpoint_and_compatibility(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            path = Path(temp)
            archive = path / "latest.zip"
            args = arguments(["--baseline", "--side", "5", "--architecture", "transformer",
                              "--channels", "64", "--blocks", "1", "--device", "cpu",
                              "--simulations", "64", "--steps", "1", "--games", "4",
                              "--batch-size", "4", "--iterations", "2", "--horizon", "5",
                              "--output", str(path), "--checkpoint", str(archive)])
            run(args)
            matches = json.loads((path / "matches.json").read_text())
            self.assertEqual(matches["search"]["simulations"], 64)
            self.assertEqual(matches["search"]["anchor_round"], 1)
            with ZipFile(archive) as z:
                cfg = json.loads(z.read("settings.json"))
                self.assertEqual(cfg["symmetry_count"], 12)
            model = self.model()
            opt = torch.optim.AdamW(model.parameters())
            self.assertEqual(load_baseline(archive, model, opt), (2, 5.5, True))
            self.assertTrue(opt.state)
            with self.assertRaisesRegex(ValueError, "architecture"):
                load_baseline(archive, self.model(architecture="honeycomb"), opt)
            state = self.game.new(2)
            d = TensorSearch(self.game, model.eval(), 64, root_candidates=16, rescale_q=True).decide(
                state, torch.zeros(2, 151))
            torch.testing.assert_close(d.target.sum(1), torch.ones(2))
            self.assertTrue((d.action < 150).all())
