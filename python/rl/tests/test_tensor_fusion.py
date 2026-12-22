import importlib.util
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from python.rl.config import ModelConfig
from python.rl.model import build_model
from python.rl.tensor_fusion_profile import recommend, run
from python.rl.tensor_game import TensorGame
from python.rl.tensor_match import checkpoint_match
from python.rl.tensor_sweep import PRESETS
from python.rl.tensor_train import arena, arguments


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_control_and_recommendation(self):
        self.assertEqual(arguments(["--output", "unused"]).fusion, "off")
        with tempfile.TemporaryDirectory() as temp, patch.dict(PRESETS, small=("transformer", 64, 1)):
            path = Path(temp) / "test.json"
            run(torch.device("cpu"), path, "small", 4, 64, 1, modes=("off",))
            results = json.loads(path.read_text())
        self.assertFalse(results["errors"])
        self.assertEqual(results["recommended"], "off")
        rows = results["rows"]
        self.assertEqual(rows[0]["after_reload"]["value_max_error"], 0.)
        rows.extend([dict(mode="rope", agreement=1., mean_tv=.0001, speedup=1.02),
                     dict(mode="gate", agreement=.9, mean_tv=.001, speedup=2.),
                     dict(mode="all", agreement=1., mean_tv=.01, speedup=2.)])
        self.assertEqual(recommend(rows), "off")
        rows.append(dict(mode="combined", agreement=.99, mean_tv=.0005, speedup=1.1))
        self.assertEqual(recommend(rows), "combined")

    def test_half_batch_matches_full_evaluation(self):
        game = TensorGame(3, torch.device("cpu"), liberty_planes=True)
        counts = []

        def player(reverse):
            def predict(features):
                counts.append(len(features.legal))
                logits = torch.arange(game.n + 1).float()
                if reverse:
                    logits[:-1] = logits[:-1].flip(0)
                return logits.masked_fill(~features.legal, -1e9), None

            def decide(state, noise):
                self.assertEqual(len(state), len(noise))
                return SimpleNamespace(action=predict(game.features(state))[0].argmax(1))

            return SimpleNamespace(game=game, model=torch.nn.Linear(1, 1),
                                   masked_policy_value=predict, decide=decide)

        a, b = player(False), player(True)
        for search in (True, False):
            counts.clear()
            stats, record = checkpoint_match(a, b, a.decide, b.decide, 8, 16, search)
            results = arena(a, a.decide, 8, 16, search)
            self.assertEqual(counts, [4] * (12 * 3))
            self.assertTrue((record[:, 8:10] == game.n).all())

            def full(engine, decide, state, features, zeros, seat, use_search):
                if use_search:
                    return decide(state, zeros.repeat(2, 1)).action[seat::2]
                return engine.masked_policy_value(features)[0].argmax(1)[seat::2]

            with patch("python.rl.tensor_match.seat_action", full), patch("python.rl.tensor_train.seat_action", full):
                expected, moves = checkpoint_match(a, b, a.decide, b.decide, 8, 16, search)
                self.assertEqual(arena(a, a.decide, 8, 16, search), results)
            torch.testing.assert_close(record, moves)
            self.assertEqual(stats, expected)
            # Check which network acts by replaying the original full-batch turn selection.
            state = game.new(8)
            for t, action in enumerate(record.T):
                features = game.features(state)
                if t >= 4:
                    own = a.masked_policy_value(features)[0].argmax(1)
                    other = b.masked_policy_value(features)[0].argmax(1)
                    candidate = state[:, -4] == (1 - 2 * (torch.arange(8) % 2))
                    torch.testing.assert_close(action, torch.where(candidate, own, other))
                state = game.step(state, action, features.liberties)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA + Triton")
    @torch.no_grad()
    def test_cuda_fused_reload_and_half_precision(self):
        from python.rl.tensor_fusion import configure
        from python.rl.tensor_fusion_profile import check_outputs
        game = TensorGame(5, torch.device("cuda"), liberty_planes=True)
        f = game.features(game.new(3))
        for width in (256, 384, 512):
            cfg = ModelConfig(architecture="transformer", board_side=5, channels=width, residual_blocks=1,
                              global_feature_count=9, action_size=151)
            ref = build_model(cfg, liberty_planes=True).eval().cuda().half().requires_grad_(False)
            model = deepcopy(ref)
            configure(model, "all")
            check_outputs(ref, model, f)
            self.assertEqual(set(model.state_dict()), set(ref.state_dict()))
            other = deepcopy(model)
            for net in (model, other):
                table = net.blocks[0].layers[0].rope_cos
                addr = table.data_ptr()
                old = table.clone()
                ref.blocks[0].layers[0].frequency.add_(.25)
                net.load_state_dict(ref.state_dict())
                self.assertEqual(net.blocks[0].layers[0].rope_cos.data_ptr(), addr)
                self.assertFalse(torch.equal(table, old))
                check_outputs(ref, net, f)
