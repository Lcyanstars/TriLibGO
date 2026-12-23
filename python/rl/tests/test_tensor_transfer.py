import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from zipfile import ZipFile

import torch

from python.rl.config import ModelConfig
from python.rl.model import build_model
from python.rl.tensor_train import arguments, run


class TransferTests(unittest.TestCase):
    def test_student_starts_at_zero_and_continues_with_boundaries(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(41)
        cfg = ModelConfig(architecture="transformer", board_side=5, action_size=151,
                          channels=64, residual_blocks=1, global_feature_count=9, boundary_features=True)
        net = build_model(cfg, liberty_planes=True)
        with torch.no_grad():
            net.boundary_embedding.fill_(.125)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            student, cold, checkpoint = root / "distill.zip", root / "cold.pt", root / "latest.zip"
            buf = io.BytesIO()
            torch.save(net.state_dict(), buf)
            with ZipFile(student, "w") as z:
                z.writestr("student.pt", buf.getvalue())
                z.writestr("settings.json", json.dumps(dict(model=vars(cfg), teacher_round=240,
                                                            komi=11.5, liberty_planes=True)))
                z.writestr("best.json", json.dumps(dict(epoch=8, policy_kl=.006, top1_agreement=.935)))
            torch.save({k: v for k, v in net.state_dict().items() if k != "boundary_embedding"}, cold)
            common = ["--baseline", "--side", "5", "--channels", "64", "--blocks", "1", "--device", "cpu",
                      "--games", "4", "--horizon", "6", "--batch-size", "8", "--steps", "1",
                      "--simulations", "16", "--root-candidates", "8", "--reuse", "both"]
            out = root / "first"
            run(arguments(common + ["--output", str(out), "--distill-from", str(student),
                                    "--checkpoint", str(checkpoint), "--iterations", "2", "--control-r20", str(cold)]))
            def read(path):
                return json.loads(path.read_text(encoding="utf8"))
            settings = read(out / "settings.json")
            self.assertEqual((settings["komi"], settings["start_round"], settings["anchor_round"]), (5.5, 0, 0))
            self.assertFalse(settings["optimizer_restored"])
            torch.testing.assert_close(net.state_dict(), torch.load(out / "model_0.pt", weights_only=True))
            for suffix, a, b in [("", 2, 0), ("_cold", 2, 20), ("_initial_cold", 0, 20)]:
                report = read(out / f"matches{suffix}.json")["search"]
                self.assertEqual((report["candidate_round"], report["anchor_round"]), (a, b))
                self.assertEqual(report["ended_by_12"], 0)
            out2 = root / "next"
            opts = arguments(common + ["--output", str(out2), "--continue-from", str(checkpoint), "--iterations", "1"])
            opts.evaluate = False
            run(opts)
            restored = read(out2 / "settings.json")
            self.assertTrue(restored["optimizer_restored"])
            self.assertTrue(restored["model"]["boundary_features"])
            self.assertEqual(restored["peak_lr"], 1.5e-4)
            self.assertEqual(restored["distillation"]["epoch"], 8)
            self.assertEqual(restored["start_round"], 2)
            # Restart a later segment but keep the original reference and independent openings.
            late = root / "late.zip"
            with ZipFile(late, "w") as z:
                for key in ("settings.json", "metrics.jsonl", "model_3.pt", "optimizer_3.pt"):
                    z.write(out2 / key, key)
            final = root / "final"
            run(arguments(common + ["--output", str(final), "--iterations", "1", "--continue-from", str(late),
                                    "--match-from", str(checkpoint), "--match-seed", "73120"]))
            result = read(final / "matches.json")["search"]
            self.assertEqual((result["candidate_round"], result["anchor_round"], result["seed"]), (4, 2, 73120))
            self.assertEqual(result["opponent"], "fixed_anchor")
            torch.testing.assert_close(torch.load(final / "model_2.pt", weights_only=True),
                                       torch.load(out / "model_2.pt", weights_only=True))
