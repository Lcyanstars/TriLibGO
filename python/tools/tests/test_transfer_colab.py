import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from python.tools.package_transfer_colab import build_continuation, resume_payload


class ContinuationTests(unittest.TestCase):
    def checkpoint(self, path, iteration=20, include_optimizer=True):
        settings = dict(baseline=True, iterations=iteration, side=5, blocks=3, curriculum_rounds=360,
                        distillation={"teacher_round": 240}, model=dict(architecture="transformer", board_side=5,
                        channels=256, residual_blocks=3, boundary_features=True))
        with ZipFile(path, "w") as z:
            z.writestr("settings.json", json.dumps(settings))
            z.writestr("metrics.jsonl", json.dumps(dict(iteration=iteration, next_komi=3.5)))
            z.writestr(f"model_{iteration}.pt", b"model")
            if include_optimizer:
                z.writestr(f"optimizer_{iteration}.pt", b"moments")
            z.writestr("actions_20.pt", b"unneeded")

    def test_resume_and_fixed_opponent_after_interruption(self):
        root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "r20.zip"
            latest = Path(tmp) / "r60.zip"
            self.checkpoint(archive)
            self.checkpoint(latest, 60)
            cells = {c["id"]: "".join(c["source"]) for c in build_continuation(root, archive)["cells"]}
            gpu = MagicMock(__version__="test")
            gpu.cuda.get_device_name.return_value = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
            for start in (20, 60):
                ns = {}
                code = cells["settings"]
                if start == 60:
                    code = code.replace('resume = "内嵌 R20"', 'resume = "指定 ZIP 路径"')
                    code = code.replace('resume_path = ""', f'resume_path = {str(latest)!r}')
                with patch.dict(sys.modules, {"google.colab": MagicMock(), "torch": gpu}), \
                        patch.object(tempfile, "mkdtemp", return_value=tmp):
                    exec(code, ns)
                for name, cell in cells.items():
                    if name.startswith("anchor-"):
                        exec(cell, ns)
                exec(cells["train"].split("def pct(v):")[0], ns)
                cmd = ns["cmd"]
                self.assertEqual(cmd[cmd.index("--iterations") + 1], str(120-start))
                self.assertEqual(cmd[cmd.index("--match-seed") + 1], "73120")
                self.assertNotIn("--distill-from", cmd)
                self.assertEqual(Path(cmd[cmd.index("--continue-from") + 1]),
                                 latest if start == 60 else ns["anchor"])
                self.assertEqual("--match-from" in cmd, start == 60)
                with ZipFile(ns["anchor"]) as z:
                    self.assertNotIn("actions_20.pt", z.namelist())
                    self.assertEqual(z.read("optimizer_20.pt"), b"moments")

    def test_reject_missing_optimizer_and_wrong_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.zip"
            self.checkpoint(path, include_optimizer=False)
            with self.assertRaisesRegex(ValueError, "optimizer_20"):
                resume_payload(path)
            self.checkpoint(path, iteration=40)
            with self.assertRaisesRegex(ValueError, "R20"):
                resume_payload(path)
