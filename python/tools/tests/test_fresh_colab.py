import ast
import io
import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import redirect_stdout
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile
import unittest
from pathlib import Path
from unittest.mock import patch

from python.tools.package_fresh_colab import DOWNLOAD, SETTINGS, TRAIN, build_fresh


class FreshColabTests(unittest.TestCase):
    def test_default_path_distills_new_student_and_trains_120(self):
        with patch("python.tools.package_distill_colab.compact_teacher", return_value=b"teacher"):
            nb = build_fresh(Path(__file__).resolve().parents[3], "teacher.zip")
        cells = {c["id"]: "".join(c["source"]) for c in nb["cells"]}
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse(cells[cell["id"]])
        self.assertIn('resume_path = ""', cells["settings"])
        self.assertIn("python.rl.tensor_distill", cells["train"])
        train = cells["selfplay"]
        self.assertIn("str(120-offset)", train)
        self.assertIn('"--value-objective", "bce"', train)
        self.assertIn('"--match-round", "20"', train)
        self.assertIn('"--distill-from"', train)
        self.assertIn('"--stable-komi"', train)
        self.assertIn('"--replay-warmup"', train)
        self.assertNotIn("\ufffd", "".join(cells.values()))


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.work = self.root / "runtime"
        self.work.mkdir()
        self.latest = self.work / "latest.zip"
        self.student = self.work / "student.zip"
        with ZipFile(self.student, "w") as z:
            z.writestr("student.pt", b"student")
            z.writestr("settings.json", json.dumps(dict(teacher_round=240)))
        self.config = dict(iterations=120, stable_komi=True, distillation=dict(teacher_round=240),
                           match_round=20, curriculum_rounds=120, value_objective="bce", surprise_fraction=.25)

    def checkpoint(self, step):
        with ZipFile(self.latest, "w") as z:
            z.writestr("settings.json", json.dumps(dict(self.config, iterations=step)))
            z.writestr("metrics.jsonl", json.dumps(dict(iteration=step, komi=4.5, next_komi=3.5)))
            z.writestr(f"model_{step}.pt", b"model")
            z.writestr(f"optimizer_{step}.pt", b"opt")
            if step > 20:
                z.writestr("model_20.pt", b"anchor")

    def setup_cell(self, path=""):
        env = dict(Path=Path, work=self.work, backup=self.work, gpu="test", resume_path=path,
                   save_to_drive=False, files=SimpleNamespace(download=lambda path: None),
                   json=json, ZipFile=ZipFile, ZIP_DEFLATED=ZIP_DEFLATED, tempfile=tempfile, shutil=shutil, sys=sys, time=time)
        with redirect_stdout(io.StringIO()):
            exec(SETTINGS[SETTINGS.index("def read_checkpoint"):], env)
        return env

    def train_cell(self, env):
        def fake_run(cmd, log, report):
            # Stop at the subprocess boundary, before the cell reads match results.
            raise InterruptedError
        env["run_logged"] = fake_run
        with self.assertRaises(InterruptedError), redirect_stdout(io.StringIO()):
            exec(TRAIN, env)
        return env["cmd"]

    def test_rerun_picks_up_latest_then_only_evaluates(self):
        env = self.setup_cell()
        self.assertIn("--distill-from", self.train_cell(env))
        self.checkpoint(40)
        cmd = self.train_cell(env)
        self.assertEqual(cmd[cmd.index("--continue-from")+1], str(self.latest))
        self.assertEqual(cmd[cmd.index("--iterations")+1], "80")
        self.checkpoint(120)
        for source in (env, self.setup_cell(str(self.latest))):
            cmd = self.train_cell(source)
            self.assertIn("--evaluate-only", cmd)
            self.assertNotIn("--checkpoint", cmd)
            self.assertNotIn("--distill-from", cmd)

    def test_interrupted_download_restores_inner_checkpoint_or_student(self):
        env = self.setup_cell()
        self.train_cell(env)
        (env["output"] / "settings.json").write_text(json.dumps(self.config))
        for step in (0, 40):
            if step:
                self.checkpoint(step)
            with redirect_stdout(io.StringIO()):
                exec(DOWNLOAD, env)
            restored = self.setup_cell(str(env["result"]))
            self.assertEqual(restored["offset"], step)
            path = restored["previous"] if step else restored["student"]
            expected = self.latest if step else self.student
            self.assertEqual(path.read_bytes(), expected.read_bytes())

    def test_complete_result_beats_stale_nested_checkpoint(self):
        self.checkpoint(40)
        nested = self.latest.read_bytes()
        self.checkpoint(120)
        with ZipFile(self.latest, "a") as z:
            z.writestr("latest.zip", nested)
            z.writestr("student.zip", self.student.read_bytes())
        env = self.setup_cell(str(self.latest))
        self.assertEqual(env["offset"], 120)
        self.assertIn("--evaluate-only", self.train_cell(env))

    def test_relative_paths_survive_child_working_directory(self):
        self.checkpoint(40)
        self.work = self.root / "new_runtime"
        self.work.mkdir()
        original = Path.cwd()
        try:
            os.chdir(self.root)
            for source, key in ((self.latest, "previous"), (self.student, "student")):
                path = self.root / "inputs" / source.name
                path.parent.mkdir(exist_ok=True)
                shutil.copy2(source, path)
                env = self.setup_cell(str(path.relative_to(self.root)))
                self.assertEqual(env[key], path.resolve())
                self.assertEqual(self.train_cell(env)[-1], str(path.resolve()))
        finally:
            os.chdir(original)

    def test_missing_opponent_cannot_start_training_again(self):
        env = self.setup_cell()
        with ZipFile(self.latest, "w") as z:
            z.writestr("settings.json", json.dumps(self.config))
            z.writestr("metrics.jsonl", json.dumps(dict(iteration=120)))
            z.writestr("model_120.pt", b"model")
        with self.assertRaises(ValueError):
            exec(TRAIN, env)
