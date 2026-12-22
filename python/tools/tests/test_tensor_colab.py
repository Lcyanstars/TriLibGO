import io
import json
import statistics
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from python.tools.package_tensor_colab import build, build_fusion, build_profile, build_reuse, build_side5


class TensorColabTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3]
        notebook = build(root)
        self.cells = {c["id"]: "".join(c["source"]) for c in notebook["cells"]}
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ns = dict(work=Path(temp.name), side=3, komi=2.5, games=2048, simulations=16,
                       iterations=10, device="cuda", train_after_benchmark=True, cuda_graph=True, mode="limit",
                       mixed_openings=True,
                       statistics=statistics, torch=MagicMock(__version__="test"),
                       sys=sys, json=json, time=time, tempfile=tempfile, Path=Path,
                       subprocess=subprocess)
        self.ns["torch"].cuda.get_device_name.return_value = "test"
        self.ns["torch"].version.cuda = "test"

    def test_checked_in_notebook_matches_generator(self):
        root = Path(__file__).resolve().parents[3]
        notebook = json.loads((root / "python/rl/TriLibGo_Tensor.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook, build(root), "Run python python/tools/package_tensor_colab.py")

    def test_profile_notebook_collects_results_without_running_training(self):
        root = Path(__file__).resolve().parents[3]
        notebook = json.loads((root / "python/rl/TriLibGo_Side5_Profile.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook, build_profile(root))
        work = self.ns["work"]
        colab, ns = MagicMock(), {}

        results = work / "results"
        results.mkdir()
        presets = []

        def launch(cmd, **kwargs):
            self.assertIn("python.rl.tensor_sweep", cmd)
            self.assertNotIn("python.rl.tensor_train", cmd)
            preset = cmd[cmd.index("--preset") + 1]
            presets.append(preset)
            self.assertEqual(cmd[cmd.index("--batches") + 1:], ["128", "64", "32", "256", "512"])
            self.assertEqual(cmd[cmd.index("--simulations") + 1:cmd.index("--batches")], ["128", "64"])
            path = Path(cmd[cmd.index("--output") + 1])
            row = dict(search_per_s=128, games=128, simulations=128, batch_size=256,
                       hours=2, search_hours=1.5, update_hours=.5, steps=178, round_seconds=20,
                       hours_for_360_rounds=2)
            data = dict(preset=preset, device="test", search=[row], updates=[row], recommendations=[row],
                        errors={}, padding=dict(saved_fraction=.2),
                        components=dict(timing_ratio=1., median_ms=dict(total=1000, network=600)))
            (path / f"{preset}.json").write_text(json.dumps(data))
            (path / f"{preset}.csv").write_text("test")
            return proc_mock.return_value

        with patch.dict(sys.modules, {"google.colab": colab, "torch": self.ns["torch"]}), \
                patch.object(tempfile, "mkdtemp", side_effect=[str(work), str(results)]), \
                patch("shutil.which", return_value=None), \
                patch.object(subprocess, "Popen") as proc_mock, redirect_stdout(io.StringIO()):
            proc_mock.side_effect = launch
            proc = proc_mock.return_value.__enter__.return_value
            proc.stdout = ["test log"]
            proc.wait.return_value = 0
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    exec("".join(cell["source"]), ns)
        self.assertEqual(presets, ["base", "small", "large", "gnn"])
        for name in ("tensor_search", "tensor_profile", "tensor_train", "tensor_sweep", "tensor_metrics"):
            source = Path(f"python/rl/{name}.py")
            self.assertEqual((work / source).read_text(encoding="utf-8"), (root / source).read_text(encoding="utf-8"))
        with ZipFile(colab.files.download.call_args.args[0]) as z:
            expected = {f"{name}.{ext}" for name in presets for ext in ("json", "csv")}
            self.assertEqual(set(z.namelist()), expected | {"run.log"})
            self.assertEqual(z.read("run.log"), b"test log" * 4)

    def test_standalone_fusion_comparison(self):
        self.run_comparison("fusion", build_fusion, ["small", "base"])

    def test_standalone_reuse_comparison(self):
        self.run_comparison("reuse", build_reuse, ["fusion_small", "fusion_base", "reuse_small"])

    def run_comparison(self, kind, builder, presets):
        root = Path(__file__).resolve().parents[3]
        path = root / f"python/rl/TriLibGo_Side5_{kind.title()}.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook, builder(root))
        work = self.ns["work"]
        output = work / "results"
        output.mkdir()
        ns, colab = {}, MagicMock()

        launched = []

        def launch(cmd, **kwargs):
            experiment = "reuse" if "--window" in cmd else "fusion"
            self.assertIn(f"python.rl.tensor_{experiment}_profile", cmd)
            self.assertNotIn("python.rl.tensor_train", cmd)
            preset = cmd[cmd.index("--preset") + 1]
            path = Path(cmd[cmd.index("--output") + 1])
            row = dict(preset=preset, errors={}, recommended="combined")
            launched.append(path.stem)
            if experiment == "fusion":
                self.assertEqual(cmd[cmd.index("--repeats") + 1], "5")
            else:
                self.assertEqual(cmd[cmd.index("--window") + 1], "8")
                self.assertEqual(cmd[cmd.index("--fusion") + 1], "off")
                row.update(modes=dict(original=dict(windows=dict(stress_25=dict(hands_per_second=100.)))))
            path.write_text(json.dumps(row))
            return proc.return_value

        with patch.dict(sys.modules, {"google.colab": colab, "torch": self.ns["torch"]}), \
                patch.object(tempfile, "mkdtemp", side_effect=[str(work), str(output)]), \
                patch.object(subprocess, "Popen") as proc, redirect_stdout(io.StringIO()):
            proc.side_effect = launch
            proc.return_value.__enter__.return_value.wait.return_value = 0
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    exec("".join(cell["source"]), ns)
        self.assertEqual(launched, presets)
        for name in (f"tensor_{kind}", f"tensor_{kind}_profile", "tensor_fusion_profile",
                     "tensor_sweep", "tensor_profile", "model"):
            source = Path(f"python/rl/{name}.py")
            self.assertEqual((work / source).read_text(encoding="utf-8"), (root / source).read_text(encoding="utf-8"))
        with ZipFile(colab.files.download.call_args.args[0]) as z:
            self.assertEqual(set(z.namelist()), {name + ".json" for name in presets} | {"run.log"})

    def test_side5_standalone_notebook(self):
        root = Path(__file__).resolve().parents[3]
        notebook = json.loads((root / "python/rl/TriLibGo_Side5.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook, build_side5(root))
        cells = {c["id"]: "".join(c["source"]) for c in notebook["cells"]}
        self.assertIn("边长 5", cells["intro"])
        work = self.ns["work"]
        ns = {}
        colab = MagicMock()
        with patch.dict(sys.modules, {"google.colab": colab, "torch": self.ns["torch"]}), \
                patch.object(tempfile, "mkdtemp", return_value=str(work)), redirect_stdout(io.StringIO()):
            exec(cells["settings"], ns)
            for name, cell in cells.items():
                if name.startswith("source-"):
                    exec(cell, ns)
        self.assertEqual((work / "python/rl/tensor_train.py").read_text(encoding="utf-8"),
                         (root / "python/rl/tensor_train.py").read_text(encoding="utf-8"))
        with patch.object(subprocess, "Popen") as popen, redirect_stdout(io.StringIO()):
            def launch(cmd, **kwargs):
                output = Path(cmd[cmd.index("--output") + 1])
                (output / "matches.json").write_text("{}")
                return popen.return_value

            popen.side_effect = launch
            proc = popen.return_value.__enter__.return_value
            proc.wait.return_value = 0
            colors = dict(games=32, black_win_rate=None, white_win_rate=None)
            proc.stdout = [json.dumps(dict(iteration=1, training_seconds=1, selfplay_seconds=5,
                                           opening_colors=dict.fromkeys(("normal", "explore", "random"), colors),
                                           komi=5.5, next_komi=5.5, unresolved_caps=128, value_mse=None,
                                           loss=5.5, policy_kl=0.1, positions_per_second=300,
                                           fresh=dict(middle=dict(top1_agreement=.3, value_accuracy=None, decisive=0)),
                                           reuse=dict(hit_fraction=.1, terminal_fraction=.2, padding_fraction=.05,
                                                      saved_fraction=.25, executed=75, scheduled=100),
                                           learner=dict(grad_clip_fraction=.8),
                                           games_summary=dict(all=dict(mean_plies=300, threefold_games=3)),
                                           peak_allocated_mb=400, peak_reserved_mb=500))]
            exec(cells["train"], ns)
            cmd = popen.call_args.args[0]
            self.assertEqual([cmd[cmd.index(k) + 1] for k in ("--side", "--games", "--iterations")],
                             ["5", "128", "20"])
            self.assertEqual(cmd[cmd.index("--architecture") + 1], "transformer")
            self.assertEqual([cmd[cmd.index(k) + 1] for k in ("--channels", "--blocks", "--batch-size")],
                             ["256", "3", "256"])
            self.assertEqual(cmd[cmd.index("--simulations") + 1], "128")
            self.assertIn("--fp16-search", cmd)
            self.assertEqual(cmd[cmd.index("--fusion") + 1], "all")
            self.assertEqual(cmd[cmd.index("--reuse") + 1], "both")
            self.assertEqual(cmd[cmd.index("--search-backend") + 1], "triton")
            self.assertNotIn("--eager", cmd)
            self.assertIn("--verify-search", cmd)
            self.assertTrue((work / "python/rl/tensor_reuse.py").is_file())
            self.assertNotIn("--continue-from", cmd)
            exec(cells["download"], ns)
            colab.files.download.assert_called_once()

    def test_embedded_continuation_keeps_only_the_last_checkpoint(self):
        root = Path(__file__).resolve().parents[3]
        archive = self.ns["work"] / "run.zip"
        with ZipFile(archive, "w") as z:
            z.writestr("settings.json", json.dumps(dict(baseline=True, side=3, blocks=6, iterations=120)))
            z.writestr("metrics.jsonl", json.dumps(dict(iteration=120, next_komi=9.5)))
            z.writestr("model_10.pt", b"old")
            z.writestr("model_120.pt", b"current")
            z.writestr("optimizer_120.pt", b"optimizer")
        cells = {c["id"]: "".join(c["source"]) for c in build(root, archive)["cells"]}
        self.assertIn("komi = 9.5", cells["settings"])
        self.ns.update(mode="baseline", auto_komi=True, iterations=120, games=256)
        with redirect_stdout(io.StringIO()):
            exec(cells["checkpoint"], self.ns)
            exec(cells["benchmark"], self.ns)
        self.assertEqual(self.ns["start_round"], 120)
        with ZipFile(self.ns["work"] / "previous.zip") as z:
            self.assertNotIn("model_10.pt", z.namelist())
            self.assertEqual(z.read("model_120.pt"), b"current")
            self.assertEqual(z.read("optimizer_120.pt"), b"optimizer")

    def test_baseline_skips_probe_and_launches_fresh_training(self):
        self.ns.update(mode="baseline", games=256, simulations=64, iterations=120, auto_komi=True,
                       train_after_benchmark=False)
        with patch.object(subprocess, "Popen") as popen, redirect_stdout(io.StringIO()):
            exec(self.cells["benchmark"], self.ns)
            popen.assert_not_called()
            process = popen.return_value.__enter__.return_value
            process.stdout = []
            process.wait.return_value = 0

            def launch(cmd, **kwargs):
                folder = Path(cmd[cmd.index("--output") + 1])
                (folder / "arena.json").write_text("[]")
                (folder / "matches.json").write_text("{}")
                (folder / "metrics.jsonl").write_text(json.dumps(dict(moves=200, training_seconds=1,
                                                                      selfplay_seconds=2)))
                return popen.return_value

            popen.side_effect = launch
            exec(self.cells["train"], self.ns)
            popen.assert_called_once()
            cmd = popen.call_args.args[0]
            for key in ("--baseline", "--fp16-search", "--evaluate", "--verify-search", "--auto-komi",
                        "--mixed-openings"):
                self.assertIn(key, cmd)
            self.assertNotIn("--throughput", cmd)
            self.assertNotIn("--horizon", cmd)
            for key, val in (("--games", "256"), ("--simulations", "64"), ("--steps", "128"),
                             ("--search-backend", "triton"), ("--iterations", "120")):
                self.assertEqual(cmd[cmd.index(key) + 1], val)

    def test_probe_fallback_selection_and_archive(self):
        def launch(cmd, **kwargs):
            self.assertIn("--fp16-search", cmd)
            folder = Path(cmd[cmd.index("--output") + 1])
            count = int(cmd[cmd.index("--games") + 1])
            process = MagicMock()
            process.__enter__.return_value = process
            process.stdout = []
            process.wait.return_value = 0
            if "--eager" not in cmd:
                process.stdout = ["graph_stage=capture\n", "capture failed\n"]
                process.wait.return_value = 1
            elif count == 2048:
                process.stdout = ["CUDA out of memory\n"]
                process.wait.return_value = 1
            else:
                row = dict(positions_per_second=min(count, 530), peak_reserved_mb=200,
                           peak_allocated_mb=150, full_window_mb=50, budget_mb=2000,
                           selfplay_seconds=2, training_seconds=1, moves=80,
                           double_pass=0, certified_caps=0, unresolved_caps=count)
                (folder / "metrics.jsonl").write_text((json.dumps(row) + "\n") * 4)
                (folder / "arena.json").write_text("[]")
            return process

        with patch.object(subprocess, "Popen", side_effect=launch), redirect_stdout(io.StringIO()):
            exec(self.cells["benchmark"], self.ns)
            exec(self.cells["train"], self.ns)
        self.assertEqual(self.ns["selected_games"], 512)
        self.assertFalse(self.ns["use_graph"])
        output = self.ns["output"]
        self.assertIn("capture failed", (output / "failures.json").read_text())
        self.assertEqual(json.loads((output / "timing.json").read_text())["selfplay_seconds"], 8)
        self.assertEqual(self.ns["maximum"], 1792)
        self.assertEqual(self.ns["failed_at"], 2048)
        self.ns["train_after_benchmark"] = False
        with redirect_stdout(io.StringIO()):
            exec(self.cells["train"], self.ns)
        self.assertTrue((self.ns["output"] / "summary.json").is_file())
        self.assertFalse((self.ns["output"] / "metrics.jsonl").exists())

    def test_unrelated_error_is_not_silently_retried(self):
        with patch.object(subprocess, "Popen") as popen, redirect_stdout(io.StringIO()):
            process = popen.return_value.__enter__.return_value
            process.stdout = ["graph_stage=ready\n", "training error\n"]
            process.wait.return_value = 1
            with self.assertRaises(subprocess.CalledProcessError):
                exec(self.cells["benchmark"], self.ns)
            self.assertEqual(popen.call_count, 1)

    def test_compare_keeps_fp32_controls_and_trains_with_half(self):
        self.ns.update(mode="compare", games=512, simulations=64, train_after_benchmark=True)
        commands = []

        def launch(cmd, **kwargs):
            commands.append(cmd)
            folder = Path(cmd[cmd.index("--output") + 1])
            backend = cmd[cmd.index("--search-backend") + 1]
            rate = 150 if "--fp16-search" in cmd else 200 if backend == "triton" else 100
            row = dict(peak_reserved_mb=150, peak_allocated_mb=100, budget_mb=1000, full_window_mb=90,
                       selfplay_seconds=2, training_seconds=1, moves=80)
            (folder / "metrics.jsonl").write_text("\n".join(
                json.dumps(dict(row, positions_per_second=v)) for v in (0, rate + 1, rate, rate - 1)))
            (folder / "validation.json").write_text(json.dumps(dict(action_agreement=1)))
            (folder / "arena.json").write_text("[]")
            process = MagicMock()
            process.__enter__.return_value = process
            process.stdout = []
            process.wait.return_value = 0
            return process

        with patch.object(subprocess, "Popen", side_effect=launch), redirect_stdout(io.StringIO()):
            exec(self.cells["benchmark"], self.ns)
            exec(self.cells["train"], self.ns)
        self.assertEqual(self.ns["train_backend"], "triton")
        self.assertEqual(self.ns["fastest"]["label"], "triton FP32")
        self.assertEqual([row["speedup"] for row in self.ns["results"]], [1, 2, 1.5])
        self.assertEqual(["--fp16-search" in cmd for cmd in commands], [False, False, True, True])
        self.assertTrue(all("--no-fp16-search" in cmd for cmd in commands[:2]))
        self.assertIn("--evaluate", commands[-1])
        self.assertEqual(self.ns["selected_games"], 512)

    def test_parallel_sweep_tests_only_requested_sizes_and_keeps_failures(self):
        self.ns.update(mode="parallel", simulations=64, games=8192, train_after_benchmark=False)
        counts = []

        def launch(cmd, **kwargs):
            folder = Path(cmd[cmd.index("--output") + 1])
            count = int(cmd[cmd.index("--games") + 1])
            counts.append(count)
            for arg in ("--throughput", "--fp16-search", "--verify-search"):
                self.assertIn(arg, cmd)
            for arg, expected in (("--search-backend", "triton"), ("--simulations", "64"),
                                  ("--horizon", "108"), ("--iterations", "4")):
                self.assertEqual(cmd[cmd.index(arg) + 1], expected)
            process = MagicMock()
            process.__enter__.return_value = process
            if count == 256:
                process.wait.return_value = 1
                process.stdout = ["probe failed"]
                return process
            row = dict(peak_reserved_mb=200, peak_allocated_mb=100, budget_mb=2000, full_window_mb=50,
                       scheduled_positions_per_second=1500)
            rate = 960 if count == 512 else 1000
            (folder / "metrics.jsonl").write_text("\n".join(
                json.dumps(dict(row, positions_per_second=v)) for v in (1, rate-10, rate, rate+10)))
            (folder / "validation.json").write_text(json.dumps(dict(action_agreement=1, phases={})))
            process.wait.return_value = 0
            process.stdout = []
            return process

        with patch.object(subprocess, "Popen", side_effect=launch), redirect_stdout(io.StringIO()):
            exec(self.cells["benchmark"], self.ns)
            exec(self.cells["train"], self.ns)
        self.assertEqual(counts, [256, 512, 1024])
        self.assertEqual(self.ns["selected_games"], 512)
        self.assertEqual(self.ns["fastest"]["games"], 1024)
        self.assertEqual(self.ns["failures"][0]["games"], 256)
        self.assertEqual(self.ns["results"][1]["scheduled_positions_per_second"], 1500)
