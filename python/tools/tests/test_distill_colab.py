import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from python.tools.package_distill_colab import build_distill


class DistillNotebookTests(unittest.TestCase):
    def test_embedded_source_teacher_selection_and_device_guard(self):
        root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            source = work / "s3.zip"
            with ZipFile(source, "w") as z:
                z.writestr("settings.json", json.dumps(dict(side=3, iterations=240, liberty_planes=True,
                                                           model=dict(architecture="honeycomb"), output="unused")))
                z.writestr("metrics.jsonl", "\n".join(json.dumps(dict(iteration=i, komi=9.5, next_komi=9.5))
                                                     for i in range(121, 241)))
                z.writestr("model_240.pt", b"teacher")
                z.writestr("optimizer_240.pt", b"unused")
                for i in range(121, 241):
                    z.writestr(f"actions_{i}.pt", str(i))
            cells = {c["id"]: "".join(c["source"]) for c in build_distill(root, source)["cells"]}
            torch = MagicMock()
            ns = {}
            with patch.dict(sys.modules, {"google.colab": MagicMock(), "torch": torch}), \
                    patch.object(tempfile, "mkdtemp", return_value=str(work)):
                for gpu in ("NVIDIA L4", "Tesla T4", "NVIDIA RTX 6000 Ada Generation"):
                    torch.cuda.get_device_name.return_value = gpu
                    with self.assertRaisesRegex(RuntimeError, "G4"):
                        exec(cells["settings"], ns)
                for gpu in ("NVIDIA A100-SXM4-40GB", "NVIDIA H100 80GB HBM3",
                            "NVIDIA RTX PRO 6000 Blackwell Server Edition"):
                    torch.cuda.get_device_name.return_value = gpu
                    exec(cells["settings"], ns)
                for name, cell in cells.items():
                    if name.startswith("source-") or name in ("engine", "data"):
                        exec(cell, ns)
            self.assertTrue(ns["boundary_features"])
            self.assertEqual(ns["samples"] * ns["epochs"] // ns["batch_size"], 32768)
            with ZipFile(ns["archive"]) as z:
                self.assertEqual(z.read("model_240.pt"), b"teacher")
                self.assertNotIn("optimizer_240.pt", z.namelist())
                self.assertNotIn("output", json.loads(z.read("settings.json")))
                self.assertEqual(len(z.namelist()), 123)
                for i in range(121, 241):
                    self.assertEqual(z.read(f"actions_{i}.pt").decode(), str(i))
            for name in ("tensor_distill", "tensor_train", "model", "tensor_game", "tensor_search"):
                relative = Path(f"python/rl/{name}.py")
                self.assertEqual((work / relative).read_text(encoding="utf8"),
                                 (root / relative).read_text(encoding="utf8"))
