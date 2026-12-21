import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import torch

from python.rl.tensor_profile import profile


class TensorProfileTests(unittest.TestCase):
    def check_profile(self, device):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory) / "report.json"
            result = profile(device, path, [4, 2], 1, width=8, blocks=1)
            self.assertEqual(result, json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(result["errors"], {})
        self.assertEqual(result["components"]["calls"]["network"], 31)
        self.assertEqual(result["components"]["calls"]["selection"], 29)
        self.assertEqual(result["components"]["mode"], "graph" if device.type == "cuda" else "eager")
        row = result["components"]["median_ms"]
        self.assertGreater(row["network"], 0)
        self.assertAlmostEqual(sum(row.values()), 2 * row["total"])
        self.assertEqual([r["calls"] for r in result["block"]["by_batch_ms"]], [1, 16, 8, 4, 2])
        self.assertGreater(result["updates"]["breakdown_ms_per_step"]["backward"], 0)
        self.assertEqual([(r["active"], r["games"], r["simulations"]) for r in result["sweep"]],
                         [(4, 4, 128), (3, 4, 128), (3, 3, 128), (4, 4, 64), (2, 2, 128), (2, 2, 64)])
        if device.type == "cpu":
            self.assertEqual(result["padding"]["agreement"], 1.)
        for r in result["sweep"]:
            self.assertGreater(r["ms"], 0)
            self.assertAlmostEqual(r["ms"] * r["live_per_s"], r["active"] * 1000)

    def test_cpu_profile(self):
        self.check_profile(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph_profile(self):
        try:
            import triton
        except ImportError:
            self.skipTest("Triton unavailable")
        self.check_profile(torch.device("cuda"))
