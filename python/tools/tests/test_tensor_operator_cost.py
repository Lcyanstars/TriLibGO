import unittest

import torch

from python.rl.config import ModelConfig
from python.tools.tensor_operator_cost import analyze


class TensorOperatorCostTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cfg = ModelConfig(architecture="transformer", board_side=5, channels=256, residual_blocks=3,
                          global_feature_count=9, action_size=151)
        self.report = dict(model=vars(cfg), preset="small", parameters=1412741, inference="float16",
                           root_candidates=16, reference=dict(games=128, simulations=128),
                           components=dict(calls=dict(network=31), median_ms=dict(network=90., total=100.)),
                           search=[dict(games=128, simulations=128, scheduled_per_s=400.)])

    def test_small_128_matches_forward_and_search_schedule(self):
        with torch.random.fork_rng(devices=[]):
            result = analyze(self.report)
        self.assertEqual(result["positions"], 128 * 129)
        self.assertEqual(result["batches_and_calls"], [(128, 1), (2048, 2), (1024, 4), (512, 8), (256, 16)])
        # CPU profiler mm + addmm minus per-layer RoPE phase matrices (not linear modules).
        linear = 398366208 + 3895808 - 6 * 2 * 150 * 2 * 64
        self.assertEqual(result["total_flops_per_position"], linear + 6 * 4 * 150**2 * 128)
        self.assertAlmostEqual(result["logical_gb_saved_per_batch"]["swiglu_pointwise"],
                               2 * 2 * 320 * 150 * 6 * 128 * 129 / 1e9)
        self.assertAlmostEqual(result["hands_per_second_if_network_20pct_faster"], 400 / .85)

    def test_reject_unmatched_trace(self):
        self.report["components"]["calls"]["network"] = 30
        with torch.random.fork_rng(devices=[]), self.assertRaisesRegex(ValueError, "network calls"):
            analyze(self.report)
