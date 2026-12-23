import unittest

import torch

from python.tools.ablate_value_head import batches, calibration_controls, objective
from python.tools.probe_search_repeatability import summary


class SearchProbeTests(unittest.TestCase):
    def test_identical_targets_have_no_variation(self):
        prior = torch.tensor([[.25, .75]])
        result = summary(prior, torch.tensor([[[.9, .1]], [[.9, .1]]]))
        self.assertAlmostEqual(result["kl"], result["mean_shift"])
        self.assertEqual(result["repeat_top1"], 1.)
        self.assertAlmostEqual(result["variation"], 0.)

    def test_opposite_changes_cancel(self):
        prior = torch.tensor([[.5, .5]])
        result = summary(prior, torch.eye(2).unsqueeze(1))
        self.assertAlmostEqual(result["kl"], result["variation"])
        self.assertEqual(result["repeat_top1"], 0.)
        self.assertAlmostEqual(result["mean_shift"], 0.)


class HeadAblationTests(unittest.TestCase):
    def test_paired_training_prefix(self):
        short = batches(256, 72, 4)
        long = batches(256, 72, 16)
        self.assertEqual(len(short), 8)
        self.assertTrue(torch.equal(torch.cat(short), torch.cat(long[:8])))

    def test_scale_uses_training_games(self):
        logits = torch.tensor([[0., 1., 12.], [0., -1., -12.]])
        y = torch.tensor([1., -1.])
        mask = torch.ones(2, dtype=torch.bool)
        stats = calibration_controls(torch.nn.Identity(), ((logits, y, mask), (logits, -y, mask)), bins=2)
        self.assertEqual(stats["value"]["scale"], 2.)
        self.assertEqual(stats["score"]["acc"], 0.)

    def test_wrong_saturated_value_gets_stronger_signal(self):
        output = torch.tensor([[0., 5., 0.]], requires_grad=True)

        def magnitude(mode):
            loss = objective(output, torch.tensor([-1.]), torch.tensor([False]), mode)
            return torch.autograd.grad(loss, output)[0][0, 1].item()
        self.assertLess(magnitude("mse"), .01)
        self.assertGreater(magnitude("bce"), 1.9)

    def test_only_double_pass_has_score_gradient(self):
        output = torch.zeros(2, 3, requires_grad=True)
        loss = objective(output, torch.tensor([12.5, -5.5]), torch.tensor([True, False]), "mix")
        grad = torch.autograd.grad(loss, output)[0]
        self.assertLess(grad[0, 2].item(), 0.)
        self.assertEqual(grad[1, 2].item(), 0.)
        self.assertGreater(grad[1, 1].item(), 0.)
