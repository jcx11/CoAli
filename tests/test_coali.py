import math
import unittest

import torch
from ultralytics.cfg import DEFAULT_CFG

from coali.counting import CounterByTrack, score
from coali.model import CoAliPose, WiseBoxLoss, wiou_v1


class TestNetwork(unittest.TestCase):
    def test_groups(self):
        for group in "ABCD":
            with self.subTest(group=group):
                model = CoAliPose(group).eval()
                model.args = DEFAULT_CFG
                self.assertEqual(isinstance(model.init_criterion().bbox_loss, WiseBoxLoss),
                                 group in "CD")
                ca = group in "BD"
                self.assertEqual(model.model[-1].f, [16, 19, 22] if ca else [15, 18, 21])
                if ca:
                    self.assertEqual(model.model[10].alpha, 0.5)
                    self.assertEqual(model.model[10].bn1.eps, 0.001)
                    self.assertEqual(model.model[10].bn1.momentum, 0.03)
                    self.assertIn(10, model.save)
                expected = 3302995 if ca else 3296835
                self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
                with torch.no_grad():
                    out = model(torch.zeros(1, 3, 128, 128))[0]
                    self.assertEqual(tuple(out.shape), (1, 63, 336))
                    self.assertTrue(torch.isfinite(out).all())

    def test_wiou(self):
        pred = torch.tensor([[0., 0., 2., 2.], [0., 0., 2., 2.],
                             [0., 0., 1., 1.]], requires_grad=True)
        target = torch.tensor([[0., 0., 2., 2.], [1., 0., 3., 2.], [2., 2., 3., 3.]])
        loss = wiou_v1(pred, target).flatten()
        expected = torch.tensor([0., 2 / 3 * math.exp(1 / 13), math.exp(8 / 18)])
        torch.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-5)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(pred.grad).all())


class TestSegments(unittest.TestCase):
    def test_switch(self):
        c = CounterByTrack()
        for i, action in enumerate([0] * 10 + [4] * 20):
            c.observe(i, 7, action)
            if i == 13:
                self.assertFalse(c.events)
            if i == 14:
                self.assertEqual(c.events[0]["stop"], 10)
        c.finish()
        c.finish()
        self.assertEqual(c.counts, {"cross_jump": 1, "feet_together_jump": 1})

    def test_thresholds(self):
        c = CounterByTrack()
        for i in range(19):
            c.observe(i, 1, 2)
            if i < 9:
                c.observe(i, 2, 7)
        c.finish()
        self.assertFalse(c.counts)

    def test_gap_breaks_switch(self):
        c = CounterByTrack()
        for i in range(15):
            if i != 12:
                c.observe(i, 3, 0 if i < 9 else 1)
        c.finish()
        self.assertEqual(c.counts, {"cross_jump": 1})

    def test_score(self):
        self.assertEqual(score({"cross_jump": 3}, 0.8, 1), (7.5, 5))
        self.assertEqual(score({}, 1, 5), (0, 0))
        with self.assertRaises(ValueError):
            score({}, 1.1, 0)


if __name__ == "__main__":
    unittest.main()
