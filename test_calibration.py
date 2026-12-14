import unittest
import torch
from owod.calibrate import Calibrator, factor


class CalibrationTests(unittest.TestCase):
    def test_routing(self):
        self.assertEqual(factor("Medical", 1, (0, 0)), 1.0)
        self.assertEqual(factor("Medical", 1), 1.0)
        self.assertLess(factor("Medical", 1, (1, 0)), 1.0)
        self.assertLess(factor("Game", 0, (1, 0)), factor("Game", 0))
        for d, z in [("Game", 0.3), ("Surgical", 0), ("Aerial", 0)]:
            self.assertEqual(factor(d, z, (1, 1)), factor(d, z))

    def test_fit(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        cal = Calibrator(torch.randn(8, 3, 1024), torch.arange(8) % 2)
        pred = {
            0: dict(
                boxes=torch.zeros(3, 4),
                uids=torch.arange(3),
                scores=torch.ones(3),
                labels=torch.arange(3),
            )
        }
        out, z = cal.predict(torch.randn(3, 1024), pred)
        self.assertTrue(torch.isfinite(z).all())
        self.assertTrue((out[0]["scores"] <= 1).all())
        self.assertAlmostEqual(
            float(out[0]["scores"][2]), factor("Game", float(z[2])), places=6
        )
        self.assertTrue(torch.isfinite(cal.features(torch.randn(3, 1024), 2)[1]).all())
