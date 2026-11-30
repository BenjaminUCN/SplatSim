import unittest

import numpy as np
import torch

from splatsim.utils.data.color_augment import MEASURED_REAL, ColorRanges, ColorShift, apply_color, fixed_shift, shift_image
from splatsim.utils.data.relative_actions import to_absolute, to_relative


class ColorTest(unittest.TestCase):
    def test_identity(self):
        img = torch.rand(2, 3, 8, 8)
        self.assertTrue(torch.allclose(apply_color(img, (1, 1, 1)), img))

    def test_gains_and_saturation(self):
        img = torch.full((3, 4, 4), 0.5)
        out = apply_color(img, (0.8, 1.0, 1.2))
        self.assertTrue(torch.allclose(out[:, 0, 0], torch.tensor([0.4, 0.5, 0.6])))
        gray = apply_color(img * torch.tensor([1.0, 0.5, 0.2]).view(3, 1, 1), (1, 1, 1), saturation=0.0)
        self.assertTrue(torch.allclose(gray[0], gray[1]) and torch.allclose(gray[1], gray[2]))

    def test_same_shift_for_all_frames(self):
        torch.manual_seed(0)
        frame = torch.rand(3, 6, 6)
        out = ColorShift(ColorRanges(p=1.0))(torch.stack([frame, frame]))   # (T, C, H, W)
        self.assertTrue(torch.allclose(out[0], out[1]))
        self.assertFalse(torch.allclose(out[0], frame))
        self.assertTrue(out.min() >= 0 and out.max() <= 1)

    def test_ranges_cover_measured(self):
        r = ColorRanges()
        for (lo, hi), v in zip((r.r, r.g, r.b, r.saturation), MEASURED_REAL):
            self.assertTrue(lo <= v <= hi)
        out = fixed_shift(*MEASURED_REAL)(torch.full((3, 2, 2), 0.5))
        self.assertTrue(out[0, 0, 0] < out[2, 0, 0])      # más azul, como el real

    def test_shift_image_layouts(self):
        hwc = np.full((4, 5, 3), 128, np.uint8)
        chw = np.full((3, 4, 5), 128, np.uint8)
        a, b = shift_image(hwc, (0.8, 1.0, 1.2)), shift_image(chw, (0.8, 1.0, 1.2))
        self.assertEqual(a.shape, hwc.shape)
        self.assertEqual(b.shape, chw.shape)
        self.assertTrue(np.array_equal(a[0, 0], b[:, 0, 0]))

    def test_uint8_passthrough(self):
        img = torch.zeros(3, 2, 2, dtype=torch.uint8)
        self.assertIs(ColorShift(ColorRanges(p=1.0))(img), img)


class RelativeJointsTest(unittest.TestCase):
    def test_round_trip_joints(self):
        state = torch.tensor([[[0.1, -0.4, -0.5, -0.3, 0.0, 0.0],
                               [0.2, -0.5, -0.6, -0.2, 0.1, 0.0]]])          # (B, n_obs, 6)
        action = torch.tensor([[[0.25, -0.45, -0.7, -0.1, 0.1, 1.0]]])         # (B, H, 6)
        rel = to_relative(action, state, 1, "joints")
        self.assertTrue(torch.allclose(rel[0, 0, :5], torch.tensor([0.05, 0.05, -0.1, 0.1, 0.0])))
        self.assertEqual(float(rel[0, 0, 5]), 1.0)                             # pinza absoluta
        back = to_absolute(rel[0, 0].numpy(), state[0, 1].numpy().astype(np.float64), "joints")
        self.assertTrue(np.allclose(back, action[0, 0].numpy(), atol=1e-6))

    def test_joints_not_wrapped(self):
        state = torch.zeros(1, 1, 6)
        action = torch.tensor([[[3.5, 0, 0, 0, 0, 0]]])
        self.assertAlmostEqual(float(to_relative(action, state, 0, "joints")[0, 0, 0]), 3.5, places=5)

    def test_pose_unchanged(self):
        state = torch.zeros(1, 1, 7)
        action = torch.tensor([[[0.1, 0, 0, 3.5, 0, 0, 1.0]]])
        rel = to_relative(action, state, 0)
        self.assertAlmostEqual(float(rel[0, 0, 3]), 3.5 - 2 * np.pi, places=5)


if __name__ == "__main__":
    unittest.main()
