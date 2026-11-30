import unittest

import numpy as np
import torch

from splatsim.utils.data.sharpness_augment import (SharpnessRanges, SharpnessShift, convolve, gaussian_kernel,
                                                   motion_kernel, sharpen, sharpen_image)


class SharpnessTest(unittest.TestCase):
    def test_kernels_normalized(self):
        for k in (gaussian_kernel(1.0), motion_kernel(7.0, 30.0), motion_kernel(3.0, 90.0)):
            self.assertAlmostEqual(float(k.sum()), 1.0, places=5)
        horiz = motion_kernel(9.0, 0.0)
        self.assertTrue(torch.allclose(horiz.sum(0)[horiz.sum(0) > 0], horiz.sum(0)[horiz.sum(0) > 0]))
        self.assertGreater(float(horiz[horiz.shape[0] // 2].sum()), 0.99)   # todo en la fila central

    def test_flat_image_unchanged(self):
        img = torch.full((2, 3, 16, 20), 0.4)
        self.assertTrue(torch.allclose(convolve(img, gaussian_kernel(1.5)), img, atol=1e-6))
        self.assertTrue(torch.allclose(sharpen(img, 2.0), img, atol=1e-6))

    def test_blur_lowers_and_sharpen_raises_edges(self):
        img = torch.zeros(3, 32, 32)
        img[:, :, 16:] = 1.0
        edge = lambda x: float((x[:, :, 1:] - x[:, :, :-1]).abs().max())   # noqa: E731
        self.assertLess(edge(convolve(img * 0.5 + 0.25, gaussian_kernel(1.5))), edge(img * 0.5 + 0.25))
        self.assertGreater(edge(sharpen(img * 0.5 + 0.25, 1.0)), edge(img * 0.5 + 0.25))

    def test_same_filter_for_all_frames(self):
        torch.manual_seed(1)
        frame = torch.rand(3, 24, 24)
        for _ in range(10):
            out = SharpnessShift(SharpnessRanges(p=1.0))(torch.stack([frame, frame]))
            self.assertTrue(torch.allclose(out[0], out[1]))
            self.assertTrue(out.min() >= 0 and out.max() <= 1)

    def test_uint8_passthrough_and_layouts(self):
        img = torch.zeros(3, 4, 4, dtype=torch.uint8)
        self.assertIs(SharpnessShift(SharpnessRanges(p=1.0))(img), img)
        rng = np.random.default_rng(0)
        hwc = rng.integers(0, 255, (8, 10, 3), dtype=np.uint8)
        a = sharpen_image(hwc, 1.0)
        b = sharpen_image(np.ascontiguousarray(hwc.transpose(2, 0, 1)), 1.0)
        self.assertEqual(a.shape, hwc.shape)
        self.assertTrue(np.array_equal(a, b.transpose(1, 2, 0)))


if __name__ == "__main__":
    unittest.main()
