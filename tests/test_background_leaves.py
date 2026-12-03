import unittest

import numpy as np

from splatsim.utils.scene.background_leaves import BackgroundRanges, draw_background


class BackgroundLeavesTest(unittest.TestCase):
    leaves = ["a.ply", "b.ply", "c.ply"]

    def test_deterministic_and_in_range(self):
        r = BackgroundRanges()
        tomato = (-0.8, 0.1, 0.2)
        a = draw_background(12, self.leaves, tomato, r, seed=3)
        self.assertEqual(a, draw_background(12, self.leaves, tomato, r, seed=3))
        self.assertNotEqual(a, draw_background(13, self.leaves, tomato, r, seed=3))
        self.assertTrue(r.n_min <= len(a) <= r.n_max)
        for e in a:
            x, y, z = e["position"]
            self.assertTrue(tomato[0] - r.depth_max - 1e-6 <= x <= tomato[0] - r.depth_min + 1e-6)
            self.assertTrue(r.y[0] <= y <= r.y[1] and r.z[0] <= z <= r.z[1])
            self.assertAlmostEqual(float(np.linalg.norm(e["wxyz"])), 1.0, places=3)
            self.assertTrue(r.scale[0] <= e["scale"] <= r.scale[1])
            self.assertIn(e["ply"], self.leaves)
        self.assertEqual(len({e["name"] for e in a}), len(a))

    def test_more_leaves_low(self):
        r = BackgroundRanges(n_min=400, n_max=400)
        z = np.array([e["position"][2] for e in draw_background(1, self.leaves, (-0.8, 0, 0), r)])
        mid = (r.z[0] + r.z[1]) / 2
        self.assertGreater((z < mid).mean(), 0.6)

    def test_no_leaves(self):
        self.assertEqual(draw_background(1, [], (-0.8, 0, 0)), [])


if __name__ == "__main__":
    unittest.main()
