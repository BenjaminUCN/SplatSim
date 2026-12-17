"""tomato_offset.py: detección del tomate rojo y triangulación con dos cámaras fijas."""
import unittest

import numpy as np


class TomatoOffsetTest(unittest.TestCase):
    def setUp(self):
        from scripts.xarm5.trials import tomato_offset
        from splatsim.robots.station.target_overlay import FixedProjector
        self.t = tomato_offset
        intr = (455.0, 455.0, 320.0, 180.0)
        # como las bases: a los lados del brazo, mirando hacia -x (las plantas)
        self.left = FixedProjector((-0.15, -0.20, 0.14), (-1.569, -0.035, 1.179), intr)
        self.right = FixedProjector((-0.15, 0.19, 0.14), (-1.607, 0.0, 1.907), intr)

    def test_triangulates_a_point(self):
        X = np.array([-0.75, -0.05, 0.12])
        rays = []
        for proj in (self.left, self.right):
            (u, v), z = (a[0] for a in proj.project({}, [X]))
            self.assertGreater(z, 0)
            rays.append(self.t.ray(proj, {}, u, v))
        Y, gap = self.t.triangulate(rays)
        np.testing.assert_allclose(Y, X, atol=1e-6)
        self.assertLess(gap, 1e-6)

    def test_depth_is_the_uncertain_axis(self):
        X = np.array([-0.75, -0.05, 0.12])
        views = {}
        for name, proj in (("l", self.left), ("r", self.right)):
            (u, v), _ = (a[0] for a in proj.project({}, [X]))
            views[name] = {"proj": proj, "det": {"u": u, "v": v}}
        sd = self.t.triangulation_sd(views, 10.0)
        self.assertGreater(sd[0], 2 * sd[1])

    def test_detects_red_disc_near_projection(self):
        import cv2
        img = np.full((360, 640, 3), (40, 120, 40), np.uint8)    # hojas
        cv2.circle(img, (350, 200), 25, (200, 30, 20), -1)       # tomato (RGB)
        cv2.circle(img, (60, 60), 25, (200, 30, 20), -1)         # otro rojo, fuera de la región
        det = self.t.detect(img, (330, 190), 25.0, 4.0, 70)
        self.assertIsNotNone(det)
        self.assertAlmostEqual(det["u"], 350, delta=2)
        self.assertAlmostEqual(det["v"], 200, delta=2)
        self.assertAlmostEqual(det["r_px"], 25, delta=2)


if __name__ == "__main__":
    unittest.main()
