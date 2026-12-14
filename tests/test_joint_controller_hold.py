"""El feedforward de velocity no hace pasarse del objetivo cuando un objetivo llega atrasado (robot real)."""
import unittest

import numpy as np

from splatsim.robots.joint_controller import ControllerGains, JointController


def max_past_target(gains: ControllerGains) -> float:
    """Rampa de 0.04 rad por objetivo a 10 Hz, con cada 8vo objetivo 0.25 s tarde (la política infiriendo)."""
    c = JointController("velocity", 0.1, gains)
    q, t, dt = np.zeros(1), 0.0, 1 / 30
    c.reset(q, t)
    targets, tt, tgt = [], 0.0, 0.0
    for k in range(24):
        tt += 0.25 if k % 8 == 0 and k > 0 else 0.1
        tgt += 0.04 if k < 16 else 0.0
        targets.append((tt, tgt))
    i, worst = 0, 0.0
    while t < 4.0:
        while i < len(targets) and targets[i][0] <= t:
            c.set_target(np.array([targets[i][1]]), t)
            i += 1
        _, v = c.step(q, t, dt)
        q, t = q + v * dt, t + dt
        worst = max(worst, q[0] - (targets[i - 1][1] if i else 0.0))
    return worst


class HoldAtTargetTest(unittest.TestCase):
    def test_hold_at_target_cuts_overshoot(self):
        default = max_past_target(ControllerGains())
        real = max_past_target(ControllerGains(stale_periods=1.0, hold_at_target=True))
        self.assertGreater(default, 0.05)
        self.assertLess(real, 0.03)

    def test_default_gains_unchanged(self):
        self.assertFalse(ControllerGains().hold_at_target)
        self.assertEqual(ControllerGains().stale_periods, 2.0)


if __name__ == "__main__":
    unittest.main()
