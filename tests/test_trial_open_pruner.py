import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.xarm5.trials import run_policy_trials as rpt  # noqa: E402

HOME = [0.0, -0.49, -0.52, -0.29, 0.0, 0.0]


class FakePruner:
    """Cortadora que abre 0.25 por lectura después de recibir la orden de abrir (o nunca, stuck)."""

    def __init__(self, gripper=1.0, stuck=False, home=True):
        self.gripper, self.stuck, self.home = gripper, stuck, home
        self.commands = []

    def command_joint_state(self, q):
        self.commands.append(np.asarray(q))

    def get_observations(self):
        if self.commands and self.commands[-1][-1] == 0.0 and not self.stuck:
            self.gripper = max(0.0, self.gripper - 0.25)
        return {"gripper_position": np.array(self.gripper),
                "reset_joint_command": np.array(HOME) if self.home else None}


class OpenPrunerTest(unittest.TestCase):
    def test_opens_at_home_and_waits(self):
        robot = FakePruner()
        with mock.patch.object(rpt.time, "sleep"):
            self.assertTrue(rpt.open_pruner(robot))
        np.testing.assert_allclose(robot.commands[-1], HOME)   # brazo en home, cortadora en 0
        self.assertLess(robot.gripper, rpt.PRUNER_OPEN_FRACTION)

    def test_stuck_pruner_times_out(self):
        robot = FakePruner(stuck=True)
        clock = iter(np.arange(0.0, 100.0, 1.0))
        with mock.patch.object(rpt.time, "sleep"), mock.patch.object(rpt.time, "monotonic", lambda: next(clock)):
            self.assertFalse(rpt.open_pruner(robot))

    def test_without_home_does_not_command(self):
        robot = FakePruner(home=False)
        self.assertFalse(rpt.open_pruner(robot))
        self.assertEqual(robot.commands, [])


if __name__ == "__main__":
    unittest.main()
