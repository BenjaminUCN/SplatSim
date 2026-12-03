import sys
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.xarm5.trials import run_policy_trials as rpt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class ZigzagTest(unittest.TestCase):
    def setUp(self):
        self.grid = yaml.safe_load(open(ROOT / "configs/eval_grid_4x4.yaml"))["positions"]

    def test_rows_alternate_direction(self):
        self.assertEqual(rpt.zigzag_order(self.grid, range(4, 16)),
                         [4, 5, 6, 7, 11, 10, 9, 8, 12, 13, 14, 15])
        self.assertEqual(rpt.zigzag_order(self.grid, range(16))[:8], [0, 1, 2, 3, 7, 6, 5, 4])

    def test_subset_keeps_row_order_given(self):
        self.assertEqual(rpt.zigzag_order(self.grid, [13, 9, 14, 10]), [13, 14, 10, 9])


if __name__ == "__main__":
    unittest.main()
