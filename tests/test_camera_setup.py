"""base_camera_poses: poses de cámaras base por escena (clave base_camera_poses de objects.yaml)."""
import tempfile
import unittest
from pathlib import Path

import yaml

from splatsim.utils.render.camera_setup import base_camera_poses


class SceneOverrideTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = str(Path(self.dir.name) / "camera_poses.yaml")
        Path(self.path).write_text(yaml.safe_dump({
            "cameras": {"base_left_rgb": {"xyz": [0, -0.25, 0.1], "rpy": [0, 0, 1]},
                        "base_right_rgb": {"xyz": [0, 0.25, 0.1], "rpy": [0, 0, 2]}},
            "arrangements": {}}))

    def tearDown(self):
        self.dir.cleanup()

    def test_override_replaces_only_named_cameras(self):
        poses = base_camera_poses(self.path, overrides={"base_left_rgb": {"xyz": [0, -0.22, 0.1], "rpy": [0, 0, 1]}})
        self.assertEqual(poses["base_left_rgb"][0], (0, -0.22, 0.1))
        self.assertEqual(poses["base_right_rgb"][0], (0, 0.25, 0.1))

    def test_no_override_reads_file(self):
        self.assertEqual(base_camera_poses(self.path)["base_left_rgb"][0], (0, -0.25, 0.1))

    def test_unknown_camera_fails(self):
        with self.assertRaises(ValueError):
            base_camera_poses(self.path, overrides={"base_top_rgb": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]}})


if __name__ == "__main__":
    unittest.main()
