"""Cámaras base en la vista 3D del panel y URDF sin los ejes de la cámara de muñeca."""
import importlib.util
import os
import sys

import numpy as np
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from splatsim.robots.station.base_cameras_view import camera_matrix, find_mesh_dir, frustum_shape  # noqa: E402


def test_real_base_cameras_see_the_eval_grid():
    """Con el marco de la vista 3D, toda la grilla 4x4 queda delante de cada cámara base y dentro de su imagen."""
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/xarm5_real.yaml")))
    grid = np.array(yaml.safe_load(open(os.path.join(ROOT, "configs/eval_grid_4x4.yaml")))["positions"])
    for name in ("base_left_rgb", "base_right_rgb"):
        cam = cfg["cameras"][name]
        T = camera_matrix(cam["pose"]["xyz"], cam["pose"]["rpy"])
        pc = (grid - T[:3, 3]) @ T[:3, :3]
        fx, fy, cx, cy = cam["intrinsics"]
        assert (pc[:, 2] > 0).all()
        u, v = fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy
        assert (u > 0).all() and (u < 640).all() and (v > 0).all() and (v < 360).all()


def test_flip_turns_only_x_and_y():
    a, b = camera_matrix([0, 0, 0], [0.1, 0.2, 0.3]), camera_matrix([0, 0, 0], [0.1, 0.2, 0.3], flip=True)
    np.testing.assert_allclose(b[:3, 2], a[:3, 2])
    np.testing.assert_allclose(b[:3, 0], -a[:3, 0])


def test_frustum_shape_and_repo_mesh():
    fov, aspect = frustum_shape((450.0, 450.0, 320.0, 180.0))
    assert np.isclose(fov, 2 * np.arctan(180 / 450)) and np.isclose(aspect, 320 / 180)
    assert find_mesh_dir(None) is not None          # d435i_body.stl del repo


def test_drop_camera_axes_keeps_everything_else():
    spec = importlib.util.spec_from_file_location("b", os.path.join(ROOT, "scripts/xarm5/robot/build_hand_held_urdf.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    urdf = """<robot name="r">
  <link name="wrist_camera_link" />
  <link name="wrist_camera_vis_x_link">
    <visual><geometry><cylinder radius="0.005" length="0.1" /></geometry></visual>
  </link>
  <joint name="wrist_camera_vis_x_joint" type="fixed">
    <parent link="wrist_camera_link" />
    <child link="wrist_camera_vis_x_link" />
  </joint>
  <link name="hand_held_base" />
</robot>
"""
    out = mod.drop_camera_axes(urdf)
    assert "wrist_camera_vis" not in out
    assert '<link name="wrist_camera_link" />' in out and '<link name="hand_held_base" />' in out
