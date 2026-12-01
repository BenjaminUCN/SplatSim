"""Grilla del tomate proyectada en wrist_rgb (splatsim/robots/station/target_overlay.py) y la
pregunta al operador que la lleva."""
import os

import numpy as np
import pytest

from splatsim.robots.station.operator import OperatorPrompt

URDF = os.path.expanduser("~/data/xarm5_lite_urdf/ufactory_xarm5_urdf/xarm5_b3_d415_w15_s50_rs.urdf")
HOME = {"joint1": 0.0, "joint2": -0.4886, "joint3": -0.5235, "joint4": -0.2858, "joint5": 0.0}
INTR = (454.22, 453.58, 320.46, 173.40)


def test_prompt_carries_target_until_answered():
    op = OperatorPrompt()
    pid = op.ask("place it", ["Start"], target_index=2, target=[1, 2, 3], grid=[[0, 0, 0], [1, 1, 1]])
    assert (op.target_index, op.target, len(op.grid)) == (2, (1.0, 2.0, 3.0), 2)
    op.reply(pid, "Start")
    assert op.grid is None and op.target is None and op.target_index is None
    op.ask("result?", ["Success"])
    assert op.grid is None


@pytest.mark.skipif(not os.path.exists(URDF), reason="URDF del robot real no está en este equipo")
def test_projection_and_drawing():
    from splatsim.robots.station.target_overlay import WristProjector, draw_grid

    proj = WristProjector(URDF, INTR)
    # un punto sobre el eje óptico cae en el centro óptico
    proj.urdf.update_cfg(np.array([HOME.get(n, 0.0) for n in proj.names]))
    T = proj.urdf.get_transform("wrist_camera_link")
    on_axis = T[:3, 3] + 0.6 * T[:3, 2]
    uv, z = proj.project(HOME, [on_axis, T[:3, 3] - 0.3 * T[:3, 2]])
    assert np.allclose(uv[0], INTR[2:], atol=1e-6) and z[0] == pytest.approx(0.6)
    assert z[1] < 0                                   # detrás de la cámara
    img = np.zeros((360, 640, 3), np.uint8)
    out = draw_grid(img, proj, HOME, [list(on_axis), [5.0, 0, 0]], target_index=0)
    assert out.shape == img.shape and out.any() and not img.any()
    # el círculo del ensayo rodea el centro óptico
    u, v = int(INTR[2]), int(INTR[3])
    assert out[v - 60:v + 60, u - 60:u + 60].any()


def test_fixed_projector_matches_sim_camera_axes():
    """Una base mirando a -x (las plantas) con rpy del sim: un punto delante cae en el centro óptico."""
    from splatsim.robots.station.target_overlay import FixedProjector
    from splatsim.robots.xarm.cameras import rpy_matrix

    rpy = (-1.562, 0.0, -4.958)
    proj = FixedProjector((-0.18, -0.19, 0.142), rpy, (456.8, 456.0, 326.5, 188.4))
    forward = rpy_matrix(rpy)[:, 2]
    assert forward[0] < -0.9                          # el eje óptico mira hacia las plantas (-x)
    uv, z = proj.project({}, [np.add((-0.18, -0.19, 0.142), 0.7 * forward)])
    assert np.allclose(uv[0], (326.5, 188.4), atol=1e-6) and z[0] == pytest.approx(0.7)
