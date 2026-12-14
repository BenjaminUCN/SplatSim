"""Volúmenes prohibidos del xArm5 real (splatsim/robots/xarm_real/keepout.py) con configs/xarm5_real.yaml:
las paradas de emergencia del probe del 3-dic quedan bloqueadas y una pose de corte de C20 no."""
import os

import numpy as np
import pytest
import yaml

CFG = yaml.safe_load(open("configs/xarm5_real.yaml"))
needs_urdf = pytest.mark.skipif(not os.path.exists(os.path.expanduser(CFG.get("urdf") or "")),
                                reason="sin el URDF del panel")
# articulaciones (rad) donde el operador detuvo el brazo (~/data/workspace_probe/261203_*)
STOPS = {
    "kinect": [0.0016, 1.0419, -1.1519, -1.21, 0.0],            # x -0.50, y 0
    "kinect_far": [0.0016, 1.6609, -2.0748, -0.9056, 0.0],      # x -0.60, y 0
}
C20_CUT = np.radians([-3.2, 46.0, -94.6, -27.0, 0.0])           # medoide de las órdenes de cortar


@pytest.fixture(scope="module")
def keepout():
    pytest.importorskip("yourdfpy")
    from splatsim.robots.xarm_real.keepout import Keepout
    return Keepout(CFG["urdf"], CFG["keepout"])


@needs_urdf
@pytest.mark.parametrize("name", ["kinect", "kinect_far"])
def test_probe_stops_are_blocked(keepout, name):
    assert keepout.violation(STOPS[name]) is not None


@needs_urdf
def test_cut_pose_and_home_are_free(keepout):
    assert keepout.violation(C20_CUT) is None
    assert keepout.violation(CFG["home_joints"]) is None
