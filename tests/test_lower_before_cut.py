"""--lower_before_cut_mm: recta de la herramienta con la orientación fija (tool_line.py) y la
secuencia del agente: detenerse, bajar con la cortadora abierta, esperar, cerrar."""
import os

import numpy as np
import pytest

from splatsim.utils.geometry.tool_line import straight_line

URDF = os.path.expanduser("~/data/xarm5_lite_urdf/ufactory_xarm5_urdf/xarm5.urdf")
# pose típica de corte del 2-dic (C20, pos 6): brazo estirado hacia las plantas
Q_CUT = np.array([-0.05, 1.20, -1.75, -0.35, -0.15])
needs_urdf = pytest.mark.skipif(not os.path.exists(URDF), reason="sin el URDF del xArm5")


def urdf_fk():
    yourdfpy = pytest.importorskip("yourdfpy")
    u = yourdfpy.URDF.load(URDF, load_meshes=False, build_collision_scene_graph=False,
                           load_collision_meshes=False)
    names = list(u.actuated_joint_names)
    idx = [names.index(f"joint{i + 1}") for i in range(5)]

    def fk(q):
        cfg = np.zeros(len(names))
        cfg[idx] = q
        u.update_cfg(cfg)
        return u.get_transform("link_eef").copy()
    return fk


@needs_urdf
def test_line_goes_straight_down_with_fixed_orientation():
    fk = urdf_fk()
    start = fk(Q_CUT)
    plan = straight_line(fk, Q_CUT, (0, 0, -0.005), step=0.001)
    assert len(plan) == 5
    for k, q in enumerate(plan, 1):
        T = fk(q)
        np.testing.assert_allclose(T[:3, 3], start[:3, 3] + [0, 0, -0.001 * k], atol=5e-4)
        angle = np.arccos(np.clip((np.trace(T[:3, :3] @ start[:3, :3].T) - 1) / 2, -1, 1))
        assert np.degrees(angle) < 0.5
    # J1 y J5 no cambian (la recta queda en el plano del brazo); no es solo un giro de J4
    np.testing.assert_allclose(plan[-1][[0, 4]], Q_CUT[[0, 4]], atol=1e-3)
    assert np.abs(plan[-1][1:4] - Q_CUT[1:4]).min() > 1e-4 or np.abs(plan[-1][1:3] - Q_CUT[1:3]).max() > 1e-4


@needs_urdf
def test_agent_stops_lowers_then_closes():
    pytest.importorskip("pybullet")
    from splatsim.agents.lerobot_diffusion_agent import LeRobotDiffusionAgent

    agent = object.__new__(LeRobotDiffusionAgent)
    agent._load_ik_dummy_robot()
    agent.hold_count, agent._hold_joints, agent._lower_plan = 0, None, None
    agent.lower_before_cut_mm, agent.lower_speed_mm_s, agent.lower_log = 5.0, 10.0, []
    q, closed = Q_CUT.copy(), 0.0
    start = agent._flange_pose(q)[:3, 3]
    grippers = []
    for _ in range(40):
        obs = {"joint_positions": np.r_[q, closed], "gripper_position": closed, "control_hz": 10}
        # al detenerse la política apunta a Q_CUT; después sigue sacando otras acciones, que no se usan
        joints, gripper = agent._hold_for_closing(obs, Q_CUT if not grippers else Q_CUT + 0.2, 1.0)
        grippers.append(gripper)
        q = joints                       # el brazo llega a cada comando
        if gripper == 1.0:
            closed = min(1.0, closed + 0.25)
    # abierta mientras baja (5 pasos de 1 mm a 10 Hz y 1 de llegada), después cierra
    assert grippers[:5] == [0.0] * 5 and 1.0 in grippers
    first_close = grippers.index(1.0)
    assert first_close <= 7
    end = agent._flange_pose(agent.lower_log[0]["end_actual"])[:3, 3]
    np.testing.assert_allclose(end - start, [0, 0, -0.005], atol=6e-4)
    log = agent.lower_log[0]
    assert log["ok"] and abs(log["flange_dz_mm"] + 5) < 0.6
    assert agent._hold_joints is None    # cerró: la política sigue


@needs_urdf
def test_zero_mm_closes_right_away():
    pytest.importorskip("pybullet")
    from splatsim.agents.lerobot_diffusion_agent import LeRobotDiffusionAgent

    agent = object.__new__(LeRobotDiffusionAgent)
    agent._load_ik_dummy_robot()
    agent.hold_count, agent._hold_joints, agent._lower_plan = 0, None, None
    agent.lower_before_cut_mm, agent.lower_log = 0.0, []
    obs = {"joint_positions": np.r_[Q_CUT, 0.0], "gripper_position": 0.0, "control_hz": 10}
    joints, gripper = agent._hold_for_closing(obs, Q_CUT, 1.0)
    assert gripper == 1.0 and agent.lower_log == []
    np.testing.assert_allclose(joints, Q_CUT)
