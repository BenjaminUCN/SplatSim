"""solve_tags.py con capturas sintéticas: etiquetas, cámaras base y un sesgo de la muñeca conocidos."""
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from scripts.xarm5.calib.solve_tags import FK, BASE_CAMS, WRIST, run, scene_base_cams
from scripts.xarm5.calib.tag_geometry import K_of, pose, project, tag_corners

REPO = Path(__file__).resolve().parents[1]
SCENE = "xarm5_realscan_v1w100_m87"
TAGS = yaml.safe_load(open(REPO / "scripts/xarm5/calib/tags.yaml"))


def look_at(pos, target):
    """T_W_tag con z (la normal de la etiqueta) apuntando de pos hacia target."""
    z = np.subtract(target, pos); z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z); x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
    T = np.eye(4); T[:3, :3] = np.c_[x, np.cross(z, x), z]; T[:3, 3] = pos
    return T


def synth(rng, fk, truth, wrist_bias, noise_px=0.3, n_poses=300):
    K = {c: K_of(v) for c, v in TAGS["intrinsics"].items()}
    size = {i: TAGS["platform"]["size_mm"] / 1000 for i in TAGS["platform"]["ids"]}
    size.update({i: TAGS["tool"]["size_mm"] / 1000 for i in TAGS["tool"]["ids"]})
    home = np.array([0.0, -0.4886, -0.5235, -0.2858, 0.0])
    caps = []
    for k in range(n_poses):
        q = home + rng.uniform(-1, 1, 5) * [0.6, 0.5, 0.5, 1.0, 0.6]
        T_eef, T_wrist = fk(q)
        det = {}
        for c in (WRIST, *BASE_CAMS):
            T_W_cam = T_wrist @ wrist_bias if c == WRIST else truth[c]
            for key, T in truth.items():
                if not key.startswith(("tag", "tool")):
                    continue
                i = int(key[3:] if key.startswith("tag") else key[4:])
                T_W_tag = T_eef @ T if key.startswith("tool") else T
                if c == WRIST and key.startswith("tool"):
                    continue
                Tc = np.linalg.inv(T_W_cam) @ T_W_tag
                pts = tag_corners(size[i]) @ Tc[:3, :3].T + Tc[:3, 3]
                if (pts[:, 2] < 0.08).any() or Tc[:3, 2] @ Tc[:3, 3] / np.linalg.norm(Tc[:3, 3]) > -0.3:
                    continue      # detrás de la cámara o vista muy rasante / de espaldas
                uv = project(K[c], Tc, tag_corners(size[i]))
                if (uv < 5).any() or (uv[:, 0] > 635).any() or (uv[:, 1] > 355).any():
                    continue
                det.setdefault(c, {})[i] = uv + rng.normal(0, noise_px, uv.shape)
        caps.append({"name": f"{k:03d}", "T_eef": T_eef, "T_wrist": T_wrist, "det": det, "depth": {}})
    return caps, K


@pytest.fixture(scope="module")
def solved():
    cfg = yaml.safe_load(open(REPO / "configs/object_configs/objects.yaml"))[SCENE]
    urdf = Path(cfg["urdf_path"][0]).expanduser()
    if not urdf.exists():
        pytest.skip(f"falta {urdf}")
    rng = np.random.default_rng(0)
    fk = FK(str(urdf))
    scene = scene_base_cams(SCENE)
    truth = {c: pose(Rotation.from_matrix(scene[c][:3, :3]).as_rotvec() + [0.01, -0.02, 0.015],
                     scene[c][:3, 3] + [-0.018, 0.012, 0.006]) for c in BASE_CAMS}   # 2 cm y ~1.5° de la escena
    # en soportes de 10–15 cm en el borde delantero y los costados de la plataforma, a la altura de las cámaras base
    # (que miran horizontal: no ven una etiqueta pegada plana cerca de ellas), inclinadas hacia el robot y arriba
    spots = [(-0.32, -0.10, 0.12), (-0.32, 0.10, 0.12), (-0.32, 0.0, 0.15), (-0.30, -0.22, 0.10),
             (-0.30, 0.22, 0.10), (-0.32, -0.05, 0.08), (-0.32, 0.05, 0.08), (-0.31, 0.16, 0.14)]
    for i, s in zip(TAGS["platform"]["ids"], spots):
        truth[f"tag{i}"] = look_at(s, (0.0, s[1] * 0.3, 0.30))
    tool_R = Rotation.from_euler("xyz", [0.2, -1.2, 0.1]).as_matrix()
    truth[f"tool{TAGS['tool']['ids'][0]}"] = pose(Rotation.from_matrix(tool_R).as_rotvec(), [0.02, 0.0, 0.09])
    bias = pose(np.radians([0.4, -0.3, 0.2]), [0.003, -0.002, 0.004])
    caps, K = synth(rng, fk, truth, bias)
    return run(caps, TAGS, K, scene), truth, bias


def test_base_cameras_recovered(solved):
    res, truth, _ = solved
    for c in BASE_CAMS:
        assert np.linalg.norm(res["C"][0][c][:3, 3] - truth[c][:3, 3]) < 0.003


def test_wrist_bias_recovered(solved):
    res, _, bias = solved
    dW = res["C"][0]["dW"]
    assert np.linalg.norm(dW[:3, 3] - bias[:3, 3]) < 0.0015
    assert np.degrees(np.linalg.norm(Rotation.from_matrix(dW[:3, :3].T @ bias[:3, :3]).as_rotvec())) < 0.15


def test_a_carries_wrist_bias_b_does_not(solved):
    res, truth, _ = solved
    common = [k for k in res["A"][0] if k.startswith("tag") and k in res["B"][0]]
    assert common
    err = lambda n: np.mean([np.linalg.norm(res[n][0][k][:3, 3] - truth[k][:3, 3]) for k in common])  # noqa: E731
    assert err("B") < 0.003 and err("C") < 0.002
    assert err("A") > err("C")        # A hereda el sesgo de la muñeca
