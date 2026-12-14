"""Grilla del tomate proyectada sobre las vistas de cámara del panel, para ponerlo a mano.

En el robot real, run_policy_trials.py pide al operador poner el tomate en la posición k de la grilla
(ask_operator con target y grid). Mientras la pregunta está abierta, el panel dibuja sobre cada cámara
con intrínsecos y pose conocida todas las posiciones de la grilla (puntos chicos con su número) y la
del ensayo (círculo del tamaño del tomate + cruz). Ejes de cámara OpenCV (x a la derecha, y hacia
abajo, z hacia adelante), como las renderiza el sim; los puntos están en el mundo del sim, cuyo origen
es la base del brazo.
  wrist_rgb: WristProjector, la pose sale del URDF del panel (link wrist_camera_link) con las
             articulaciones actuales.
  base_*_rgb: FixedProjector, pose fija {xyz, rpy} de configs/xarm5_real.yaml (rpy como el sim:
             Rz(yaw) Ry(pitch) Rx(roll)).
"""
import os

import cv2
import numpy as np

CAMERA_LINK = "wrist_camera_link"
TOMATO_RADIUS = 0.035                # m, para el círculo de la posición del ensayo
TARGET_COLOR = (255, 40, 200)        # RGB: magenta, se ve sobre hojas, pared y tomate
GRID_COLOR = (255, 255, 255)
SHADOW = (0, 0, 0)


class _Projector:
    def __init__(self, intrinsics):
        """intrinsics: (fx, fy, cx, cy) en píxeles de la imagen que muestra el panel."""
        self.fx, self.fy, self.cx, self.cy = (float(v) for v in intrinsics)

    def camera_pose(self, joints: dict) -> np.ndarray:
        raise NotImplementedError

    def project(self, joints: dict, points) -> tuple[np.ndarray, np.ndarray]:
        """joints: {nombre de joint del URDF: ángulo}; points: Nx3 en el mundo (base del brazo).
        Devuelve (uv Nx2 en píxeles, z N en m; z <= 0 = detrás de la cámara)."""
        T = np.linalg.inv(self.camera_pose(joints))
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        pc = p @ T[:3, :3].T + T[:3, 3]
        z = pc[:, 2]
        safe = np.where(z > 1e-6, z, 1e-6)
        uv = np.stack([self.fx * pc[:, 0] / safe + self.cx, self.fy * pc[:, 1] / safe + self.cy], 1)
        return uv, z


class FixedProjector(_Projector):
    """Cámara fija en el mundo (las bases)."""

    def __init__(self, xyz, rpy, intrinsics):
        from splatsim.robots.xarm.cameras import rpy_matrix

        super().__init__(intrinsics)
        self.T = np.eye(4)
        self.T[:3, :3] = rpy_matrix(rpy)
        self.T[:3, 3] = xyz

    def camera_pose(self, joints: dict) -> np.ndarray:
        return self.T


class WristProjector(_Projector):
    def __init__(self, urdf_path: str, intrinsics):
        """intrinsics: (fx, fy, cx, cy) en píxeles de la imagen que muestra el panel."""
        import yourdfpy

        self.urdf = yourdfpy.URDF.load(os.path.expanduser(urdf_path), load_meshes=False,
                                       build_collision_scene_graph=False, load_collision_meshes=False)
        if CAMERA_LINK not in self.urdf.link_map:
            raise ValueError(f"{urdf_path} no tiene {CAMERA_LINK}")
        self.names = list(self.urdf.actuated_joint_names)
        super().__init__(intrinsics)

    def camera_pose(self, joints: dict) -> np.ndarray:
        self.urdf.update_cfg(np.array([float(joints.get(n, 0.0)) for n in self.names]))
        return self.urdf.get_transform(CAMERA_LINK)


def _text(img, s, org, color, scale=0.5):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, SHADOW, 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_grid(img: np.ndarray, projector: _Projector, joints: dict, grid, target_index=None,
              target=None) -> np.ndarray:
    """Copia de img (RGB) con la grilla y la posición del ensayo. target: el punto (x, y, z) del
    ensayo, si no está en grid o no hay target_index."""
    out = img.copy()
    h, w = out.shape[:2]
    pts = [tuple(p) for p in (grid or [])]
    if target is None and target_index is not None and 0 <= target_index < len(pts):
        target = pts[target_index]
    if pts:
        uv, z = projector.project(joints, pts)
        for i, ((u, v), d) in enumerate(zip(uv, z)):
            if i == target_index or d <= 0 or not (0 <= u < w and 0 <= v < h):
                continue
            c = (int(round(u)), int(round(v)))
            cv2.circle(out, c, 5, SHADOW, 3, cv2.LINE_AA)
            cv2.circle(out, c, 5, GRID_COLOR, 1, cv2.LINE_AA)
            _text(out, str(i), (c[0] + 7, c[1] - 6), GRID_COLOR, 0.45)
    if target is not None:
        (u, v), d = (a[0] for a in projector.project(joints, [target]))
        label = f"#{target_index}" if target_index is not None else "target"
        if d > 0 and 0 <= u < w and 0 <= v < h:
            c = (int(round(u)), int(round(v)))
            r = max(6, int(round(projector.fx * TOMATO_RADIUS / d)))
            for color, width in ((SHADOW, 5), (TARGET_COLOR, 2)):
                cv2.circle(out, c, r, color, width, cv2.LINE_AA)
                cv2.drawMarker(out, c, color, cv2.MARKER_CROSS, 2 * r + 12, width, cv2.LINE_AA)
            _text(out, f"{label}  {d:.2f} m", (c[0] + r + 6, c[1] + 5), TARGET_COLOR, 0.6)
        else:
            # fuera de la imagen: flecha desde el centro hacia donde está
            where = "behind the camera" if d <= 0 else "out of view"
            if d > 0:
                center = np.array([w / 2, h / 2])
                direction = np.array([u, v]) - center
                tip = center + direction * min(0.45 * w / max(abs(direction[0]), 1e-6),
                                               0.45 * h / max(abs(direction[1]), 1e-6), 1.0)
                cv2.arrowedLine(out, tuple(int(x) for x in center), tuple(int(x) for x in tip),
                                TARGET_COLOR, 3, cv2.LINE_AA, tipLength=0.15)
            _text(out, f"{label} {where}", (10, h - 12), TARGET_COLOR, 0.6)
    return out
