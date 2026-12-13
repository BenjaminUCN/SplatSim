"""Detección de AprilTag y geometría común de capture_tags.py y solve_tags.py."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

_DETECTOR = None


def detect(rgb) -> dict[int, np.ndarray]:
    """id -> esquinas (4x2, px) de cada tag36h11 en la imagen, en el orden de OpenCV: arriba-izq, arriba-der,
    abajo-der, abajo-izq (en el marco de la etiqueta: x a la derecha, y hacia arriba, z saliendo de la hoja)."""
    global _DETECTOR
    if _DETECTOR is None:
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        _DETECTOR = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), p)
    gray = rgb if rgb.ndim == 2 else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = _DETECTOR.detectMarkers(gray)
    return {} if ids is None else {int(i): c.reshape(4, 2).astype(float) for i, c in zip(ids.ravel(), corners)}


def tag_corners(size_m: float) -> np.ndarray:
    """Esquinas 3D (4x3) en el marco de la etiqueta, en el orden de detect()."""
    h = size_m / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)


def K_of(c: dict) -> np.ndarray:
    return np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]], float)


def pose(rvec, t) -> np.ndarray:
    T = np.eye(4); T[:3, :3] = Rotation.from_rotvec(rvec).as_matrix(); T[:3, 3] = t
    return T


def vec(T) -> np.ndarray:
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def project(K, T_cam_from_x, pts) -> np.ndarray:
    p = pts @ T_cam_from_x[:3, :3].T + T_cam_from_x[:3, 3]
    uv = p[:, :2] / p[:, 2:3]
    return uv * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def pnp(K, corners2d, size_m) -> np.ndarray:
    """T_cam_tag (4x4) de una etiqueta por IPPE."""
    ok, r, t = cv2.solvePnP(tag_corners(size_m), corners2d, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return pose(r.ravel(), t.ravel())
