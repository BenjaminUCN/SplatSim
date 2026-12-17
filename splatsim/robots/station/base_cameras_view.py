"""Cámaras base fijas en la escena 3D del panel (robot real): campo de visión, cuerpo de la D435i y nombre.

Pose {xyz, rpy} e intrínsecos de configs/xarm5_real.yaml (los mismos con que el panel proyecta la grilla
del tomate, splatsim/robots/station/target_overlay.py). La pose es la del marco óptico OpenCV (x a la
derecha, y hacia abajo, z hacia adelante) de la imagen que entrega el nodo, el de los frustums de viser y
el de d435i_body.stl (scripts/xarm5/robot/build_d435i_mesh.py). En una cámara montada al revés (flip: el
nodo gira la imagen) solo el cuerpo gira 180° en z, como la D415 de la muñeca en el URDF.
"""
import os

import numpy as np

REPO_MESH_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "robot_definitions", "meshes", "wrist_camera")
MESHES = (("d435i_body.stl", (158, 161, 168)), ("d435i_front.stl", (8, 8, 10)))
FRUSTUM_COLOR = (40, 120, 255)
FRUSTUM_SCALE = 0.08          # m: profundidad dibujada del campo de visión


def camera_matrix(xyz, rpy, flip: bool = False) -> np.ndarray:
    """4x4 del marco óptico en el mundo (rpy como el sim: Rz Ry Rx)."""
    from splatsim.robots.xarm.cameras import rpy_matrix
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(rpy)
    if flip:
        T[:3, :3] = T[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
    T[:3, 3] = xyz
    return T


def frustum_shape(intrinsics) -> tuple[float, float]:
    """(fov vertical en rad, ancho/alto) desde (fx, fy, cx, cy), con el centro óptico al medio."""
    fx, fy, cx, cy = (float(v) for v in intrinsics)
    return 2.0 * np.arctan2(cy, fy), (cx / fx) / (cy / fy)


def find_mesh_dir(urdf_path: str | None) -> str | None:
    """La carpeta wrist_camera/ junto al URDF (como el reviewer), o la del repo."""
    for d in ([os.path.join(os.path.dirname(os.path.expanduser(urdf_path)), "wrist_camera")] if urdf_path else []) \
            + [REPO_MESH_DIR]:
        if os.path.isfile(os.path.join(d, MESHES[0][0])):
            return os.path.normpath(d)
    return None


class BaseCamerasView:
    def __init__(self, viser_server, cameras: dict, urdf_path: str | None = None, root: str = "/base_cameras"):
        """cameras: {nombre: {"pose": {"xyz", "rpy"}, "intrinsics": (fx, fy, cx, cy), "flip": bool}}."""
        import trimesh
        import viser.transforms as vtf

        self._handles = []
        mesh_dir = find_mesh_dir(urdf_path)
        meshes = [(trimesh.load(os.path.join(mesh_dir, f)), color) for f, color in MESHES
                  if mesh_dir and os.path.isfile(os.path.join(mesh_dir, f))]
        for name, cam in cameras.items():
            pose = cam.get("pose") or {}
            if "xyz" not in pose or "rpy" not in pose:
                continue
            T = camera_matrix(pose["xyz"], pose["rpy"])
            wxyz = vtf.SO3.from_matrix(T[:3, :3]).wxyz
            body = vtf.SO3.from_matrix(camera_matrix(pose["xyz"], pose["rpy"], bool(cam.get("flip")))[:3, :3]).wxyz
            node = f"{root}/{name}"
            if cam.get("intrinsics"):
                fov, aspect = frustum_shape(cam["intrinsics"])
                self._handles.append(viser_server.scene.add_camera_frustum(
                    f"{node}/frustum", fov=fov, aspect=aspect, scale=FRUSTUM_SCALE, thickness=0.002,
                    color=FRUSTUM_COLOR, wxyz=wxyz, position=T[:3, 3]))
            for i, (mesh, color) in enumerate(meshes):
                self._handles.append(viser_server.scene.add_mesh_simple(
                    f"{node}/mesh{i}", np.asarray(mesh.vertices, dtype=np.float32),
                    np.asarray(mesh.faces, dtype=np.uint32), color=color, wxyz=body, position=T[:3, 3]))
            self._handles.append(viser_server.scene.add_label(
                f"{node}/label", name, position=T[:3, 3] + np.array([0.0, 0.0, 0.03])))
        self.names = [n for n, c in cameras.items() if "xyz" in (c.get("pose") or {})]
        self._visible = True

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, value: bool) -> None:
        self._visible = bool(value)
        for h in self._handles:
            h.visible = self._visible
