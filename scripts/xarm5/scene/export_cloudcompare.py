"""Exporta una escena xArm5 a PLY para revisar en CloudCompare la alineación del splat con el robot.

Todo queda en el marco del mundo del sim (el de PyBullet: la base del robot en el origen, z hacia arriba, metros):
  splat.ply        los gaussianos como puntos (world = transformation · splat), con color (SH de grado 0) y los campos
                   escalares opacity y link (índice del link de PyBullet al que los asignan las etiquetas; -1 = fondo)
  robot_splat.ply  las mallas del URDF de la escena en la pose del splat (splat_joint_states, splat_gripper_value),
                   un color por link: los gaussianos del robot deberían caer sobre ellas
  robot_reset.ply  las mismas mallas en el reset de la escena (joint_states), el que usan las demos
  world.ply        ejes del mundo (x rojo, y verde, z azul; 0.3 m) y una grilla de 1 x 1 m en z = 0 (la cara de la
                   base del robot), para ver si la mesa o el piso del splat están inclinados
  links.txt        índice y nombre de cada link (para filtrar splat.ply por el campo link)

    python scripts/xarm5/scene/export_cloudcompare.py <escena> [--out ~/data/cad/cloudcompare] [--min-opacity 0.2]

En CloudCompare: abrir los cuatro PLY juntos. En splat.ply, Edit > Scalar fields > Filter by value sobre "link" para
ver solo el robot (>= 0) o solo el fondo (-1), y sobre "opacity" para quitar los gaussianos casi transparentes.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pybullet as p
import trimesh
import yaml
from plyfile import PlyData, PlyElement

REPO = Path(__file__).resolve().parents[3]
C0 = 0.28209479177387814          # SH de grado 0
PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                    [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128], [220, 190, 255],
                    [170, 110, 40], [128, 0, 0], [170, 255, 195], [128, 128, 0], [0, 0, 128]], np.uint8)


def splat_points(cfg: dict, labels: np.ndarray, min_opacity: float):
    path = Path(cfg["model_path"]).expanduser() / "point_cloud"
    ply = sorted(path.glob("iteration_*/point_cloud.ply"), key=lambda q: int(q.parent.name.split("_")[1]))[-1]
    v = PlyData.read(str(ply))["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    rgb = np.clip(0.5 + C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1), 0, 1)
    opacity = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64)))
    T = np.array(cfg["transformation"]["matrix"], np.float64)
    world = xyz @ T[:3, :3].T + T[:3, 3]
    # las etiquetas cubren, en orden, los gaussianos dentro de la caja del robot (get_segmented_indices)
    lo, hi = np.array(cfg["aabb"]["bounding_box"][0]), np.array(cfg["aabb"]["bounding_box"][1])
    inside = np.nonzero(np.all((world > lo) & (world < hi), 1))[0]
    link = np.full(len(world), -1, np.int32)
    if len(inside) == len(labels):
        link[inside] = labels
    else:
        print(f"  ojo: {len(inside)} gaussianos en la caja y {len(labels)} etiquetas: no se asignan links")
    keep = opacity >= min_opacity
    print(f"  {ply}: {len(world)} gaussianos, {keep.sum()} con opacidad >= {min_opacity}")
    return world[keep], rgb[keep], opacity[keep], link[keep]


def write_points(path: Path, xyz, rgb, opacity, link):
    data = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"),
                                     ("blue", "u1"), ("opacity", "f4"), ("link", "i4")])
    data["x"], data["y"], data["z"] = xyz.T
    data["red"], data["green"], data["blue"] = (rgb * 255).round().astype(np.uint8).T
    data["opacity"], data["link"] = opacity, link
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(str(path))


def load_robot(urdf: str):
    src = open(urdf).read()
    base = str(Path(urdf).parent) + "/"
    src = re.sub(r'filename="(?!/)', 'filename="' + base, src)
    tmp = Path("/tmp") / f"cc_{Path(urdf).name}"
    tmp.write_text(src)
    return p.loadURDF(str(tmp), useFixedBase=True)


def set_pose(rid: int, q, gripper: float):
    for j, v in enumerate(q):
        if j < p.getNumJoints(rid) and p.getJointInfo(rid, j)[2] != p.JOINT_FIXED:
            p.resetJointState(rid, j, float(v))
    for j in range(p.getNumJoints(rid)):     # la cortadora: la fracción del recorrido (1 = cerrada)
        name = p.getJointInfo(rid, j)[1].decode()
        if name in ("hand_held_jaw_joint", "gripper_drive_joint"):
            p.resetJointState(rid, j, gripper * p.getJointInfo(rid, j)[9])


def robot_mesh(rid: int) -> trimesh.Trimesh:
    parts = []
    for vs in p.getVisualShapeData(rid):
        link, geom = vs[1], vs[2]
        if geom != p.GEOM_MESH:
            continue
        m = trimesh.load(vs[4].decode(), force="mesh")
        m.apply_scale(vs[3][0])
        Tv = np.eye(4); Tv[:3, :3] = np.reshape(p.getMatrixFromQuaternion(vs[6]), (3, 3)); Tv[:3, 3] = vs[5]
        if link == -1:
            pos, orn = p.getBasePositionAndOrientation(rid)
        else:
            s = p.getLinkState(rid, link, computeForwardKinematics=True); pos, orn = s[4], s[5]   # marco del link (URDF)
        Tl = np.eye(4); Tl[:3, :3] = np.reshape(p.getMatrixFromQuaternion(orn), (3, 3)); Tl[:3, 3] = pos
        m.apply_transform(Tl @ Tv)
        m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.r_[PALETTE[(link + 1) % len(PALETTE)], 255])
        parts.append(m)
    return trimesh.util.concatenate(parts)


def world_reference() -> trimesh.Trimesh:
    parts = []
    for axis, color in ((0, [255, 0, 0]), (1, [0, 200, 0]), (2, [0, 0, 255])):
        c = trimesh.creation.cylinder(radius=0.004, height=0.3, sections=12)
        T = np.eye(4); T[2, 3] = 0.15
        if axis == 0:
            T = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]) @ T
        elif axis == 1:
            T = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]) @ T
        c.apply_transform(T)
        c.visual = trimesh.visual.ColorVisuals(c, vertex_colors=color + [255])
        parts.append(c)
    for k in np.arange(-0.5, 0.501, 0.1):            # grilla en z = 0, cada 10 cm
        for along in (0, 1):
            b = trimesh.creation.box([1.0, 0.002, 0.001] if along == 0 else [0.002, 1.0, 0.001])
            b.apply_translation([0, k, 0] if along == 0 else [k, 0, 0])
            b.visual = trimesh.visual.ColorVisuals(b, vertex_colors=[120, 120, 120, 255])
            parts.append(b)
    return trimesh.util.concatenate(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--out", type=Path, default=Path.home() / "data" / "cad" / "cloudcompare")
    ap.add_argument("--min-opacity", type=float, default=0.2)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / "configs/object_configs/objects.yaml"))[a.scene]
    out = a.out.expanduser() / a.scene
    out.mkdir(parents=True, exist_ok=True)

    labels = np.load(REPO / f"data/labels_path/{a.scene}_labels.npy").astype(np.int32)
    write_points(out / "splat.ply", *splat_points(cfg, labels, a.min_opacity))

    p.connect(p.DIRECT)
    urdf = str(Path(cfg["urdf_path"][0]).expanduser())
    rid = load_robot(urdf)
    with open(out / "links.txt", "w") as f:
        for j in range(p.getNumJoints(rid)):
            f.write(f"{j}\t{p.getJointInfo(rid, j)[12].decode()}\n")
    q_splat = cfg.get("splat_joint_states", cfg["joint_states"])[0]
    set_pose(rid, q_splat, float(cfg.get("splat_gripper_value", 0.0)))
    robot_mesh(rid).export(out / "robot_splat.ply")
    set_pose(rid, cfg["joint_states"][0], 0.0)
    robot_mesh(rid).export(out / "robot_reset.ply")
    world_reference().export(out / "world.ply")
    print(f"  URDF {urdf}\n  pose del splat {q_splat}, reset {cfg['joint_states'][0]}\n-> {out}")


if __name__ == "__main__":
    main()
