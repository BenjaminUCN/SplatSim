"""Tomate real con forma definida y textura de las fotos, convertido en gaussianas planas sobre su superficie.

    python scripts/xarm5/scene/texture_tomato.py --name tomato_real_tab_tex

Idea del usuario (30-nov): el splat del tomate (tomato_real_tab, 3DGS de las fotos de tomate_tab) se ve más blando que
la D415 real, y entrenarlo a resolución completa no lo mejoró (tomato_real_tab_hd). Aquí la forma y el color se
separan:
1. forma: el visual hull de las máscaras de tomate_tab (232 fotos con pose COLMAP), en una grilla de vóxeles en el
   marco del objeto (el de tomato_real_tab: base del fruto en el origen, z por el pedúnculo, metros), y marching cubes;
   el fruto, el cáliz, el pedúnculo y la rama quedan con su silueta real;
2. color: cada punto de la superficie toma el color de UNA foto, la que lo ve más de frente y de más cerca entre las
   que lo ven sin oclusión (rayos contra la misma malla) y dentro de la máscara erosionada; elegir una en vez de
   promediar varias evita el desenfoque que dan los errores de pose;
3. gaussianas: un disco plano por punto, cada --spacing m, orientado según la normal, con el color como SH de orden 0
   y opacidad 0.99. Quedan en las coordenadas de COLMAP, así el objeto reusa la transformación de tomato_real_tab.
Escribe ~/data/output/<name>/point_cloud/iteration_30000/point_cloud.ply, hull.ply (la malla en el marco del objeto)
y <name>_views.png. El objeto en objects.yaml se agrega aparte (copia de tomato_real_tab con otro ply_path).
"""
import glob
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import tyro
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # raíz del repo
from splatsim.utils.paths import OBJECTS_CONFIG  # noqa: E402
from splatsim.utils.scene.hand_held import read_ply, write_ply  # noqa: E402

SH_C0 = 0.28209479177387814


@dataclass
class Args:
    name: str = "tomato_real_tab_tex"
    source: Path = Path.home() / "data/Colmaps/tomate_tab"
    reference: str = "tomato_real_tab"
    """objeto de objects.yaml cuya transformación (COLMAP -> objeto) y aabb se usan"""
    voxel: float = 0.0005
    """m, lado del vóxel del visual hull"""
    spacing: float = 0.00025
    """m, distancia entre gaussianas sobre la superficie"""
    max_out: float = 0.08
    """fracción de las fotos que ven un vóxel en que puede caer fuera de la máscara (máscaras imperfectas)"""
    min_views: int = 20
    mask_erode_px: int = 6
    top_k: int = 5
    """fotos que se guardan por punto (las que lo ven más de frente y de más cerca); el color es su mediana por
    canal, que saca los brillos especulares (con una sola foto, la más frontal suele traer el brillo)"""
    stem_from_z: float = 0.062
    """m (marco del objeto): sobre esta altura se usan las gaussianas del splat de referencia (cáliz, pedúnculo y
    rama, muy delgados para el visual hull); bajo ella, el fruto texturizado"""


def cameras(src: Path):
    import pycolmap
    rec = pycolmap.Reconstruction(str(src / "sparse/0"))
    out = []
    for im in rec.images.values():
        mpath = src / "masks" / (Path(im.name).stem + ".png")
        if not mpath.exists() or (cv2.imread(str(mpath), 0) > 127).mean() < 0.005:
            continue                                  # sin máscara o vacía (5 de 232 fotos, el tomate fuera o mal segmentado)
        cam = rec.cameras[im.camera_id]
        fx, fy, cx, cy = cam.params[:4]
        P = im.cam_from_world().matrix()          # 3x4, mundo (COLMAP) -> cámara
        out.append(dict(name=im.name, K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), Rt=P,
                        w=cam.width, h=cam.height, mask=mpath))
    return out


def visual_hull(cams, T, aabb, args: Args, device):
    lo, hi = np.asarray(aabb[0]) - 0.005, np.asarray(aabb[1]) + 0.005
    axes = [torch.arange(l, h, args.voxel, device=device) for l, h in zip(lo, hi)]
    shape = [len(a) for a in axes]
    X = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    Tinv = torch.tensor(np.linalg.inv(T), dtype=torch.float32, device=device)
    Xc = X @ Tinv[:3, :3].T + Tinv[:3, 3]                        # vóxeles en coordenadas COLMAP
    n_in = torch.zeros(len(X), device=device)
    n_out = torch.zeros(len(X), device=device)
    for c in cams:
        m = torch.tensor(cv2.imread(str(c["mask"]), 0) > 127, device=device)
        Rt = torch.tensor(c["Rt"], dtype=torch.float32, device=device)
        K = torch.tensor(c["K"], dtype=torch.float32, device=device)
        pc = Xc @ Rt[:, :3].T + Rt[:, 3]
        uv = pc @ K.T
        u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
        ok = (pc[:, 2] > 0) & (u >= 0) & (u < c["w"] - 1) & (v >= 0) & (v < c["h"] - 1)
        inside = torch.zeros_like(ok)
        inside[ok] = m[v[ok].round().long(), u[ok].round().long()]
        n_in += (ok & inside).float()
        n_out += (ok & ~inside).float()
    seen = n_in + n_out
    occ = (seen >= args.min_views) & (n_out <= args.max_out * seen)
    print(f"visual hull: grilla {shape}, {int(occ.sum())} vóxeles ocupados", flush=True)
    return occ.reshape(shape).cpu().numpy(), lo


def hull_mesh(occ, lo, voxel):
    import trimesh
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    vol = gaussian_filter(occ.astype(np.float32), 0.8)
    verts, faces, _, _ = marching_cubes(vol, 0.5, spacing=(voxel,) * 3)
    mesh = trimesh.Trimesh(verts + lo, faces)
    parts = mesh.split(only_watertight=False)
    mesh = max(parts, key=lambda p: len(p.faces))
    trimesh.smoothing.filter_taubin(mesh, iterations=10)
    print(f"malla: {len(mesh.vertices)} vértices, área {mesh.area * 1e4:.1f} cm², {len(parts)} partes", flush=True)
    return mesh


def texture(mesh, cams, T, args: Args):
    import open3d as o3d
    import trimesh
    n = int(mesh.area / args.spacing ** 2)
    pts, fid = trimesh.sample.sample_surface_even(mesh, n, radius=args.spacing * 0.7)
    nrm = mesh.face_normals[fid]
    print(f"{len(pts)} puntos sobre la superficie", flush=True)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    Tinv = np.linalg.inv(T)
    pc_all = pts @ Tinv[:3, :3].T + Tinv[:3, 3]                 # puntos en COLMAP
    best = np.zeros((len(pts), args.top_k))
    cols = np.zeros((len(pts), args.top_k, 3))
    kernel = np.ones((2 * args.mask_erode_px + 1,) * 2, np.uint8)
    for i, c in enumerate(cams):
        R, t = c["Rt"][:, :3], c["Rt"][:, 3]
        center_c = -R.T @ t                                       # centro de la cámara en COLMAP
        center_o = T[:3, :3] @ center_c + T[:3, 3]               # ... y en el objeto
        d = center_o - pts
        dist = np.linalg.norm(d, axis=1)
        d /= dist[:, None]
        cosang = (nrm * d).sum(1)
        cand = cosang > 0.2
        if not cand.any():
            continue
        p = pc_all @ R.T + t
        uv = p @ c["K"].T
        u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
        cand &= (p[:, 2] > 0) & (u >= 1) & (u < c["w"] - 2) & (v >= 1) & (v < c["h"] - 2)
        m = cv2.erode((cv2.imread(str(c["mask"]), 0) > 127).astype(np.uint8), kernel)
        idx = np.flatnonzero(cand)
        idx = idx[m[v[idx].astype(int), u[idx].astype(int)] > 0]
        if len(idx) == 0:
            continue
        origin = pts[idx] + nrm[idx] * 2e-4
        rays = np.hstack([origin, d[idx]]).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        idx = idx[~(hit < dist[idx] - 1e-3)]                     # nada de la malla entre el punto y la cámara
        if len(idx) == 0:
            continue
        img = cv2.imread(str(args.source / "images" / c["name"]))[..., ::-1].astype(np.float32) / 255
        x0, y0 = np.floor(u[idx]).astype(int), np.floor(v[idx]).astype(int)
        fx, fy = (u[idx] - x0)[:, None], (v[idx] - y0)[:, None]
        col = ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x0 + 1]
               + (1 - fx) * fy * img[y0 + 1, x0] + fx * fy * img[y0 + 1, x0 + 1])   # bilineal
        score = cosang[idx] * c["K"][0, 0] / p[idx, 2]           # px por unidad de superficie, de frente
        # el peor de los top_k guardados se reemplaza si este es mejor
        worst = best[idx].argmin(1)
        better = score > best[idx, worst]
        j = idx[better]
        best[j, worst[better]] = score[better]
        cols[j, worst[better]] = col[better]
        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/{len(cams)} fotos", flush=True)
    seen = (best > 0).sum(1) >= min(3, args.top_k)
    c = np.where((best > 0)[..., None], cols, np.nan)
    rgb = np.nanmedian(c[seen], axis=1)
    print(f"con color: {seen.mean() * 100:.1f} % de los puntos", flush=True)
    return pts[seen], nrm[seen], rgb


def gaussians(pts, nrm, rgb, T, spacing, template):
    s = np.linalg.norm(T[:3, 0])                                  # escala COLMAP -> metros
    Tinv = np.linalg.inv(T)
    xyz = pts @ Tinv[:3, :3].T + Tinv[:3, 3]
    n = nrm @ (Tinv[:3, :3] * s).T                               # rotación pura
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    helper = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    a = np.cross(n, helper)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(n, a)
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(np.stack([a, b, n], -1)).as_quat()  # x y z w
    v = np.zeros(len(xyz), dtype=template.dtype)
    v["x"], v["y"], v["z"] = xyz.T
    for k in range(3):
        v[f"f_dc_{k}"] = (rgb[:, k] - 0.5) / SH_C0
    v["opacity"] = np.log(0.99 / 0.01)
    r = spacing / s * 0.75
    v["scale_0"], v["scale_1"], v["scale_2"] = np.log(r), np.log(r), np.log(r * 0.1)
    v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"] = q[:, 3], q[:, 0], q[:, 1], q[:, 2]
    return v


def main(args: Args):
    import trimesh
    cfg = yaml.safe_load(open(OBJECTS_CONFIG))[args.reference]
    T = np.array(cfg["transformation"]["matrix"])
    out = Path.home() / "data/output" / args.name
    out.mkdir(parents=True, exist_ok=True)
    cams = cameras(args.source)
    print(f"{len(cams)} fotos con máscara", flush=True)
    hull = out / "hull.ply"
    if hull.exists():
        mesh = trimesh.load(hull)
    else:
        occ, lo = visual_hull(cams, T, cfg["aabb"]["bounding_box"], args, "cuda" if torch.cuda.is_available() else "cpu")
        mesh = hull_mesh(occ, lo, args.voxel)
        mesh.export(hull)
    if mesh.volume < 0:
        mesh.invert()                                  # normales hacia afuera (marching cubes las deja hacia adentro)
    pts, nrm, rgb = texture(mesh, cams, T, args)
    template = read_ply(os.path.expanduser(cfg["ply_path"]))
    keep = pts[:, 2] < args.stem_from_z
    v = gaussians(pts[keep], nrm[keep], rgb[keep], T, args.spacing, template)
    xyz = np.stack([template["x"], template["y"], template["z"]], 1)
    stem = template[(xyz @ T[:3, :3].T + T[:3, 3])[:, 2] >= args.stem_from_z]
    print(f"fruto: {len(v)} gaussianas; cáliz, pedúnculo y rama del splat de referencia: {len(stem)}", flush=True)
    v = np.concatenate([v, stem])
    ply = out / "point_cloud/iteration_30000/point_cloud.ply"
    write_ply(str(ply), v)
    print(f"{ply}: {len(v)} gaussianas", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
