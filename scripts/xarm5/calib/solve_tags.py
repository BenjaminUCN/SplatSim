"""Ajuste de las capturas de capture_tags.py: ubica las etiquetas de la plataforma y las cámaras base en el marco de
la base del robot (el del sim: eje de J1, z = 0 en la cara de la plataforma) y mide el sesgo de la cámara de muñeca.

    python scripts/xarm5/calib/solve_tags.py <carpeta de capturas> [--scene xarm5_realscan_v1w100_m87] [--urdf ...]

Tres ajustes por mínimos cuadrados del error de reproyección de las esquinas (pérdida de Huber, 1 px):
  A  muñeca: las etiquetas de la plataforma vistas por wrist_rgb, con su pose de la cinemática y el URDF (fija).
  B  base:   las cámaras base y la pose de la etiqueta de la tijera en link_eef, con las vistas de esa etiqueta y la
             cinemática; las etiquetas de la plataforma, trianguladas por las cámaras base. No usa la muñeca.
  C  todo junto, con una corrección rígida de la cámara de muñeca libre: la pose de wrist_camera_link del URDF por
     dW. dW mide el sesgo de la calibración de la muñeca.
A y B son caminos independientes hasta las mismas etiquetas: su diferencia mide el sesgo de la muñeca (si coinciden
en pocos mm, la calibración de la muñeca es buena). C es el resultado final.

Escribe <carpeta>/solve.json (poses, desvíos estándar, residuos) y muestra:
  - error de reproyección por cámara y ajuste;
  - posición de cada etiqueta de la plataforma en A, B y C, y la diferencia A-B;
  - cámaras base (lente RGB, giro) en B y C, contra la escena (base_camera_poses), y el bloque para objects.yaml;
  - dW (mm, grados);
  - profundidad de las D435 en cada etiqueta contra la distancia ajustada (control sin poses).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.xarm5.calib.tag_geometry import K_of, detect, pnp, pose, project, tag_corners, vec  # noqa: E402

BASE_CAMS = ("base_left_rgb", "base_right_rgb")
WRIST = "wrist_rgb"
ARM_JOINTS = 5


# ------------------------------------------------------------------ cinemática
class FK:
    """Poses (4x4, marco de la base) de link_eef y wrist_camera_link (marco óptico OpenCV, como en el render)."""

    def __init__(self, urdf: str):
        import pybullet as p
        self.p = p
        self.c = p.connect(p.DIRECT)
        self.body = p.loadURDF(urdf, useFixedBase=True, physicsClientId=self.c)
        n = p.getNumJoints(self.body, physicsClientId=self.c)
        info = [p.getJointInfo(self.body, i, physicsClientId=self.c) for i in range(n)]
        self.movable = [i for i, j in enumerate(info) if j[2] != p.JOINT_FIXED]
        names = {j[12].decode(): i for i, j in enumerate(info)}
        self.eef, self.wrist = names["link_eef"], names["wrist_camera_link"]

    def __call__(self, q):
        p = self.p
        for i, v in zip(self.movable, list(q[:ARM_JOINTS]) + [0.0] * (len(self.movable) - ARM_JOINTS)):
            p.resetJointState(self.body, i, float(v), physicsClientId=self.c)
        out = []
        for link in (self.eef, self.wrist):
            s = p.getLinkState(self.body, link, computeForwardKinematics=True, physicsClientId=self.c)
            T = np.eye(4); T[:3, :3] = np.reshape(p.getMatrixFromQuaternion(s[5]), (3, 3)); T[:3, 3] = s[4]
            out.append(T)
        return out   # T_W_eef, T_W_wrist


# ------------------------------------------------------------------ datos
def load_captures(folder: Path, fk: FK, cams=(WRIST, *BASE_CAMS)):
    """Lista de capturas: {"T_eef", "T_wrist", "det": {cámara: {id: esquinas}}, "depth": {cámara: ruta}}."""
    caps = []
    for d in sorted(p for p in folder.iterdir() if (p / "joints.json").exists()):
        q = json.loads((d / "joints.json").read_text())["joints"]
        T_eef, T_wrist = fk(q)
        det, depth = {}, {}
        for c in cams:
            img = d / f"{c}.png"
            if img.exists():
                det[c] = detect(cv2.cvtColor(cv2.imread(str(img)), cv2.COLOR_BGR2RGB))
                if (d / f"{c}_depth.npy").exists():
                    depth[c] = d / f"{c}_depth.npy"
        caps.append({"name": d.name, "T_eef": T_eef, "T_wrist": T_wrist, "det": det, "depth": depth})
    return caps


def observations(caps, tags, cams):
    """(captura, cámara, id, esquinas) de las etiquetas conocidas vistas por cams."""
    known = set(tags["platform"]["ids"]) | set(tags["tool"]["ids"])
    return [(k, c, i, uv) for k, cap in enumerate(caps) for c in cams for i, uv in cap["det"].get(c, {}).items()
            if i in known]


# ------------------------------------------------------------------ ajuste
class Problem:
    """Incógnitas (6 por pose, rotvec + traslación): etiquetas de la plataforma (T_W_tag), cámaras base (T_W_cam),
    etiqueta de la tijera (T_eef_tag) y la corrección de la muñeca dW. Las que no están en `free` quedan fijas."""

    def __init__(self, caps, obs, tags, K, init: dict, free: list[str]):
        self.caps, self.obs, self.K, self.free = caps, obs, K, free
        self.size = {i: tags["platform"]["size_mm"] / 1000 for i in tags["platform"]["ids"]}
        self.size.update({i: tags["tool"]["size_mm"] / 1000 for i in tags["tool"]["ids"]})
        self.tool_ids = set(tags["tool"]["ids"])
        self.values = dict(init)
        self.x0 = np.concatenate([vec(self.values[k]) for k in free]) if free else np.zeros(0)

    def poses(self, x):
        v = dict(self.values)
        for j, k in enumerate(self.free):
            v[k] = pose(x[6 * j:6 * j + 3], x[6 * j + 3:6 * j + 6])
        return v

    def T_cam_world(self, v, k, c):
        T = self.caps[k]["T_wrist"] @ v.get("dW", np.eye(4)) if c == WRIST else v[c]
        return np.linalg.inv(T)

    def T_world_tag(self, v, k, i):
        return self.caps[k]["T_eef"] @ v[f"tool{i}"] if i in self.tool_ids else v[f"tag{i}"]

    def residuals(self, x):
        v = self.poses(x)
        r = []
        for k, c, i, uv in self.obs:
            T = self.T_cam_world(v, k, c) @ self.T_world_tag(v, k, i)
            r.append((project(self.K[c], T, tag_corners(self.size[i])) - uv).ravel())
        return np.concatenate(r)

    def solve(self):
        if not self.free:
            return self.values, {}
        res = least_squares(self.residuals, self.x0, loss="huber", f_scale=1.0, x_scale="jac", max_nfev=2000)
        J, r = res.jac, res.fun
        dof = max(len(r) - len(res.x), 1)
        try:
            cov = np.linalg.pinv(J.T @ J) * (r @ r) / dof
        except np.linalg.LinAlgError:
            cov = np.full((len(res.x),) * 2, np.nan)
        sd = {k: np.sqrt(np.clip(np.diag(cov)[6 * j:6 * j + 6], 0, None)) for j, k in enumerate(self.free)}
        return self.poses(res.x), sd

    def rms(self, v):
        """Error de reproyección RMS (px) por cámara."""
        x = np.concatenate([vec(v[k]) for k in self.free]) if self.free else np.zeros(0)
        r = self.residuals(x).reshape(-1, 8)
        out = {}
        for c in sorted({o[1] for o in self.obs}):
            m = np.array([o[1] == c for o in self.obs])
            out[c] = float(np.sqrt((r[m] ** 2).mean())) if m.any() else float("nan")
        return out


def init_platform_tags(caps, obs, tags, K, cams_world):
    """Pose inicial de cada etiqueta de la plataforma: la mediana de las PnP de las cámaras con pose conocida."""
    size = tags["platform"]["size_mm"] / 1000
    est = {}
    for k, c, i, uv in obs:
        if i not in tags["platform"]["ids"]:
            continue
        T_W_cam = caps[k]["T_wrist"] if c == WRIST else cams_world.get(c)
        if T_W_cam is not None:
            est.setdefault(i, []).append(T_W_cam @ pnp(K[c], uv, size))
    out = {}
    for i, Ts in est.items():
        T = Ts[int(np.argmin([np.linalg.norm(T[:3, 3] - np.median([U[:3, 3] for U in Ts], 0)) for T in Ts]))]
        out[f"tag{i}"] = T
    return out


def init_tool(caps, obs, tags, K, cams_world):
    size = tags["tool"]["size_mm"] / 1000
    out = {}
    for k, c, i, uv in obs:
        if i in tags["tool"]["ids"] and c in cams_world and f"tool{i}" not in out:
            out[f"tool{i}"] = np.linalg.inv(caps[k]["T_eef"]) @ cams_world[c] @ pnp(K[c], uv, size)
    return out


def scene_base_cams(scene: str) -> dict:
    cfg = yaml.safe_load(open(REPO / "configs/object_configs/objects.yaml"))[scene]
    out = {}
    for c, p in (cfg.get("base_camera_poses") or {}).items():
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("xyz", p["rpy"]).as_matrix()   # = rpy_matrix de cameras.py
        T[:3, 3] = p["xyz"]
        out[c] = T
    return out


def run(caps, tags, K, scene_cams: dict):
    """Los tres ajustes. Devuelve {nombre: (poses, sd, rms, n_obs)}."""
    out = {}
    tool_keys = [f"tool{i}" for i in tags["tool"]["ids"]]

    obs_a = [o for o in observations(caps, tags, (WRIST,)) if o[2] in tags["platform"]["ids"]]
    init_a = init_platform_tags(caps, obs_a, tags, K, {})
    pa = Problem(caps, obs_a, tags, K, init_a, sorted(init_a))
    va, sda = pa.solve()
    out["A"] = (va, sda, pa.rms(va), len(obs_a))

    obs_b = observations(caps, tags, BASE_CAMS)
    cams0 = {c: scene_cams[c] for c in BASE_CAMS if c in scene_cams}
    tool0 = init_tool(caps, obs_b, tags, K, cams0)
    tool_b = [k for k in tool_keys if k in tool0]
    obs_tool = [o for o in obs_b if f"tool{o[2]}" in tool_b]
    pb1 = Problem(caps, obs_tool, tags, K, {**cams0, **tool0}, [*cams0, *tool_b])   # cámaras con la tijera
    vb1, _ = pb1.solve()
    cams_b = {c: vb1[c] for c in cams0}
    tags_b = init_platform_tags(caps, obs_b, tags, K, cams_b)
    obs_b = [o for o in obs_b if f"tool{o[2]}" in tool_b or f"tag{o[2]}" in tags_b]
    pb = Problem(caps, obs_b, tags, K, {**vb1, **tags_b}, [*cams0, *tool_b, *sorted(tags_b)])
    vb, sdb = pb.solve()
    out["B"] = (vb, sdb, pb.rms(vb), len(obs_b))

    obs_c = observations(caps, tags, (WRIST, *BASE_CAMS))
    init_c = {**vb, **{k: v for k, v in va.items() if k not in vb}, "dW": np.eye(4)}
    free_c = [k for k in init_c if k.startswith(("tag", "tool")) or k in cams0] + ["dW"]
    obs_c = [o for o in obs_c if (f"tool{o[2]}" if o[2] in tags["tool"]["ids"] else f"tag{o[2]}") in init_c]
    pc = Problem(caps, obs_c, tags, K, init_c, free_c)
    vc, sdc = pc.solve()
    out["C"] = (vc, sdc, pc.rms(vc), len(obs_c))
    return out


# ------------------------------------------------------------------ informe


def deg(T):
    return np.degrees(Rotation.from_matrix(T[:3, :3]).as_rotvec())


def depth_check(caps, tags, K, v):
    """Profundidad cruda de las D435 en cada etiqueta contra la distancia ajustada (con las poses de v).

    El camera node manda el cuadro de profundidad sin alinear al color: la etiqueta (ajustada, en el marco del color)
    se lleva al marco de la profundidad con su transformación de tags.yaml, se proyecta con sus intrínsecos, y se
    compara la mediana de la profundidad dentro de esa área con la z del centro de la etiqueta en ese marco."""
    rows = []
    for c in BASE_CAMS:
        dc = (tags.get("depth") or {}).get(c)
        if dc is None or c not in v:
            continue
        Kd = K_of(dc["intrinsics"])
        R = np.reshape(dc["rotation"], (3, 3)).T          # librealsense: orden de columnas
        T_depth_color = np.eye(4); T_depth_color[:3, :3] = R.T; T_depth_color[:3, 3] = -R.T @ dc["translation_m"]
        for cap in caps:
            if c not in cap["depth"]:
                continue
            D = np.load(cap["depth"][c]).astype(float)
            D = D * dc["scale_m"] if D.max() > 50 else D      # uint16 en mm, o ya en m
            for i in cap["det"].get(c, {}):
                key = f"tool{i}" if i in tags["tool"]["ids"] else f"tag{i}"
                if key not in v:
                    continue
                Tw = cap["T_eef"] @ v[key] if key.startswith("tool") else v[key]
                size = (tags["tool"] if key.startswith("tool") else tags["platform"])["size_mm"] / 1000
                T = T_depth_color @ np.linalg.inv(v[c]) @ Tw
                uv = project(Kd, T, tag_corners(size * 0.8))   # 80 %: lejos del borde de la etiqueta
                m = np.zeros(D.shape[:2], np.uint8)
                cv2.fillConvexPoly(m, np.round(uv).astype(np.int32), 1)
                vals = D[m.astype(bool)]
                vals = vals[(vals > 0.05) & np.isfinite(vals)]
                if len(vals) > 20:
                    rows.append((cap["name"], c, i, float(np.median(vals)), float(T[2, 3])))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("captures", type=Path)
    ap.add_argument("--scene", default="xarm5_realscan_v1w100_m87",
                    help="escena de objects.yaml: URDF (si no se da --urdf) y poses de las cámaras base de partida")
    ap.add_argument("--urdf", default=None)
    a = ap.parse_args()

    tags = yaml.safe_load(open(REPO / "scripts/xarm5/calib/tags.yaml"))
    K = {c: K_of(v) for c, v in tags["intrinsics"].items()}
    scene = yaml.safe_load(open(REPO / "configs/object_configs/objects.yaml"))[a.scene]
    urdf = str(Path(a.urdf or scene["urdf_path"][0]).expanduser())
    caps = load_captures(a.captures, FK(urdf))
    scene_cams = scene_base_cams(a.scene)
    print(f"{len(caps)} capturas, URDF {urdf}")
    for c in (WRIST, *BASE_CAMS):
        seen = {}
        for cap in caps:
            for i in cap["det"].get(c, {}):
                seen[i] = seen.get(i, 0) + 1
        print(f"  {c}: {dict(sorted(seen.items())) or '-'}")

    res = run(caps, tags, K, scene_cams)
    print("\nreproyección RMS (px):")
    for n, (_, _, rms, nobs) in res.items():
        print(f"  {n} ({nobs} vistas): " + ", ".join(f"{c} {e:.2f}" for c, e in rms.items()))

    print("\netiquetas de la plataforma (mm, marco de la base) y diferencia A-B:")
    ids = sorted({int(k[3:]) for v, *_ in res.values() for k in v if k.startswith("tag")})
    for i in ids:
        k = f"tag{i}"
        cols = []
        for n in "ABC":
            v, sd = res[n][0], res[n][1]
            if k in v:
                s = sd.get(k, np.zeros(6))[3:] * 1000
                cols.append(f"{n} {np.round(v[k][:3, 3] * 1000, 1)} ±{np.round(np.linalg.norm(s), 1)}")
        dab = (np.linalg.norm(res["A"][0][k][:3, 3] - res["B"][0][k][:3, 3]) * 1000
               if k in res["A"][0] and k in res["B"][0] else np.nan)
        print(f"  id {i}: " + " | ".join(cols) + f" | A-B {dab:.1f} mm")

    print("\ncámaras base (lente RGB, m; giro en grados respecto de la escena):")
    block = {}
    for c in BASE_CAMS:
        for n in "BC":
            v, sd = res[n][0], res[n][1]
            if c not in v:
                continue
            d = (v[c][:3, 3] - scene_cams[c][:3, 3]) * 1000 if c in scene_cams else np.full(3, np.nan)
            rot = (np.degrees(np.linalg.norm(Rotation.from_matrix(scene_cams[c][:3, :3].T @ v[c][:3, :3])
                                             .as_rotvec())) if c in scene_cams else np.nan)
            s = np.linalg.norm(sd.get(c, np.zeros(6))[3:]) * 1000
            print(f"  {c} {n}: {np.round(v[c][:3, 3], 4)} ±{s:.1f} mm; vs escena {np.round(d, 1)} mm, {rot:.2f}°")
        if c in res["C"][0]:
            T = res["C"][0][c]
            block[c] = {"xyz": np.round(T[:3, 3], 4).tolist(),
                        "rpy": np.round(Rotation.from_matrix(T[:3, :3]).as_euler("xyz"), 4).tolist()}
    if "dW" in res["C"][0]:
        dW = res["C"][0]["dW"]
        print(f"\ncorrección de la muñeca dW (C): {np.round(dW[:3, 3] * 1000, 1)} mm, {np.round(deg(dW), 2)}° "
              f"(rotvec, marco óptico)")
    print("\nbase_camera_poses para objects.yaml (C):")
    for c, p in block.items():
        print(f"    {c}: {{xyz: {p['xyz']}, rpy: {p['rpy']}}}")

    rows = depth_check(caps, tags, K, res["C"][0])
    if rows:
        e = np.array([r[3] - r[4] for r in rows]) * 1000
        print(f"\nprofundidad cruda D435 - ajuste C (solo cámaras con depth en tags.yaml): mediana {np.median(e):.1f} mm, |e| p90 {np.percentile(abs(e), 90):.1f} mm "
              f"({len(rows)} vistas)")

    out = {n: {"poses": {k: T.tolist() for k, T in v.items()}, "sd": {k: s.tolist() for k, s in sd.items()},
               "rms_px": rms, "n_obs": nobs} for n, (v, sd, rms, nobs) in res.items()}
    out["base_camera_poses"] = block
    (a.captures / "solve.json").write_text(json.dumps(out, indent=1))
    print(f"\n-> {a.captures / 'solve.json'}")


if __name__ == "__main__":
    main()
