"""Dónde quedó de verdad el tomate real en cada ensayo, respecto del punto de la grilla.

En el robot real el tomate cuelga de un trípode con una varilla (una grúa), así que ponerlo exactamente en
el punto de la grilla en todas las cámaras toma mucho tiempo y en general queda solo cerca. Este script lo
mide en el primer cuadro de cada ensayo (el brazo está en home y no tapa nada):

1. Proyecta el punto de la grilla (meta.json apple_position) en cada cámara base grabada, con los
   intrínsecos y la pose de configs/xarm5_real.yaml, las mismas que usa el panel para dibujar la grilla.
2. Busca el tomate (rojo en HSV) en una región alrededor de esa proyección: la componente roja más grande
   y cercana. Da su centro (el del círculo mínimo que la encierra, menos sesgado si una hoja tapa una parte)
   y su radio en píxeles.
3. Offset en píxeles por cámara (du, dv) y en metros:
   - con dos cámaras: triangula el centro (el punto más cercano a los dos rayos); ray_gap_mm es la distancia
     entre los rayos (si es grande, la calibración o la detección fallan);
   - con una cámara: lateral_mm es el desplazamiento perpendicular al rayo, a la profundidad del punto de la
     grilla (no depende del tamaño). La profundidad sale del radio aparente del tomate, con el radio real
     medido en los ensayos triangulados (o --tomato_radius); es menos confiable, method = "size".
   wrist_rgb no se usa por defecto: desde home no ve la grilla.

Ojo: el error de la calibración de las cámaras base es de ~18 px (rpy reajustado el 1-dic al tomate en 9
ensayos reales), del mismo orden que los offsets: compara offsets entre ensayos más que su valor absoluto.

Salida: <corrida>/tomato_offset.csv por corrida y, con --out, todas juntas; --debug_dir guarda por ensayo una
imagen con la región, la proyección (magenta) y lo detectado (verde).

    python scripts/xarm5/trials/tomato_offset.py ~/data/policy_trials/*/261214_182338 \\
        --out ~/data/policy_trials/tomato_offset_261214.csv --debug_dir /tmp/tomato_offset
"""
import csv
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tyro
import yaml

from splatsim.robots.station.target_overlay import FixedProjector, WristProjector
from splatsim.robots.station.urdf_view import xarm5_urdf_joints
from splatsim.utils.data import frame_video
from splatsim.utils.trials.tomato_detect import detect

DEFAULT_RADIUS = 0.035      # m, si ningún ensayo tiene dos cámaras para medirlo


@dataclass
class Args:
    runs: tyro.conf.Positional[tuple[str, ...]]   # carpetas de corrida (con trials.csv)
    config: str = "configs/xarm5_real.yaml"
    cameras: tuple[str, ...] = ("base_left_rgb", "base_right_rgb")
    out: str | None = None                # CSV con todas las corridas
    debug_dir: str | None = None
    roi_scale: float = 4.0                # media región = roi_scale x radio proyectado del tomate
    roi_min_px: int = 70
    tomato_radius: float | None = None    # m; None = mediana de los ensayos triangulados
    # error de píxel supuesto por cámara (detección + calibración) para la incertidumbre por eje (sd_*_mm)
    pixel_sigma: float = 10.0


def first_frame(image_dir: Path, cam: str) -> np.ndarray | None:
    """Primer cuadro (RGB) de la cámara, de <cam>.mp4 empaquetado o del primer PNG."""
    video = image_dir / f"{cam}.mp4"
    if video.is_file():
        cap = cv2.VideoCapture(str(video))
        ok, f = cap.read()
        cap.release()
        return f[:, :, ::-1].copy() if ok else None
    pngs = frame_video.png_frames(image_dir).get(cam) if image_dir.is_dir() else None
    if not pngs:
        return None
    f = cv2.imread(str(image_dir / pngs[0][1]))
    return None if f is None else f[:, :, ::-1].copy()


def ray(proj, joints, u, v):
    """Origen y dirección (mundo) del rayo de la cámara por el píxel (u, v)."""
    T = proj.camera_pose(joints)
    d = T[:3, :3] @ np.array([(u - proj.cx) / proj.fx, (v - proj.cy) / proj.fy, 1.0])
    return T[:3, 3], d / np.linalg.norm(d)


def triangulate(rays) -> tuple[np.ndarray, float]:
    """Punto más cercano a los rayos (mínimos cuadrados) y la distancia máxima del punto a ellos."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    X = np.linalg.solve(A, b)
    gap = max(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - o)) for o, d in rays)
    return X, float(gap)


def projectors(cfg: dict, names) -> dict:
    out = {}
    for name in names:
        c = cfg["cameras"].get(name)
        if not c or "intrinsics" not in c:
            raise SystemExit(f"{name}: sin intrínsecos en la configuración")
        out[name] = (FixedProjector(c["pose"]["xyz"], c["pose"]["rpy"], c["intrinsics"]) if c.get("pose")
                     else WristProjector(cfg["urdf"], c["intrinsics"]))
    return out


def measure_episode(ep: Path, projs: dict, args: Args, debug: Path | None) -> dict:
    meta = json.loads((ep / "meta.json").read_text())
    p = np.asarray(meta["apple_position"], dtype=float)
    first = ep / "00001.pkl"
    q = pickle.load(open(first, "rb"))["joint_positions"] if first.is_file() else np.zeros(6)
    joints = xarm5_urdf_joints(q)
    row = {"pos_idx": meta.get("pos_idx"), "trial": meta.get("trial"), "episode": ep.name,
           "grid_x": p[0], "grid_y": p[1], "grid_z": p[2]}
    views, panels = {}, []
    for cam, proj in projs.items():
        img = first_frame(ep / "image_1", cam)
        if img is None:
            continue
        uv, z = proj.project(joints, [p])
        uv, z = uv[0], float(z[0])
        if z <= 0:
            continue
        r_proj = proj.fx * DEFAULT_RADIUS / z
        det = detect(img, uv, r_proj, args.roi_scale, args.roi_min_px)
        short = cam.replace("_rgb", "")
        row[f"{short}_u_grid"], row[f"{short}_v_grid"] = round(uv[0], 1), round(uv[1], 1)
        if det:
            row.update({f"{short}_du": round(det["u"] - uv[0], 1), f"{short}_dv": round(det["v"] - uv[1], 1),
                        f"{short}_r_px": round(det["r_px"], 1), f"{short}_fill": round(det["fill"], 2),
                        f"{short}_edge": int(det["edge"])})
            o, d = ray(proj, joints, det["u"], det["v"])
            views[cam] = {"ray": (o, d), "r_px": det["r_px"], "z_grid": z, "proj": proj, "det": det}
        if debug is not None:
            panels.append(draw(img, uv, r_proj, det, cam))
    row["views"] = len(views)
    row["_views"] = views
    row["_p"] = p
    if debug is not None and panels:
        cv2.imwrite(str(debug), np.hstack(panels)[:, :, ::-1])
    return row


def draw(img, uv, r_proj, det, cam):
    out = img.copy()
    c = (int(round(uv[0])), int(round(uv[1])))
    cv2.circle(out, c, max(4, int(r_proj)), (255, 0, 255), 2, cv2.LINE_AA)
    cv2.drawMarker(out, c, (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
    if det:
        x0, y0, x1, y1 = det["roi"]
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 0), 1)
        d = (int(round(det["u"])), int(round(det["v"])))
        cv2.circle(out, d, int(det["r_px"]), (0, 255, 0), 2, cv2.LINE_AA)
        cv2.line(out, c, d, (0, 255, 0), 2, cv2.LINE_AA)
        txt = f"{cam} du {det['u'] - uv[0]:+.0f} dv {det['v'] - uv[1]:+.0f} px"
    else:
        txt = f"{cam}: no tomato found"
    cv2.putText(out, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def triangulation_sd(views: dict, sigma: float) -> np.ndarray:
    """Desviación estándar (m) de x, y, z triangulados si cada u, v tiene error sigma px (Jacobiano numérico).
    Las cámaras base miran casi en la misma dirección: la profundidad (x) queda mucho peor que y, z."""
    base = [(v["proj"], v["det"]["u"], v["det"]["v"]) for v in views.values()]
    X0 = triangulate([ray(pr, {}, u, w) for pr, u, w in base])[0]
    J = []
    for i in range(len(base)):
        for k in range(2):
            moved = [(pr, u + (k == 0 and j == i), w + (k == 1 and j == i)) for j, (pr, u, w) in enumerate(base)]
            J.append(triangulate([ray(pr, {}, u, w) for pr, u, w in moved])[0] - X0)
    J = np.array(J).T                      # 3 x 2n, m por px
    return np.sqrt(np.diag(J @ J.T)) * sigma


def finish(row: dict, radius: float, sigma: float) -> dict:
    """Offset en metros: triangulado con dos cámaras, por tamaño con una."""
    views, p = row.pop("_views"), row.pop("_p")
    X, method = None, ""
    if len(views) >= 2:
        X, gap = triangulate([v["ray"] for v in views.values()])
        row["ray_gap_mm"] = round(gap * 1000, 1)
        if all(isinstance(v["proj"], FixedProjector) for v in views.values()):
            sd = triangulation_sd(views, sigma) * 1000
            row.update(sd_x_mm=round(sd[0], 1), sd_y_mm=round(sd[1], 1), sd_z_mm=round(sd[2], 1))
        method = "triangulated"
    elif len(views) == 1:
        v = next(iter(views.values()))
        o, d = v["ray"]
        proj = v["proj"]
        axis = proj.camera_pose({})[:3, 2] if isinstance(proj, FixedProjector) else None
        if axis is not None:
            cos = float(d @ axis)
            # lateral: el rayo cortado a la profundidad (z de cámara) del punto de la grilla
            lateral = o + d * (v["z_grid"] / cos) - p
            row["lateral_mm"] = round(float(np.linalg.norm(lateral)) * 1000, 1)
            X = o + d * (proj.fx * radius / v["r_px"] / cos)
            method = "size"
    if X is not None:
        off = X - p
        row.update(x=round(X[0], 4), y=round(X[1], 4), z=round(X[2], 4),
                   dx_mm=round(off[0] * 1000, 1), dy_mm=round(off[1] * 1000, 1), dz_mm=round(off[2] * 1000, 1),
                   offset_mm=round(float(np.linalg.norm(off)) * 1000, 1))
    row["method"] = method
    return row


def episodes(run: Path) -> list[Path]:
    """Los episodios de trials.csv (sin los descartados, que dejan carpeta pero no fila)."""
    with open(run / "trials.csv", newline="") as f:
        names = [os.path.basename(r["folder"].rstrip("/")) for r in csv.DictReader(f) if r.get("folder")]
    return [run / n for n in names if (run / n / "meta.json").is_file()]


def main(args: Args) -> None:
    cfg = yaml.safe_load(open(args.config))
    projs = projectors(cfg, args.cameras)
    debug = Path(os.path.expanduser(args.debug_dir)) if args.debug_dir else None
    if debug:
        debug.mkdir(parents=True, exist_ok=True)
    per_run = []
    for r in args.runs:
        run = Path(os.path.expanduser(r))
        if not (run / "trials.csv").is_file():
            print(f"[Offset] {run}: sin trials.csv, se salta")
            continue
        rows = []
        for ep in episodes(run):
            dbg = debug / f"{run.parent.name}_{run.name}_{ep.name}.jpg" if debug else None
            rows.append(measure_episode(ep, projs, args, dbg))
        per_run.append((run, rows))

    radius = args.tomato_radius
    if radius is None:   # radio real: el de los ensayos triangulados (r_px * profundidad / fx)
        rs = []
        for _, rows in per_run:
            for row in rows:
                vs = row["_views"]
                if len(vs) >= 2:
                    X, gap = triangulate([v["ray"] for v in vs.values()])
                    if gap < 0.03:
                        for v in vs.values():
                            T = v["proj"].camera_pose({})
                            zc = (np.linalg.inv(T)[:3, :3] @ X + np.linalg.inv(T)[:3, 3])[2]
                            if v["det"]["fill"] > 0.6 and not v["det"]["edge"]:
                                rs.append(v["r_px"] * zc / v["proj"].fx)
        radius = float(np.median(rs)) if rs else DEFAULT_RADIUS
        print(f"[Offset] radio del tomate: {radius * 1000:.1f} mm "
              f"({'mediana de ' + str(len(rs)) + ' vistas trianguladas' if rs else 'por defecto'})")

    everything = []
    for run, rows in per_run:
        rows = [finish(row, radius, args.pixel_sigma) for row in rows]
        for row in rows:
            row["run"] = f"{run.parent.name}/{run.name}"
        write(run / "tomato_offset.csv", rows)
        everything += rows
        print(f"[Offset] {run}: {len(rows)} ensayos, "
              f"{sum(r['method'] == 'triangulated' for r in rows)} triangulados, "
              f"{sum(r['method'] == 'size' for r in rows)} con una cámara, "
              f"{sum(not r['method'] for r in rows)} sin tomate")
    if args.out:
        write(Path(os.path.expanduser(args.out)), everything)
        print(f"[Offset] {args.out}")
    summary(everything)


def write(path: Path, rows: list[dict]) -> None:
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    first = ["run", "pos_idx", "trial", "episode", "method", "offset_mm", "dx_mm", "dy_mm", "dz_mm",
             "sd_x_mm", "sd_y_mm", "sd_z_mm", "lateral_mm", "ray_gap_mm", "views"]
    keys = [k for k in first if k in keys] + [k for k in keys if k not in first]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summary(rows: list[dict]) -> None:
    tri = [r for r in rows if r["method"] == "triangulated"]
    if tri:
        off = np.array([[r["dx_mm"], r["dy_mm"], r["dz_mm"]] for r in tri])
        print(f"[Offset] triangulados ({len(tri)}): offset mediana {np.median(np.linalg.norm(off, axis=1)):.0f} mm, "
              f"p90 {np.percentile(np.linalg.norm(off, axis=1), 90):.0f} mm; media dx dy dz "
              f"{off.mean(0).round(0)} mm; ray_gap mediana {np.median([r['ray_gap_mm'] for r in tri]):.0f} mm")
        sd = np.array([[r.get("sd_x_mm", np.nan), r.get("sd_y_mm", np.nan), r.get("sd_z_mm", np.nan)] for r in tri])
        print(f"[Offset] incertidumbre mediana x y z (con pixel_sigma px por cámara): {np.nanmedian(sd, 0).round(0)} mm")


if __name__ == "__main__":
    main(tyro.cli(Args))
