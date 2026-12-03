"""Soportes de las cámaras base_left_rgb y base_right_rgb sobre la plataforma negra del xArm5.

Por qué: el modelo de 3 cámaras (A4-RS, escena xarm5_realscan_v1w100) ve con base_left_rgb, base_right_rgb y
wrist_rgb. En la escena (base_camera_poses en objects.yaml), las cámaras base tienen la lente RGB en
x = -180 mm, y = -/+190 mm, z = 142 mm (base del brazo en el origen, superficie de la plataforma en z = 0); miran
hacia -x (hacia las plantas), horizontales, giradas TOE_IN_DEG hacia el centro.

Cada lado son dos piezas planas y livianas, para imprimir rápido:
  - placa base (BASE_T mm: los agujeros, un brazo y el pie del zócalo), atornillada desde arriba a los dos M3 de la esquina delantera de la plataforma, con un
    zócalo bajo, girado como la cámara;
  - poste: una placa vertical de POST_T mm que se imprime acostada. Encaja en el zócalo, se fija con un M3 que lo
    atraviesa, y la cámara se atornilla arriba por la espalda con sus dos M3, como la D415 de la muñeca.

D435 / D435i (carcasa 90 x 25 x 25 mm): la lente RGB está RGB_SIDE mm a la izquierda (en la imagen) del centro de la
carcasa y RGB_BEHIND_GLASS mm detrás del vidrio (hand_held: -32.45 mm y 4.3 mm). Se supone que los dos M3 de la
espalda están a CAM_HOLES mm, centrados en la carcasa y a media altura, como en la D415. **Hay que confirmarlo
con un calibre.**

Agujeros de la plataforma (usuario, 26-nov): A a 70 mm del borde izquierdo y 33.5 mm del delantero; B a 38 mm del
izquierdo y a 45 mm de A (65.1 mm del delantero). Los de la derecha son el espejo "con algunos milímetros de diferencia": hay que medirlos y
corregir PLATFORM_HOLES["right"]. Según el escaneo, el borde delantero está en x = -330 mm y los laterales en
y = -/+288 mm (±5 mm).

Montaje (cada lado):
  1. La placa base sobre la plataforma, con dos M3 desde arriba a los agujeros.
  2. El poste en el zócalo, con la cara rebajada hacia atrás, y un M3 x 16–20 con tuerca que atraviesa el zócalo y el
     poste.
  3. La cámara contra el poste, con el vidrio hacia las plantas, y dos M3 x 6 desde atrás (las cabezas quedan en
     los rebajes).
  Después se ajusta la pose real con capturas, como en la muñeca.

    ~/.venvs/cad/bin/python hardware/base_camera_mount/base_camera_mount.py [--out ~/data/cad/base_camera_mount]

Escribe {placa_base,poste}_{left,right}.stl (orientados para imprimir, sin soportes), .step y una vista previa .png.
"""

import argparse
import math
from pathlib import Path

import numpy as np
from build123d import Align, Box, Cylinder, Polygon, Pos, Rot, export_step, export_stl, extrude

# ---------------------------------------------------------------- pose de la escena (mm, ejes del mundo)
RGB_X, RGB_Y, RGB_Z = -180.0, 190.0, 142.0  # lente RGB de base_right_rgb; base_left_rgb en -RGB_Y
TOE_IN_DEG = 14.3  # giro hacia el centro (rpy yaw -4.958 / -4.458 contra -4.708)

# ---------------------------------------------------------------- plataforma
PLATFORM_FRONT_X, PLATFORM_SIDE_Y = -330.0, 288.0
# (al borde lateral, al borde delantero) de cada agujero, en mm, hacia adentro
# A a 70 mm del borde lateral y 33.5 del delantero; B a 38 del lateral y a 45 mm de A (left_base_holes.FCStd), o sea a
# 33.5 + sqrt(45² - 32²) = 65.14 del delantero (usuario, 26-nov).
_B_FRONT = 33.5 + math.sqrt(45.0 ** 2 - 32.0 ** 2)
PLATFORM_HOLES = {"left": [(70.0, 33.5), (38.0, _B_FRONT)], "right": [(70.0, 33.5), (38.0, _B_FRONT)]}

# ---------------------------------------------------------------- D435 / D435i
CAM_LEN, CAM_DEPTH, CAM_H = 90.0, 25.0, 25.0
RGB_SIDE, RGB_BEHIND_GLASS = 32.45, 4.3
CAM_HOLES = 45.0  # M3 de la espalda (supuesto: como la D415)

# ---------------------------------------------------------------- piezas
BASE_T = 3.5
BAR_W = 18.0  # brazo de la placa base, de los agujeros al zócalo
FOOT_D = 36.0  # pie del zócalo a lo largo del eje óptico, para que el poste no cabecee
POST_T, POST_W = 5.0, 56.0
POST_ABOVE = 9.0  # poste por encima de los M3 de la cámara
BOSS_H, BOSS_WALL, FIT = 12.0, 3.0, 0.3  # zócalo: alto, pared, holgura de la ranura
HOLE_MARGIN = 7.0
WINDOW_RIM = 10.0  # largueros del poste
M3, M3_HEAD, M3_HEAD_H = 3.4, 6.2, 3.2
BED = 180.0


def camera(side: str) -> dict:
    """Ejes de la cámara en el mundo (a = eje óptico, xr = derecha de la imagen) y el centro de su espalda."""
    s = 1.0 if side == "right" else -1.0
    yaw = math.radians(180.0 + s * TOE_IN_DEG)  # las dos miran hacia -x, giradas hacia el centro
    a = np.array([math.cos(yaw), math.sin(yaw)])
    xr = np.array([a[1], -a[0]])  # mirando hacia -x, la derecha de la imagen es +y
    rgb = np.array([RGB_X, s * RGB_Y])
    back = rgb + RGB_SIDE * xr - (CAM_DEPTH - RGB_BEHIND_GLASS) * a  # centro de la espalda, a la altura de la RGB
    return {"s": s, "yaw": yaw, "a": a, "xr": xr, "rgb": rgb, "back": back}


def platform_holes(side: str) -> list[np.ndarray]:
    s = 1.0 if side == "right" else -1.0
    return [np.array([PLATFORM_FRONT_X + d_front, s * (PLATFORM_SIDE_Y - d_side)])
            for d_side, d_front in PLATFORM_HOLES[side]]


def hull(points: np.ndarray) -> np.ndarray:
    """Cápsula convexa 2D (cadena monótona), en sentido antihorario."""
    pts = sorted(map(tuple, points))

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(list(reversed(pts)))
    return np.array(lower[:-1] + upper[:-1])


def base_plate(side: str):
    cam = camera(side)
    a, xr = cam["a"], cam["xr"]
    post_c = cam["back"] - POST_T / 2 * a  # centro del poste en planta
    rot = math.degrees(math.atan2(xr[1], xr[0]))  # x local = a lo largo de la carcasa
    bw, bd = POST_W + 2 * (BOSS_WALL + FIT), POST_T + 2 * (BOSS_WALL + FIT)
    holes = platform_holes(side)

    def circle(c, r):
        return [c + r * np.array([math.cos(t), math.sin(t)]) for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)]

    # placa base en tres partes, en vez de toda la envolvente: los agujeros, un brazo hasta el zócalo y el pie del zócalo
    mid = sum(holes) / len(holes)
    outlines = [hull(np.array([q for h in holes for q in circle(h, HOLE_MARGIN)])),
                hull(np.array(circle(mid, BAR_W / 2) + circle(post_c, BAR_W / 2))),
                hull(np.array([post_c + u * (bw / 2 + 1) * xr + v * FOOT_D / 2 * a for u in (-1, 1) for v in (-1, 1)]))]
    origin = np.vstack(outlines).mean(0)  # se imprime cerca del origen
    plate = None
    for outline in outlines:
        piece = extrude(Polygon(*[tuple(p - origin) for p in outline], align=None), BASE_T)
        plate = piece if plate is None else plate + piece
    for h in holes:
        plate -= Pos(*(h - origin), 0) * Cylinder(M3 / 2, BASE_T, align=(Align.CENTER, Align.CENTER, Align.MIN))
    boss = Box(bw, bd, BOSS_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    boss -= Box(POST_W + 2 * FIT, POST_T + 2 * FIT, BOSS_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    boss -= Pos(0, 0, BOSS_H / 2) * Rot(90, 0, 0) * Cylinder(M3 / 2, bd)  # M3 que atraviesa el zócalo y el poste
    plate += Pos(*(post_c - origin), BASE_T) * Rot(0, 0, rot) * boss
    return plate, {"holes": holes, "outlines": outlines, "post_c": post_c, "rot": rot}


def post(side: str):
    """Poste acostado para imprimir: x a lo largo de la carcasa, y = altura desde la cara de arriba de la placa base."""
    height = RGB_Z + POST_ABOVE - BASE_T
    p = Box(POST_W, height, POST_T, align=(Align.CENTER, Align.MIN, Align.MIN))
    y_cam = RGB_Z - BASE_T
    for x in (-CAM_HOLES / 2, CAM_HOLES / 2):  # M3 a la cámara; cabeza rebajada en la cara de atrás (z = 0)
        p -= Pos(x, y_cam, 0) * Cylinder(M3 / 2, POST_T, align=(Align.CENTER, Align.CENTER, Align.MIN))
        p -= Pos(x, y_cam, 0) * Cylinder(M3_HEAD / 2, M3_HEAD_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p -= Pos(0, BOSS_H / 2, 0) * Cylinder(M3 / 2, POST_T, align=(Align.CENTER, Align.CENTER, Align.MIN))  # al zócalo
    # ventana para alivianar (menos material y tiempo); quedan largueros de WINDOW_RIM a los lados
    p -= Pos(0, BOSS_H + 6, 0) * Box(POST_W - 2 * WINDOW_RIM, y_cam - BOSS_H - 6 - 14, POST_T,
                                     align=(Align.CENTER, Align.MIN, Align.MIN))
    # muesca en el canto del lado de la RGB (izquierda de la imagen), para no montar la cámara al revés
    p -= Pos(-POST_W / 2, height - 8, 0) * Rot(0, 0, 45) * Box(4.2, 4.2, POST_T,
                                                               align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p, {"height": height}


def preview(infos: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon as Poly, Rectangle

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.add_patch(Rectangle((PLATFORM_FRONT_X, -PLATFORM_SIDE_Y), 340 - PLATFORM_FRONT_X, 2 * PLATFORM_SIDE_Y,
                           fc="0.25", alpha=0.25, label="plataforma (escaneo)"))
    ax.add_patch(Circle((0, 0), 63, fc="w", ec="k", label="base del brazo"))
    for side, info in infos.items():
        cam = camera(side)
        a, xr, rgb, back = cam["a"], cam["xr"], cam["rgb"], cam["back"]
        for outline in info["outlines"]:
            ax.add_patch(Poly(outline, fc="#9db8d6", ec="#2f5d8a", alpha=0.8))
        front = back + CAM_DEPTH * a
        ax.add_patch(Poly([back - CAM_LEN / 2 * xr, back + CAM_LEN / 2 * xr, front + CAM_LEN / 2 * xr,
                           front - CAM_LEN / 2 * xr], fc="none", ec="k", ls="--"))
        ax.add_patch(Poly([back - POST_W / 2 * xr, back + POST_W / 2 * xr, back + POST_W / 2 * xr - POST_T * a,
                           back - POST_W / 2 * xr - POST_T * a], fc="#2f5d8a", ec="#2f5d8a"))
        for h in info["holes"]:
            ax.add_patch(Circle(h, 4, fc="y", ec="k"))
        ax.plot(*rgb, "ro")
        ax.annotate("", rgb + 120 * a, rgb, arrowprops=dict(arrowstyle="->", color="r"))
        ax.text(back[0] + 15, back[1], f"base_{side}_rgb", fontsize=7)
    ax.set_xlim(-380, 380)
    ax.set_ylim(-320, 320)
    ax.set_aspect("equal")
    ax.set_xlabel("x del mundo (mm; las plantas en -x)")
    ax.set_ylabel("y del mundo (mm)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Soportes de las cámaras base — vista desde arriba (poste en azul oscuro)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path.home() / "data" / "cad" / "base_camera_mount")
    args = parser.parse_args()
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("soporte_*"):  # versión anterior (columna con trípode)
        old.unlink()
    infos = {}
    for side in ("left", "right"):
        cam = camera(side)
        margin = PLATFORM_SIDE_Y - max(abs((cam["back"] + e * CAM_LEN / 2 * cam["xr"] + d * cam["a"])[1])
                                       for e in (-1, 1) for d in (0, CAM_DEPTH))
        assert margin > 5, f"{side}: la carcasa queda a {margin:.1f} mm del borde"
        for name, (part, info) in (("placa_base", base_plate(side)), ("poste", post(side))):
            bb = part.bounding_box()
            assert max(bb.size.X, bb.size.Y) <= BED and bb.size.Z <= BED, (name, side, bb.size)
            export_stl(part, str(out / f"{name}_{side}.stl"))
            export_step(part, str(out / f"{name}_{side}.step"))
            print(f"{name}_{side}: {bb.size.X:.0f} x {bb.size.Y:.0f} x {bb.size.Z:.0f} mm, {part.volume / 1000:.1f} cm3")
            if name == "placa_base":
                infos[side] = info
        print(f"  base_{side}_rgb: espalda de la cámara en ({cam['back'][0]:.1f}, {cam['back'][1]:.1f}), "
              f"agujeros {[tuple(np.round(h)) for h in infos[side]['holes']]}, carcasa a {margin:.0f} mm del borde")
    preview(infos, out / "soportes_vista.png")


if __name__ == "__main__":
    main()
