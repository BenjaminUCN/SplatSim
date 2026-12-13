"""Soportes para las AprilTag de la plataforma (scripts/xarm5/calib): sostienen la etiqueta de 50 mm a la altura de las
cámaras base, que miran horizontal desde z = 0.137 m (±21.5° de campo vertical) y no ven una etiqueta plana cerca.

Se calzan con un gancho en el borde delantero de la plataforma (PLATE_T = 2.39 mm de espesor): la etiqueta queda
EDGE_OFFSET mm detrás del borde (x ≈ −0.32 m), sin nada fuera de la plataforma salvo el gancho, y el soporte vuelve
al mismo lugar cada vez que se pone. Son para calibrar: se sacan durante los ensayos, porque tapan la parte baja de
las imágenes de las cámaras base (en la sim no existen).

Perfil (plano XY: x hacia el robot, y arriba; el borde de la plataforma en x = 0, su cara de arriba en y = 0):
  - gancho: un labio que baja por delante del borde y una pestaña que vuelve por debajo;
  - pie sobre la plataforma, hacia el robot (FOOT mm);
  - cara inclinada TILT_DEG hacia atrás de la vertical, con la normal hacia el robot y hacia arriba, y un rebaje de
    POCKET_DEPTH mm del tamaño de la etiqueta impresa con su borde blanco (62.5 mm);
  - dos nervios laterales (RIB mm) del pie a la cara, por debajo de ella: no cruzan la línea de vista.
Extruido WIDTH mm en z: ya queda de costado para imprimir, sin soportes.

    ~/.venvs/cad/bin/python hardware/tag_stands/tag_stand.py [--out ~/data/cad/tag_stands] [--heights 120]

Las alturas son las del centro de la etiqueta sobre la plataforma (mm). Escribe soporte_h<altura>.stl/.step.
"""
import argparse
import math
from pathlib import Path

from build123d import Box, Cylinder, Polygon, Pos, Rot, export_step, export_stl, extrude, offset

TAG_PRINTED = 62.5      # etiqueta de 50 mm + borde blanco de una celda (6.25 mm) por lado
FACE = 68.0             # lado de la cara
POCKET_DEPTH = 0.6
TILT_DEG = 30.0         # de la vertical: la normal sube 30° sobre la horizontal
T = 3.0                 # espesor de pie, cara, gancho y nervios
RIB = 8.0               # ancho de cada nervio lateral
PLATE_T = 2.39          # espesor de la plataforma en el borde delantero (usuario, 4-dic)
FIT = 0.35              # holgura del gancho
HOOK_TAB = 8.0          # pestaña bajo la plataforma
EDGE_OFFSET = 10.0      # centro de la cara detrás del borde (hacia el robot)
FOOT = 75.0             # pie hacia el robot, desde el borde
WIDTH = FACE
M3 = 3.4


def ext(poly, h):
    """extrude hacia +z sin importar el sentido en que quedó el polígono."""
    s = extrude(poly, h)
    return Pos(0, 0, -s.bounding_box().min.Z) * s


def stand(h_center: float):
    t = math.radians(TILT_DEG)
    u = (-math.sin(t), math.cos(t))          # a lo largo de la cara, hacia arriba (se inclina hacia las plantas)
    n = (math.cos(t), math.sin(t))           # normal de la cara (hacia el robot y arriba)
    c = (EDGE_OFFSET, h_center)
    c0 = (c[0] - FACE / 2 * u[0], c[1] - FACE / 2 * u[1])    # borde de abajo de la cara
    c1 = (c[0] + FACE / 2 * u[0], c[1] + FACE / 2 * u[1])    # borde de arriba
    if c0[1] < 3 * T:
        raise ValueError(f"altura {h_center} mm: la cara llega al pie")
    back = lambda p: (p[0] - T * n[0], p[1] - T * n[1])  # noqa: E731  detrás de la cara
    b0, b1 = back(c0), back(c1)
    slot = PLATE_T + FIT
    shapes = [
        Polygon((-T, T), (FOOT, T), (FOOT, 0), (-T, 0), align=None),                       # pie
        Polygon((-T, 0), (0, 0), (0, -slot), (-T, -slot), align=None),                     # labio delante del borde
        Polygon((-T, -slot), (HOOK_TAB, -slot), (HOOK_TAB, -slot - T), (-T, -slot - T), align=None),  # pestaña
    ]
    part = None
    for sh in shapes:
        piece = ext(sh, WIDTH)
        part = piece if part is None else part + piece
    part += ext(Polygon(c0, c1, b1, b0, align=None), WIDTH)                                # cara
    # nervios: del pie (hacia el robot y bajo el borde de la cara) hasta la cara, huecos
    rib = Polygon((0, T), (FOOT - 5, T), c0, b1, align=None)       # b1 -> (0, T): el tirante de atrás
    rib_solid = ext(rib, RIB) - ext(offset(rib, -T), RIB)
    part += rib_solid + Pos(0, 0, WIDTH - RIB) * rib_solid
    # rebaje para la etiqueta
    pocket = Box(POCKET_DEPTH * 2, TAG_PRINTED, TAG_PRINTED)
    part -= Pos(c[0], c[1], WIDTH / 2) * Rot(0, 0, TILT_DEG) * pocket
    # dos M3 en el pie, por si además se atornilla
    for z in (WIDTH / 4, 3 * WIDTH / 4):
        part -= Pos(FOOT - 8, T / 2, z) * Rot(90, 0, 0) * Cylinder(M3 / 2, T + 1)
    return part


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path.home() / "data" / "cad" / "tag_stands")
    ap.add_argument("--heights", type=float, nargs="+", default=[120.0])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for h in a.heights:
        part = stand(h)
        bb = part.bounding_box()
        name = f"soporte_h{h:.0f}"
        export_stl(part, str(a.out / f"{name}.stl"))                  # de costado: el perfil sobre la cama
        export_step(Rot(90, 0, 0) * part, str(a.out / f"{name}.step"))   # de pie, z arriba
        print(f"{name}: {bb.size.X:.0f} mm de fondo, {bb.size.Y:.0f} de alto, {bb.size.Z:.0f} de ancho; "
              f"{part.volume / 1000:.1f} cm³")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
