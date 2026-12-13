"""Grúa para trípode: sostiene en horizontal una varilla hexagonal (9.4–9.7 mm entre caras) sobre el tornillo.

Dos piezas, unidas con 4 M3 x 12 y tuercas:
  - union_tripode: bloque plano con la tuerca del tornillo del trípode, que se deja caer desde arriba. El piso de
    FLOOR mm bajo la tuerca queda apretado entre ella y el trípode. El alojamiento (11.3 mm entre caras) sirve para
    la tuerca de 1/4"-20 (11.1 mm) y también retiene una M6 (10 mm, 11.5 mm entre vértices).
  - porta_varilla: manga horizontal de SLEEVE_L mm con agujero hexagonal y dos M3 de apriete desde arriba (tuerca
    metida por el costado), que empujan la varilla contra la cara de abajo y quitan el juego.

    ~/.venvs/cad/bin/python hardware/hex_crane/hex_crane.py [--out ~/data/cad/hex_crane]
"""
import argparse
import math
from pathlib import Path

from build123d import Align, Box, Cylinder, Pos, RegularPolygon, Rot, export_step, export_stl, extrude

HEX_FLATS = 10.0                       # agujero de la varilla, entre caras (como punta_pedestal_hex)
SLEEVE_L, SLEEVE_W = 120, 18
FLOOR_ROD, WALL_TOP = 5.0, 3.0         # bajo la varilla (incluye el ala) y sobre ella
BOSS_TOP, BOSS_L = 7.0, 16             # en las bocas la pared de arriba engorda para la tuerca de apriete
FLANGE_T = 4.0
PLATE_L, PLATE_W, BASE_H = 80, 38, 9
BOLTS = [(x, y) for x in (-31, 31) for y in (-14, 14)]
M3, M3_NUT_FLATS, M3_NUT_T = 3.4, 5.7, 2.7     # holguras incluidas
TRI_HOLE, TRI_NUT_FLATS, FLOOR = 6.8, 11.3, 1.5
M3_POCKET = 3.0                        # tuercas de unión, hundidas en la cara de abajo
SET_X = SLEEVE_L / 2 - 9               # tornillos de apriete, cerca de cada boca


def cyl(d, z0, z1, x=0, y=0):
    return Pos(x, y, z0) * Cylinder(d / 2, z1 - z0, align=(Align.CENTER, Align.CENTER, Align.MIN))


def box(x0, x1, y0, y1, z0, z1):
    return Pos(x0, y0, z0) * Box(x1 - x0, y1 - y0, z1 - z0, align=(Align.MIN, Align.MIN, Align.MIN))


def hexagon(flats, z0, z1, x=0, y=0):
    """Prisma hexagonal vertical, con vértices en ±x."""
    return Pos(x, y, z0) * extrude(RegularPolygon(flats / math.sqrt(3), 6), z1 - z0)


def tripod_base():
    b = box(-PLATE_L / 2, PLATE_L / 2, -PLATE_W / 2, PLATE_W / 2, 0, BASE_H)
    b -= cyl(TRI_HOLE, -1, FLOOR + 1)
    b -= hexagon(TRI_NUT_FLATS, FLOOR, BASE_H + 1)
    for x, y in BOLTS:
        b -= cyl(M3, -1, BASE_H + 1, x, y)
        b -= hexagon(M3_NUT_FLATS, -1, M3_POCKET, x, y)
    return b


def rod_holder():
    """z = 0 es la cara de abajo del ala; la varilla va a lo largo de x, con caras planas arriba y abajo."""
    zc = FLOOR_ROD + HEX_FLATS / 2
    top = zc + HEX_FLATS / 2 + WALL_TOP
    boss_top = zc + HEX_FLATS / 2 + BOSS_TOP
    h = box(-PLATE_L / 2, PLATE_L / 2, -PLATE_W / 2, PLATE_W / 2, 0, FLANGE_T)
    h += box(-SLEEVE_L / 2, SLEEVE_L / 2, -SLEEVE_W / 2, SLEEVE_W / 2, 0, top)
    for x0 in (-SLEEVE_L / 2, SLEEVE_L / 2 - BOSS_L):
        h += box(x0, x0 + BOSS_L, -SLEEVE_W / 2, SLEEVE_W / 2, top, boss_top)
    hole = extrude(RegularPolygon(HEX_FLATS / math.sqrt(3), 6), SLEEVE_L + 2)   # prisma en z, vértices en ±x
    hole = Rot(0, 90, 0) * (Rot(0, 0, 30) * hole)                              # acostado: caras planas en ±z
    h -= Pos(-SLEEVE_L / 2 - 1, 0, zc) * hole
    for x, y in BOLTS:
        h -= cyl(M3, -1, FLANGE_T + 1, x, y)
    h -= cyl(9, -1, 2.5)                                                       # punta del tornillo del trípode
    z_nut = zc + HEX_FLATS / 2 + 1.8
    for x in (-SET_X, SET_X):
        h -= cyl(M3, zc, boss_top + 1, x)
        h -= hexagon(M3_NUT_FLATS, z_nut, z_nut + M3_NUT_T, x)
        h -= box(x - M3_NUT_FLATS / 2, x + M3_NUT_FLATS / 2, 0, SLEEVE_W / 2 + 1, z_nut, z_nut + M3_NUT_T)
    return h


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path.home() / "data" / "cad" / "hex_crane")
    out = parser.parse_args().out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("union_tripode", tripod_base()), ("porta_varilla", rod_holder())):
        assert part.is_valid and len(part.solids()) == 1, name
        bb = part.bounding_box()
        export_stl(part, str(out / f"{name}.stl"), tolerance=0.02, angular_tolerance=0.15)
        export_step(part, str(out / f"{name}.step"))
        print(f"{name}: {bb.size.X:.0f} x {bb.size.Y:.0f} x {bb.size.Z:.0f} mm, {part.volume / 1000:.1f} cm3")


if __name__ == "__main__":
    main()
