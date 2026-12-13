"""Tapa del pruner B3 con una caja para la OpenRB-150.

Parte de la tapa B3 (~/data/pinza_trabajo/b3/pinza_v6_tapa_ensamble.stl, mismos ejes que build_B3.py) y le agrega:
  - la caja de la placa, acostada a lo ancho (USB hacia +x, borne VIN hacia -x), impresa junto con la tapa;
  - 4 postes con pin en los agujeros de 2.5 mm de la placa (no pasa un M3); la tapita la aprieta desde arriba;
  - dos ranuras en la tapa para los pines inferiores (bajan 8.85 mm) sin que toquen los engranajes;
  - ventanas: USB-C, cables de VIN (abierta hasta arriba) y los puertos DYNAMIXEL laterales, a ambos lados;
  - tapita aparte, con 2 M3 x 10 y tuercas metidas por el costado.

Medidas de la placa: plano y STEP oficiales de ROBOTIS (25 x 66 x 1.6 mm, agujeros Ø2.5 a 20.5 x 61.5).

    ~/miniconda3/envs/fork-splatsim/bin/python hardware/pruner_openrb/openrb_cover.py
"""
import argparse
from pathlib import Path

import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix

HOME = Path.home()
Z_IN, Z_PLATE = 17.8, 20.2            # caras de la tapa B3
PCB_Z, PCB_T = 27.0, 1.6              # cara inferior de la placa: los pines llegan a 18.15
LID_Z, LID_T = 38.0, 1.8              # cara inferior y espesor de la tapita
YC = -11.0                            # eje largo de la placa, en el y de la tapa
X0, X1 = -34.2, 33.35                 # interior de la caja a lo largo (el borne sobresale 0.9 de la placa)
HALF_W, WALL = 12.9, 2.0
HOLES = [(x, YC + s) for x in (-30.75, 30.75) for s in (-10.25, 10.25)]
EAR_X, EAR_W, EAR_D, EAR_HOLE = -12.0, 9.0, 6.5, 3.2
NUT_Z = (30.3, 33.0)


def box(x0, x1, y0, y1, z0, z1):
    m = trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0))
    m.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return m


def cyl(d, z0, z1, x, y):
    m = trimesh.creation.cylinder(radius=d / 2, height=z1 - z0, sections=64)
    m.apply_translation((x, y, (z0 + z1) / 2))
    return m


def union(ms):
    return trimesh.boolean.union(ms, engine="manifold")


def diff(ms):
    return trimesh.boolean.difference(ms, engine="manifold")


def ears():
    """(signo, y exterior de la pared, y del tornillo)"""
    return [(s, YC + s * (HALF_W + WALL), YC + s * (HALF_W + WALL + EAR_HOLE)) for s in (-1, 1)]


def cover(original: Path):
    base = trimesh.load(original)
    out_y = HALF_W + WALL
    shell = diff([box(X0 - WALL, X1 + WALL, YC - out_y, YC + out_y, Z_PLATE - 0.01, LID_Z),
                  box(X0, X1, YC - HALF_W, YC + HALF_W, Z_PLATE - 1, LID_Z + 1)])
    adds = [base, shell]
    for s, y_wall, _ in ears():
        ya, yb = sorted((y_wall - s * 0.5, y_wall + s * EAR_D))
        adds.append(box(EAR_X - EAR_W / 2, EAR_X + EAR_W / 2, ya, yb, Z_PLATE - 0.01, LID_Z))
    for x, y in HOLES:
        adds += [cyl(4.4, Z_PLATE - 0.01, PCB_Z, x, y), cyl(2.2, PCB_Z - 0.01, PCB_Z + 2.2, x, y)]
    cuts = []
    for s in (-1, 1):                                                   # ranuras de los pines
        cuts.append(box(-27.7, 7.4, YC + s * 10.2 - 1.4, YC + s * 10.2 + 1.4, Z_IN - 1, Z_PLATE + 0.01))
    cuts.append(box(X1 - 1, X1 + WALL + 1, YC - 6.5, YC + 6.5, 26.6, 34.2))              # USB-C
    cuts.append(box(X0 - WALL - 1, X0 + 1, YC - 5.0, YC + 5.0, 28.0, LID_Z + 1))         # cables de VIN
    cuts.append(box(8.2, 19.4, YC - HALF_W - WALL - 1, YC + HALF_W + WALL + 1, 28.2, 35.0))   # DYNAMIXEL laterales
    for s, y_wall, y_hole in ears():
        cuts.append(cyl(3.4, 28.5, LID_Z + 1, EAR_X, y_hole))
        ya, yb = sorted((y_hole - s * 2.9, y_wall + s * (EAR_D + 1)))
        cuts.append(box(EAR_X - 2.85, EAR_X + 2.85, ya, yb, *NUT_Z))
    return diff([union(adds), *cuts])


def lid():
    out_y, top = HALF_W + WALL, LID_Z + LID_T
    adds = [box(X0 - WALL, X1 + WALL, YC - out_y, YC + out_y, LID_Z, top)]
    for s, y_wall, _ in ears():
        ya, yb = sorted((y_wall - s * 0.5, y_wall + s * EAR_D))
        adds.append(box(EAR_X - EAR_W / 2, EAR_X + EAR_W / 2, ya, yb, LID_Z, top))
    adds += [cyl(4.4, PCB_Z + PCB_T + 0.1, LID_Z + 0.01, x, y) for x, y in HOLES]
    cuts = [cyl(2.7, PCB_Z, PCB_Z + PCB_T + 1.2, x, y) for x, y in HOLES]               # hueco para la punta del pin
    cuts += [cyl(3.4, LID_Z - 1, top + 1, EAR_X, y_hole) for _, _, y_hole in ears()]
    cuts += [box(x, x + 2.2, YC - 8, YC + 8, LID_Z - 0.5, top + 1) for x in (-22, -16, -6, 0)]   # ventilación
    return diff([union(adds), *cuts])


def to_bed(m, flip=False):
    f = m.copy()
    if flip:
        f.apply_transform(rotation_matrix(np.pi, [1, 0, 0]))
    f.apply_translation([-f.bounds[:, 0].mean(), -f.bounds[:, 1].mean(), -f.bounds[0, 2]])
    return f


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, default=HOME / "data/pinza_trabajo/b3/pinza_v6_tapa_ensamble.stl")
    parser.add_argument("--out", type=Path, default=HOME / "data/cad/pruner_openrb")
    args = parser.parse_args()
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for name, mesh, flip in (("tapa_B3_openrb", cover(args.original.expanduser()), False), ("tapita_openrb", lid(), True)):
        n = len(mesh.split(only_watertight=False))
        assert mesh.is_watertight and n == 1, (name, mesh.is_watertight, n)
        mesh.export(out / f"{name}_ensamble.stl")
        to_bed(mesh, flip).export(out / f"{name}.stl")
        print(name, np.round(mesh.extents, 1), f"{mesh.volume / 1000:.1f} cm3, z {mesh.bounds[0, 2]:.1f}..{mesh.bounds[1, 2]:.1f}")


if __name__ == "__main__":
    main()
