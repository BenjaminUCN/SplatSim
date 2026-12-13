"""Pruner B3 con la OpenRB-150 en la cara inferior de la base (la que queda arriba en el brazo).

Ejes: los de build_B3.py (la tapa en +z, las cuchillas en +y, el disco del brazo en -y). Piezas:
  - base_v7: la base B3 con el empalme pared lateral / torres corregido (la B3 salió de una v5 sin el arreglo del
    14-nov: quedaba una aleta de la curva vieja separada de la pared por una ranura de 1.3 mm), y con (a) las esquinas y el eje J para M3 x 35 (antes 40), (b) 4 M3 al disco en vez de 2 M5,
    en dos alturas para que no cabecee, y (c) 4 pilotos de 2.6 en la cara inferior para la bandeja (M3 x 6 que abre su rosca);
  - disco_4t: el soporte al brazo que ya existe (mount_xarm5-disc_Body_m3.stl, 75 x 5: dos M3 a la base y dos
    agujeros de 6.4 avellanados al brazo), con otro par de M3 a la base. Opcional: la base calza con el disco actual.
    La base lleva un refuerzo por dentro en cada M3 para que un M3 x 10 no asome por la cara del brazo;
  - bandeja: cubre placa, cable DYNAMIXEL y motor; postes de la placa, USB a ras de la pared trasera (enchufe en L)
    y cables VIN, y canales laterales para las tuercas de la tapita;
  - tapita: aprieta la placa y cierra la bandeja (4 M3 x 10);

    ~/miniconda3/envs/fork-splatsim/bin/python hardware/pruner_openrb/pruner_openrb_v2.py
"""
import argparse
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh
from shapely.geometry import box as sbox
from trimesh.transformations import rotation_matrix

HOME = Path.home()
FACE, FLOOR_TOP = -21.4, -17.4                 # cara inferior exterior de la base y cara interior del piso
CORNERS = [(-34.4, 32.77), (34.4, 32.77), (-34.4, -34.63), (34.4, -34.63)]
J6 = (9.547329180387557, 12.04365704309885)
CORNER_NUT_TOP, J_NUT_TOP = -12.9, -13.1       # M3 x 35: unos 2.2 mm de rosca en la tuerca
BACK_Y, WALL_IN = -41.63, -38.2                # pared trasera de la base
Z_WALL = 17.8                                  # tope de las paredes (apoya la tapa)
WALL_TRIM_X, WALL_TRIM_Y, WALL_FILLET = (36.5, 39.6), (-29.8, 28.0), 2.0
DISC_ZC = 1.7                                   # eje del flange: los M3 del disco (a 8.7 del centro) caen en z = -7
BOSS_T, POCKET_Z0 = 1.8, 2.0                    # refuerzo por dentro; fondo del alojamiento de tuerca en el disco
SIDE = [(x, z) for x in (-20.0, 20.0) for z in (-7.0, 13.0)]      # disco <-> base
NUT = 5.7
TRAY_SCREWS = [(5.0, -25.0), (-5.0, 33.0), (30.0, 30.0), (30.0, -27.0)]          # pilotos de la base ya impresa (4-dic)
# tornillos de la tapita: (centro, giro del canal lateral de la tuerca hacia su boca)
LID_SCREWS = [((37.0, -36.6), 180), ((37.0, 39.2), 180), ((-9.5, 39.2), 0), ((-7.5, -36.6), 0)]
ARM_SCREW_Z, HEAD_HOLE_D = DISC_ZC - 31.5, 9.0                 # tornillo disco-brazo de abajo, que asoma de la cara del disco
SLOT_W, SLOT_Z0, SLOT_H = 5.65, -39.0, 2.7        # canal de la tuerca M3 (5.5 x 2.4); asiento en SLOT_Z0
XC, YC = -27.0, BACK_Y + 32.9                   # centro de la placa: la boca del USB queda a ras de la pared trasera
FLOOR_T, PCB, PCB_T, LID, LID_T = 1.6, -32.4, 1.6, -44.4, 1.8
HOLES = [(XC + x, YC + y) for x in (-10.25, 10.25) for y in (-30.75, 30.75)]


def man(m):
    return mf.Manifold(mf.Mesh(m.vertices.astype("float32"), m.faces.astype("uint32")))


def mesh(s):
    o = s.to_mesh()
    return trimesh.Trimesh(o.vert_properties[:, :3], o.tri_verts, process=True)


def box(x0, x1, y0, y1, z0, z1):
    return mf.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def cyl(d, z0, z1, x, y, n=64):
    return mf.Manifold.cylinder(z1 - z0, d / 2, d / 2, n).translate((x, y, z0))


def ycyl(d, y0, y1, x, z, n=64):
    """Cilindro (o prisma de n lados) a lo largo de y."""
    return mf.Manifold.cylinder(y1 - y0, d / 2, d / 2, n).rotate((-90, 0, 0)).translate((x, y0, z))


def hexz(c, z0, z1):
    return cyl(NUT / np.cos(np.pi / 6), z0, z1, *c, n=6)


def rrect(x0, x1, y0, y1, z0, z1, r):
    p = sbox(x0 + r, y0 + r, x1 - r, y1 - r).buffer(r, 16)
    m = trimesh.creation.extrude_polygon(p, z1 - z0)
    m.apply_translation([0, 0, z0])
    return man(m)


def side_walls(b):
    """Arreglo de laptop-pruner (14-nov, plate_v5): el recorte de las paredes laterales entra hasta |x| = 36.5 y
    termina en y = 28 (se lleva la curva vieja de la torre), con redondeos de R 2 en las cuatro esquinas interiores."""
    x_in, x_out, r = *WALL_TRIM_X, WALL_FILLET
    y0, y1 = WALL_TRIM_Y
    servo = box(-37.6, 37.6, -20.5, 20.5, FLOOR_TOP - 1, -9.8)        # el alojamiento del XL330 llega a x = 37.5
    for sx in (-1, 1):
        xa, xb = sorted((sx * x_in, sx * x_out))
        b -= box(xa, xb, y0, y1, FLOOR_TOP, 30.0) - servo
        xa, xb = sorted((sx * 38.2, sx * (x_out + 0.05)))                 # resto de la ranura, entre y = 28 y 29
        b += box(xa, xb, y1 - 0.05, 29.05, FLOOR_TOP - 0.01, Z_WALL)
        xa, xb = sorted((sx * (x_out - r), sx * (x_out + 0.05)))          # redondeos, entrando 0.05 en pared y torre
        for y, yc, out in ((y0, y0 + r, -0.05), (y1, y1 - r, 0.05)):
            ya, yb = sorted((y + out, yc))
            b += box(xa, xb, ya, yb, FLOOR_TOP - 0.01, Z_WALL) - cyl(2 * r, FLOOR_TOP - 1, Z_WALL + 1, sx * (x_out - r), yc)
    return b


def base(original):
    b = side_walls(man(trimesh.load(original)))
    b += cyl(11.0, FLOOR_TOP - 0.01, -10.0, *J6)                      # columna del eje J más gruesa donde va la tuerca
    for x in (-20.0, 20.0):
        b += ycyl(5.9, BACK_Y, WALL_IN, x, -7.0)                      # tapa los dos Ø5.5 viejos
    for c in CORNERS:
        b -= hexz(c, FACE - 1, CORNER_NUT_TOP)
        b -= cyl(3.56, FACE - 1, 0, *c)
    b -= hexz(J6, FACE - 1, J_NUT_TOP)
    b -= cyl(3.2, FACE - 1, -0.6, *J6)
    b -= cyl(4.16, -2.6, -0.6, *J6)                                    # asiento del tubo de latón
    for x, z in SIDE:
        b += ycyl(8.0, WALL_IN - 0.01, WALL_IN + BOSS_T, x, z)
        b -= ycyl(3.4, BACK_Y - 1, WALL_IN + BOSS_T + 1, x, z)
    for c in TRAY_SCREWS:
        b -= cyl(2.6, FACE - 1, FLOOR_TOP + 0.01, *c)
    return b


def disc4(original):
    """El disco actual (ejes propios: z = 0 la cara contra la base, z = 5 la del brazo) con el segundo par de M3."""
    d = man(trimesh.load(original))
    for x in (-20.0, 20.0):
        y = DISC_ZC - 13.0
        d -= cyl(3.4, -1, 6, x, y)
        d -= cyl(NUT / np.cos(np.pi / 6), POCKET_Z0, 6, 0, 0, 6).rotate((0, 0, 30)).translate((x, y, 0))
    return d


def disc_in_pruner(solid):
    """Del disco a los ejes del pruner, montado: girado 180° y con la cara z = 0 contra la base."""
    return solid.transform(np.array([[-1.0, 0, 0, 0], [0, 0, -1, BACK_Y], [0, -1, 0, DISC_ZC]]))


def tray():
    outer = (-42.0, 42.0, BACK_Y, 44.2)
    floor_z = FACE - FLOOR_T
    t = rrect(*outer, LID, FACE, 6) - rrect(-40.0, 40.0, BACK_Y + 2, 42.2, LID - 1, floor_z, 4)
    t -= box(13.4, 35.2, -18.0, 17.6, floor_z - 0.1, FACE + 1)          # paso del XL330
    t -= box(XC - 13.0, XC + 13.0, BACK_Y - 1, BACK_Y + 4.5, LID - 1, PCB + 0.4)   # el canto de la placa, USB-C y VIN
    for x, y in HOLES:
        t += cyl(4.4, PCB, floor_z + 0.01, x, y) + cyl(2.2, PCB - 2.2, PCB + 0.01, x, y)
    for x0, x1 in ((XC - 12.9, XC - 7.0), (XC + 7.0, XC + 12.9)):       # topes de la placa al enchufar el USB
        t += box(x0, x1, YC + 33.2, YC + 35.2, PCB - 4, floor_z + 0.01)
    for c, turn in LID_SCREWS:
        t += cyl(9.0, LID, floor_z + 0.01, *c)
        t -= cyl(3.4, LID - 1, SLOT_Z0 + 6.0, *c)
        slot = cyl(SLOT_W * 2 / np.sqrt(3), 0, SLOT_H, 0, 0, 6) + box(0, 6.0, -SLOT_W / 2, SLOT_W / 2, 0, SLOT_H)
        t -= slot.rotate((0, 0, turn)).translate((c[0], c[1], SLOT_Z0))
    for c in TRAY_SCREWS:
        t -= cyl(3.4, floor_z - 1, FACE + 1, *c)
    t -= ycyl(HEAD_HOLE_D, BACK_Y - 1, BACK_Y + 3.0, 0.0, ARM_SCREW_Z)       # cabeza del tornillo disco-brazo (asoma ~1.2 mm)
    return t - box(-50, 50, BACK_Y - 5, BACK_Y, LID - 1, FACE + 1)          # nada asoma hacia el disco


def lid():
    top = LID - LID_T
    p = rrect(-42.0, 42.0, BACK_Y, 44.2, top, LID, 6)
    for x, y in HOLES:
        p += cyl(4.4, LID - 0.01, PCB - PCB_T - 0.1, x, y)
        p -= cyl(2.7, PCB - PCB_T - 1.2, PCB, x, y)
    for c, _ in LID_SCREWS:
        p -= cyl(3.4, top - 1, LID + 1, *c)
    for x in (15.0, 20.5, 26.0, 31.5):                                  # ventilación del motor
        p -= box(x, x + 2.5, -14.0, 14.0, top - 1, LID + 1)
    return p


def to_bed(m, axis=None, angle=0.0):
    f = m.copy()
    if axis is not None:
        f.apply_transform(rotation_matrix(angle, axis))
    f.apply_translation([-f.bounds[:, 0].mean(), -f.bounds[:, 1].mean(), -f.bounds[0, 2]])
    return f


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, default=HOME / "data/pinza_trabajo/b3/pinza_v6_base_ensamble.stl")
    parser.add_argument("--disc", type=Path, default=HOME / "data/cad/pruner_openrb/mount_xarm5-disc_Body_m3.stl")
    parser.add_argument("--out", type=Path, default=HOME / "data/cad/pruner_openrb/v2")
    args = parser.parse_args()
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for name, solid, rot in (("base_v7", base(args.original), (None, 0)), ("disco_4t", disc4(args.disc), (None, 0)),
                             ("bandeja", tray(), ([1, 0, 0], np.pi)), ("tapita", lid(), (None, 0))):
        m = mesh(solid)
        pieces = [s for s in solid.decompose() if s.volume() > 1.0]
        assert solid.status() == mf.Error.NoError and (name == "base_v7" or len(pieces) == 1), (name, len(pieces))
        m.export(out / f"{name}_ensamble.stl")
        to_bed(m, *rot).export(out / f"{name}.stl")
        print(f"{name:16s} {np.round(m.extents, 1)} mm  {solid.volume() / 1000:5.1f} cm3  cuerpos {len(pieces)}  estanca {m.is_watertight}")


if __name__ == "__main__":
    main()
