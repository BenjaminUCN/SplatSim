# Soportes de las cámaras base (D435 / D435i)

Dos soportes impresos que ponen `base_left_rgb` y `base_right_rgb` sobre la plataforma negra del xArm5, en la pose
de la escena `xarm5_realscan_v1w100` (clave `base_camera_poses` en `configs/object_configs/objects.yaml`). Cada
soporte se atornilla a los dos agujeros M3 de la esquina delantera de su lado.

| Cámara | Lente RGB (x, y, z) | Mira hacia | Agujeros M3 (x, y) |
|---|---|---|---|
| `base_left_rgb` | (−180, −190, 142) mm | −x, 14.3° hacia el centro | (−296.5, −218), (−265, −250) |
| `base_right_rgb` | (−180, +190, 142) mm | −x, 14.3° hacia el centro | (−296.5, +218), (−265, +250), espejo sin medir |

Origen en el centro de la base del brazo, z = 0 en la superficie de la plataforma y las plantas hacia −x.

**Agujeros.** Medidos por el usuario (26-nov) desde la esquina delantera izquierda de la plataforma. El agujero A
está a 70 mm del borde izquierdo y a 33.5 mm del delantero. El B está a 38 mm del borde izquierdo y a 45 mm de A,
o sea a 65.1 mm del delantero. Según el escaneo, esa esquina está en (−330, −288) mm, con unos ±5 mm de error. Los
agujeros de la derecha son "más o menos" el espejo de los izquierdos: hay que medirlos y corregir
`PLATFORM_HOLES["right"]` (distancias al borde derecho y al delantero).

**Pose.**
- x = −0.18 deja a las dos cámaras viendo los 16 puntos de `eval_grid_4x4` con el tomate entero. Con −0.20, la fila
  de arriba del mismo lado se salía 0.2°. Además, con −0.18 el soporte izquierdo todavía cabe en 180 mm.
- y = ±0.19 y no ±0.22: la lente RGB de la D435 está en un extremo de la carcasa, y con ±0.22 la carcasa derecha
  sobresalía del borde.

## Generar

    ~/.venvs/cad/bin/python hardware/base_camera_mount/base_camera_mount.py [--out ~/data/cad/base_camera_mount]

Cada lado son dos piezas planas y livianas, para que la impresión sea rápida:
- `placa_base_{left,right}.stl`: placa de 3.5 mm formada por los dos agujeros, un brazo de 18 mm y un pie de
  36 mm bajo el zócalo de 12 mm, girado como la cámara. Mide 179 x 128 x 16 mm (izquierda) y 163 x 71 x 16 mm
  (derecha).
- `poste_{left,right}.stl`: placa de 56 x 148 x 5 mm con una ventana grande y largueros de 10 mm, que se imprime
  acostada. Los dos postes son iguales.

Para laminar: `python3 hardware/base_camera_mount/slice_bambu_mount.py`. Usa Bambu Studio para la A1 mini con
0.28 Extra Draft, 10 % de relleno, brim de 5 mm por fuera y la cama **Textured PEI** a 65 °C, y deja los .3mf en
`~/data/cad/base_camera_mount/bambu/`. Antes del 27-nov el laminador dejaba la Cool Plate por defecto: la cama
quedaba a 35 °C y las piezas se levantaban o se despegaban. Si usas otra placa, pasa `--bed "Cool Plate"` (u otra).

| Placa | Tiempo | Peso |
|---|---|---|
| Placa base izquierda | 24 min | 16 g |
| Placa base derecha | 23 min | 15 g |
| Los dos postes | 39 min | 27 g |
| **Total** | **1 h 26 min** | **57 g** |

En la primera versión (columna maciza con tornillo de trípode) eran 1 h 52 min y 86 g. Juntar piezas en menos
placas no funciona: no caben en la cama de 180 mm y el slicer deja una afuera.

## Montaje

1. Atornilla la placa base a los dos M3 de la plataforma, desde arriba. Pon cinta doble faz bajo el pie del
   zócalo, para que el poste no cabecee: el brazo es delgado.
2. Mete el poste en el zócalo, con la cara rebajada hacia atrás, y fíjalo con un M3 x 16–20 y tuerca que atraviese
   el zócalo y el poste.
3. Atornilla la cámara contra la parte de arriba del poste, por la espalda, con dos M3 x 6 desde atrás; las
   cabezas quedan en los rebajes. El vidrio va hacia las plantas y la lente RGB del lado de la muesca del poste.
   Cualquiera de las dos cámaras (D435 …924 o D435i …027) sirve en cualquier lado.
   **Antes de imprimir, confirma con un calibre que los M3 de la espalda de la D435 estén a 45 mm** (el valor de
   la D415), centrados y a media altura. Si no, corrige `CAM_HOLES`.
4. Con las cámaras montadas, toma capturas en el reset inclinado para ajustar la pose real, igual que con la muñeca.

En `configs/xarm5_real.yaml`, las dos cámaras se tienen que registrar como `base_left_rgb` y `base_right_rgb`.
Hoy la D435i figura como `base_rgb`.
