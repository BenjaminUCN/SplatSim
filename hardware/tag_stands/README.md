# Soportes de las AprilTag de la plataforma

Sostienen las etiquetas de 50 mm de `scripts/xarm5/calib` a la altura de las cámaras base. Esas cámaras miran
horizontal desde z = 0.137 m, con ±21.5° de campo vertical, así que no ven una etiqueta plana cerca de ellas.

- **Gancho:** cada soporte se calza en el borde delantero de la plataforma, que mide 2.39 mm de espesor según el
  usuario (4-dic). Un labio baja por delante del borde y una pestaña de 8 mm vuelve por debajo.
- **Posición:** el centro de la etiqueta queda 10 mm detrás del borde, a x ≈ −0.32 m, y 120 mm sobre la
  plataforma. Fuera de la plataforma solo queda el gancho. La Kinect está 2 cm más adelante, así que no estorba.
- **Repetibilidad:** al ponerlo de nuevo, el soporte vuelve al mismo lugar.
- **Cara:** va inclinada 30° hacia atrás de la vertical, con la normal hacia el robot y hacia arriba. Tiene un
  rebaje de 0.6 mm y 62.5 mm de lado, el tamaño de la etiqueta impresa con su borde blanco.
- **Estructura:** el pie mide 75 mm hacia el robot y lleva dos agujeros M3 opcionales. Dos nervios laterales unen
  el pie con la cara por debajo de ella, sin cruzar la línea de vista.
- **Uso solo para calibrar:** durante los ensayos de la política hay que sacarlos, porque tapan la parte baja y
  central de las imágenes de las cámaras base, y en la sim no existen.

| Placa | Tiempo | Peso |
|---|---|---|
| 2 × `soporte_h120` | 1 h 39 min | 74 g |
| 1 × `soporte_h120` | 52 min | 37 g |

## Generar y laminar

    ~/.venvs/cad/bin/python hardware/tag_stands/tag_stand.py [--heights 120]     # -> ~/data/cad/tag_stands
    python3 hardware/tag_stands/slice_bambu_stands.py                            # -> ~/data/cad/tag_stands/bambu

La impresión es de costado (el perfil sobre la cama), sin soportes, en la A1 mini con 0.28 Extra Draft y la
Textured PEI.

Las constantes del perfil están arriba en `tag_stand.py`: `PLATE_T`, `FIT` (holgura del gancho), `EDGE_OFFSET` y
`FOOT`.

## Dónde ponerlos

El diagrama está en `~/data/calib_tags/soportes_plataforma.png`. Los tres soportes van en el borde delantero:

| Soporte | Etiqueta | y | La ven |
|---|---|---|---|
| A | 0 | 0 (centro) | las dos cámaras base (~29° de su eje, a 26 cm) |
| B | 1 | −0.14 | `base_left` |
| C | 2 | +0.14 | `base_right` |

Las demás etiquetas (3–7) van planas y fijas en la parte de atrás de la plataforma, fuera del alcance del brazo.
Esas solo las ve la muñeca, pero quedan como referencia permanente.

Antes del 4-dic el diseño tenía el pie por delante de la cara, con alturas de 80 y 120 mm. A x −0.31 el pie se
salía 2–5 cm del borde. Además, la etiqueta de 80 mm, a 12–15 cm de la cámara, quedaba bajo su campo vertical.
