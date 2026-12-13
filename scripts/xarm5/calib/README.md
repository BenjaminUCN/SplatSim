# Calibración con AprilTag: cámaras base y muñeca en el marco del robot

Ubica las cámaras base y un juego de etiquetas fijas en el marco de la base del xArm5, que es el mismo de la sim
(eje de J1, z = 0 en la cara de la plataforma, −x hacia las plantas). También mide el sesgo de la cámara de
muñeca. Reemplaza la cinta y los clics.

Hay dos caminos independientes hasta las mismas etiquetas:
- **A, muñeca:** la D415 de la muñeca, con su pose de la cinemática y el URDF.
- **B, cámaras base:** las D435 calibradas con una etiqueta montada en la tijera, que el brazo pasea por su campo
  de visión. Es una calibración con la cámara fija y el patrón en el robot (eye-to-hand), y no pasa por la muñeca.

Si A y B coinciden en pocos mm, la calibración de la muñeca es buena. Si no, su diferencia mide el sesgo. El
ajuste conjunto C lo estima como una corrección rígida dW de la cámara de muñeca. Como control sin poses, la
profundidad de las D435 en cada etiqueta se compara con la distancia ajustada.

## 1. Imprimir

    python scripts/xarm5/calib/make_tags.py --paper oficio      # -> ~/data/calib_tags/tags_oficio.pdf

- Imprimir al 100 %, sin "ajustar a página", en papel mate.
- Medir la regla de 100 mm de la hoja: si no mide 100 mm, la impresora escaló.
- Medir también el cuadrado negro de una etiqueta (50 mm; la de la tijera, 30 mm). Si difiere, corregir `size_mm`
  en `tags.yaml`.
- Pegar cada etiqueta plana sobre algo rígido.

## 2. Colocar

- **Etiquetas 0–2:** van en los soportes de `hardware/tag_stands`, calzados con su gancho en el borde delantero de
  la plataforma, en y = 0, −0.14 y +0.14. La 0 la ven las dos cámaras base; la 1 solo `base_left`; la 2 solo
  `base_right`. El diagrama está en `~/data/calib_tags/soportes_plataforma.png`.
  - Los soportes se sacan para los ensayos de la política, porque tapan la parte baja de las imágenes base.
  - Al volver a ponerlos, el gancho los deja en el mismo lugar.
- **Etiquetas 3–7:** van planas y fijas en la parte de atrás de la plataforma, fuera del alcance del brazo. Solo las
  ve la muñeca, pero quedan como referencia permanente: no se mueven nunca.
- **Etiqueta 20, de la herramienta:** va pegada al cuerpo de la tijera, donde las dos cámaras base la vean cuando
  la tijera pasa frente a ellas. No hace falta medir dónde quedó: el ajuste lo resuelve. No se mueve durante la
  captura.

## 3. Capturar (laptop del robot)

Con el servidor real y los camera nodes corriendo:

    python scripts/xarm5/calib/capture_tags.py      # Enter = capturar, q = terminar

Mover el brazo con el panel o con GELLO y capturar con el brazo quieto. El script descarta una captura si el
brazo se movió y muestra qué etiquetas ve cada cámara.

- **~20 poses con la etiqueta de la tijera vista por las cámaras base:**
  - variar posición (cerca y lejos, izquierda, derecha, alto y bajo);
  - variar mucho la orientación de la tijera. Eso separa la pose de la etiqueta en la tijera de la pose de la
    cámara.
- **~10–15 poses con la muñeca mirando las etiquetas de la plataforma desde arriba,** de distintos lados y ángulos.
  - Cada etiqueta debería salir en 3 vistas o más.
  - El juego mecánico del brazo también es sesgo, y variar el ángulo lo reparte.

Copiar la carpeta de capturas (`~/data/calib_tags/captures/<fecha>`) a lab1.

## 4. Ajustar

    python scripts/xarm5/calib/solve_tags.py ~/data/calib_tags/captures/<fecha> [--scene xarm5_realscan_v1w100_m87]

Muestra:
- el error de reproyección por cámara;
- cada etiqueta en A, B y C, y la diferencia A−B;
- las cámaras base contra la escena, más el bloque `base_camera_poses` listo para `objects.yaml`;
- la corrección de la muñeca dW;
- el control con la profundidad.

Escribe `solve.json` en la carpeta de capturas.

Para interpretar el resultado:
- **Reproyección:** se espera < 1 px. Un valor alto en una cámara indica intrínsecos malos o una etiqueta que se
  movió.
- **A−B y dW de unos pocos mm:** la calibración de la muñeca vale. Si son ≥ 5 mm o ≥ 1°, hay que corregir el URDF
  de la muñeca: es el `--camera-fit` de `build_hand_held_urdf.py`.
- **Profundidad − ajuste:** se espera ~±3 mm a 30 cm. Un sesgo de escala aquí apunta a un error de `size_mm`.

## Archivos

- `tags.yaml`: ids, tamaños e intrínsecos a 640x360, de las RealSense del 27-nov. En la muñeca, el centro óptico ya
  está girado 180° como la imagen del camera node.
- `tag_geometry.py`: detección (OpenCV, `DICT_APRILTAG_36h11`) y proyección.
- `tests/test_tag_calib.py`: capturas sintéticas con un sesgo conocido de la muñeca (3 mm, 0.5°) y cámaras base
  corridas 2 cm. C recupera las dos cosas con error < 0.2 mm, y A queda corrido 3–7 mm.
