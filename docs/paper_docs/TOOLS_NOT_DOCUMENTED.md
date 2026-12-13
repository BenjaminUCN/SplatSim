# Herramientas propias sin .md propio

Estas herramientas no tienen un .md propio, o `xarm5.md` solo las menciona de paso. Casi todos los scripts tienen un docstring largo al comienzo, que es la documentación más completa: aquí se indica el archivo.

Sobre "¿En resultados?": dice en qué experimentos (carpeta `docs/experiments/<fecha>`) se usó cada herramienta. Cuáles de esos experimentos entran al paper lo decide quien lo escribe.

## Escena y objetos

**Inserción de un tomate real escaneado** — `scripts/xarm5/scene/real_tomato_object.py`, `splatsim/utils/scene/real_object.py`, `configs/object_configs/objects.yaml`
- Qué hace: lleva el splat recortado del tomate (`splat_from_video.py --carve`) al marco del tomate sintético: origen en la base del fruto y z a lo largo del pedúnculo. Lo escala al diámetro del sintético para que calce con la malla de colisión de `plastic_apple`.
- Escribe el `.ply` limpio, una vista PNG para revisarlo y la entrada en `objects.yaml`: transformation, aabb, ply_path y pedúnculo con `cut_range_mm`.
- Parámetros clave: `--name`, `--scene` y el diámetro.
- ¿En resultados? Sí: `tomato_real_tab` en todos los modelos de corte desde el 22-nov (C400-TR, A0-RS…).

**Pedúnculo y regla de corte** — `scripts/xarm5/scene/add_peduncle.py`, `splatsim/utils/scene/peduncle.py`
- Qué hace: agrega un tallo de gaussianas y los puntos del tallo al objeto.
- La simulación decide `peduncle_cuttable`, `peduncle_cut` y `peduncle_held` con la geometría del filo.
- Regla de corte "17–67": el filo corta si queda entre 17 y 67 mm a lo largo del borde (memoria del 20-nov, config 11dd700).
- ¿En resultados? Sí: es la métrica de éxito de todos los experimentos de corte (desde el 18-nov).

**Alineación splat ↔ URDF** — scripts sueltos, fuera del repo: `~/data/Colmaps/scene_pruner/align/` (`tags_align.py`, `robot_fit.py`, `build_scene.py`) y `~/data/experiments/261126_realscan/` (`tags_align.py`, `fit_scene.py`, `align_from_v1.py`, `set_wrist_pose.py`)
- Qué hace:
  - AprilTags en la escena dan una primera similitud de COLMAP al mundo;
  - un ajuste de las gaussianas del brazo contra el URDF la refina, con un error de 7.2 mm (23-nov);
  - se recorta lo que sobra.
- El resultado es `transformation.matrix` en `objects.yaml`, del splat al mundo (similitud), más el archivo de etiquetas del robot: las gaussianas dentro de la caja aabb del brazo.
- ¿En resultados? Sí: escenas `xarm5_pruner_*` y `xarm5_realscan_*` (24-nov en adelante).

**Poses de cámara** — `configs/camera_poses.yaml`, `splatsim/utils/render/camera_setup.py`, clave `base_camera_poses` por escena en `objects.yaml`
- Qué hace: pose de cada cámara (xyz y rpy con el convenio de PyBullet Rz·Ry·Rx; ejes de la cámara: derecha, abajo, adelante). Las de las cámaras base se pueden sobreescribir por escena.
- Las poses de la estación real se calibraron el 27-nov: fotos localizadas en el modelo COLMAP, ChArUco y huincha (`~/data/experiments/261127_basecal/`).
- ¿En resultados? Sí: todos los renders.

**URDF de la cortadora (pruner B3) y cámara de muñeca** — `scripts/xarm5/robot/build_hand_held_urdf.py`, `import_hand_held_b3.py`, `import_hand_held_v4.py`, `splatsim/utils/scene/hand_held.py`, `hand_held_linkage.py`
- Qué hace: genera el URDF del xArm5 con la herramienta en la brida, a partir de las mallas CAD (STL), incluida la hoja móvil que gira con el servo.
- Opciones:
  - `--camera-down`: la cámara apunta hacia abajo;
  - `--lens-camera`: la cámara se pone en la lente real;
  - `--camera-wedge-deg`: inclinación de la cuña (12° o 15°);
  - `--camera-shift-mm`: placa que desplaza la cámara;
  - `--camera-fit-deg`: ajuste a la cámara real.
- Las colisiones vienen de las mallas. El TCP y el punto de corte salen de `configs/grasp_point.yaml` y de la geometría del filo.
- ¿En resultados? Sí: B3 + D415 invertida + cuña de 15° desde el 25-nov. Antes, `hand_held_XL330` v4 (ver `xarm5.md`).

## Demostraciones

**Planificador de demos** — `scripts/xarm5/recordings/plan_trajectories.py`
- Qué hace: demos sintéticas sin teleoperación. El tomate se sortea en el hemisferio o la caja de `configs/apple_grid.yaml`, lejos de las posiciones de la grilla de evaluación.
- Fases: pausa, movimiento de mínimo jerk en el espacio articular hasta un pregrasp unos cm atrás sobre el eje de la herramienta, avance recto, cierre y retiro con el tomate (cut-and-hold).
- Velocidades, distancia previa y pausas se sortean por episodio. `--perturb` agrega desviaciones que la demo corrige.
- Parámetros clave: `--episodes`, `--pitch-deg`, `--max-azimuth`, `--perturb`, `--seed` y el reset (`home_joints`: original o inclinado `[0, -0.4886, -0.5235, -0.2858, 0]`).
- ¿En resultados? Sí: C400, C400-T, C400-TR y C400-TR-B3 (corte, desde el 18-nov).

**Poses iniciales y categorías del tomate (percepción)** — `scripts/xarm5/recordings/plan_perception_episodes.py`, `splatsim/utils/scene/perception_design.py`
- Qué hace: 5 poses iniciales del brazo × 4 categorías del tomate por posición:
  - A1/A2: fuera de cuadro a cada lado;
  - A3: reset;
  - A4/A5: brazo en cuadro.
- Las definiciones están en `perception_design.py`.
- ¿En resultados? Sí: experimentos de agarre y percepción del 11 al 14-nov (P400-4C). Ver `xarm5.md` §Perception episodes.

**Render de las demos en otra escena** — `scripts/xarm5/recordings/render_recordings.py`
- Qué hace: vuelve a renderizar grabaciones existentes con otra escena, otras cámaras u hojas. `--leaf_dir` pone una hoja por episodio; `--background_leaf_dir` pone las hojas de fondo.
- ¿En resultados? Sí: todos los datasets de las escenas de la estación.

## Oclusión

**Segmentación de hojas** — `scripts/xarm5/scene/segment_leaf.py` (con clics, servidor web) y `auto_leaves.py` (automática), `splatsim/utils/scene/leaf_segmentation.py`
- Qué hace: recorta hojas del splat haciendo crecer una región por la superficie desde una semilla. La semilla es un clic, o una gaussiana verde y opaca elegida al azar.
- Escribe `~/data/occluders/<escena>/<hoja>.ply` y su `.yaml`.
- ¿En resultados? Sí: las hojas de B2 (oclusión) y, desde el 27-nov, las hojas de fondo.

**Hoja de oclusión en los ensayos** — `server.place_trial_leaf` (`splatsim/robots/xarm/server.py`), `splatsim/utils/scene/leaf_variation.py`
- Qué hace: pone una hoja que tapa el porcentaje pedido (25, 50 o 75 %) del tomate en una cámara, ajustando distancia, dirección y giro.
- El sorteo depende solo de la semilla y de la posición, así que todos los modelos ven la misma hoja.
- `reference_q` la ajusta en la pose de pregrasp, para la cámara de muñeca (`--leaf_pregrasp 0.25`).
- ¿En resultados? Sí: protocolo B2.

**Medición de la oclusión por cámara** — `scripts/xarm5/recordings/measure_occlusion.py` (documentado en `xarm5.md` §Occlusion percentage) y `splatsim/utils/scene/object_masks.py`
- Qué hace: porcentaje del tomate tapado por cámara y por cuadro, a partir de máscaras del render con y sin oclusores.
- ¿En resultados? Sí: niveles de oclusión de B2 y columnas `occlusion_*` de `trials.csv`.

## Domain randomization (transferencia sim2real)

**Pose de cámaras y giro del tomate** — `splatsim/utils/scene/scene_variation.py`
- Qué varía, por episodio:
  - cada cámara base ±0.01 m por eje y ±1.0° en roll, pitch y yaw, fija durante el episodio;
  - el tomate gira ±180° alrededor del tallo.
- La cámara de muñeca no varía. El sorteo depende de la semilla y del episodio.
- En la evaluación, `--variation --variation_scale 2` (B1-V2) dobla los rangos.
- ¿En resultados? Sí, desde el 24-nov: escena `_lens` (C400-TR-L), escenas de la estación y m87.

**Color de la cámara** — `splatsim/utils/data/color_augment.py` (sin commit todavía)
- Qué varía, por muestra de entrenamiento:
  - ganancia R 0.7–1.1, G 0.8–1.1, B 0.85–1.25;
  - saturación 0.5–1.2 y gamma 0.8–1.25;
  - se aplica con probabilidad 0.8 e igual a todos los cuadros de la muestra.
- Los rangos cubren lo medido real/render (R 0.81, G 0.92, B 1.06, saturación 0.6). `--color_shift` aplica ese valor fijo en la evaluación.
- ¿En resultados? Sí: modelos C/CD/CDH/CDM (27 y 28-nov).

**Hojas de fondo** — `splatsim/utils/scene/background_leaves.py` (sin commit)
- Qué hace: pone 40 a 60 hojas al azar detrás del tomate, a 0.08–0.30 m de profundidad, con escala 0.8–2.0 y más probabilidad abajo (low_bias 2.2). Cambian entre el 6 y el 16 % de los píxeles.
- ¿En resultados? Sí: H/M en el entrenamiento; condición "fondo" en la evaluación (27–28-nov).

**Aumentación de imagen de LeRobot** — `--image-augmentation` en `train_diffusion.py`
- Qué hace: las transformaciones estándar de LeRobot (brillo, contraste, recorte…).
- ¿En resultados? Sí: todos los modelos.

## Política y evaluación

**Acciones como deltas articulares** — `splatsim/utils/data/relative_actions.py`, `--relative-actions` en `train_diffusion.py`, el agente `splatsim/agents/lerobot_diffusion_agent.py` (sin commit)
- Qué hace: la acción es la diferencia respecto del estado observado; la pinza queda absoluta. El agente la vuelve a absoluta con `relative_action_stats.json`.
- ¿En resultados? Sí: modelos D (27 y 28-nov).

**Grilla de evaluación y protocolos** — `configs/eval_grid_4x4.yaml` (copiado aquí), `scripts/xarm5/trials/run_policy_trials.py` (`xarm5.md` §Automated policy trials)
- Qué hace: 4×4 posiciones en x = −0.80; y ∈ {−0.25, −0.083, 0.083, 0.25}; z ∈ {−0.02, 0.10, 0.22, 0.34}.
- Protocolos:
  - B1: 4 ensayos por posición, 64 en total;
  - B2: oclusión de 0, 25, 50 y 75 %;
  - B1-V2: variación al doble;
  - protocolo de cierre: `--hold_while_closing --latch_closed`;
  - oráculo: `--close_when_cuttable`.
- ¿En resultados? Sí: todos los experimentos desde el 10-nov.

**Detector de cierre** — `scripts/xarm5/training/close_detector.py`, `splatsim/agents/close_detector.py`
- Qué hace: ResNet18 sobre `wrist_rgb` que estima si cerrar ahora cortaría. Las etiquetas (`peduncle_cuttable`) salen gratis de los ensayos simulados.
- Se entrena con validación cruzada de 4 grupos de posiciones (`pos_idx % 4`).
- En la evaluación usa umbral 0.9 en 2 cuadros seguidos.
- ¿En resultados? Sí: desde el 18-nov.

## Datos

**Conversión a LeRobot** — `splatsim/utils/data/lerobot_conversion.py` (`xarm5.md` la menciona), `scripts/xarm5/dataset/to_joint_space.py`, `splatsim/utils/data/action_space.py`
- Qué hace: grabaciones `.pkl` + imágenes → dataset LeRobot v3 con la API oficial. `to_joint_space.py` reescribe el estado y la acción en articulaciones (5 + pinza) sin tocar los videos.
- ¿En resultados? Sí: todos los datasets (espacio articular desde el 15-nov).

**Registro de grabaciones, datasets y modelos** — `splatsim/utils/data/registry.py`, `scripts/xarm5/dataset/build_registry.py` (`xarm5.md` §Registry)
- ¿En resultados? No directamente: es para organizar.

**Mantenimiento de disco** — `scripts/xarm5/upkeep/` (`disk_upkeep.sh`, `pack_trial_images.py`, `prune_render_images.py`)
- ¿En resultados? No: es infraestructura.

**Nube y colas de entrenamiento** — `scripts/xarm5/cloud/`, `scripts/xarm5/training/train_queue.py`, `train_server.py`, `data_jobs.py` (`xarm5.md` §Training queue, §Cloud queue)
- ¿En resultados? No: es infraestructura.
