# Documentación del pipeline (copias para el paper)

Copias del 28-nov-2026, tomadas de la rama `policy-eval-grid` de fork-splatsim. Las originales están en el repo. Aquí no se edita nada: estos archivos son solo para revisar.

| Archivo | Herramienta | Fecha (último cambio) | Estado |
|---|---|---|---|
| `xarm5.md` (de `docs/xarm5.md`) | Manual del pipeline del xArm5: servidor de simulación y modos de control, estación real, gripper `hand_held_XL330` y pedúnculo, splat de un objeto real, replay y grabación, GELLO, demos, hojas oclusoras, porcentaje de oclusión, episodios de percepción, entrenamiento y colas, nube, registro, ejecución de la política, ensayos automáticos, punto de agarre y éxito, comparación de modelos | 2026-11-24 | Vigente en general. Las partes de GELLO, del gripper XL330 y de la cola en la nube están obsoletas o archivadas: las carpetas de GELLO se movieron a Hugging Face el 18-nov, y la estación usa ahora la cortadora B3. No cubre lo del 25 al 28-nov (ver `TOOLS_NOT_DOCUMENTED.md`) |
| `TOOLS_NOT_DOCUMENTED.md` | Herramientas propias sin .md: inserción del tomate real, pedúnculo y regla de corte, alineación splat ↔ URDF, poses de cámara, URDF de la cortadora, planificador de demos, poses iniciales, hojas (segmentación, ensayo, fondo), domain randomization (cámaras, tomate, color), deltas, grilla y protocolos, detector de cierre, conversión a LeRobot | 2026-11-28 | Vigente. Escrito para este pedido |
| `eval_grid_4x4.yaml` (de `configs/`) | Grilla de evaluación 4×4 | — | Vigente: todos los experimentos desde el 10-nov |
| `hardware_camera_shift.md` (de `hardware/camera_shift/README.md`) | Placa impresa que desplaza la D415 de muñeca para centrar el punto de corte | 2026-11-25 | Vigente: estación real |
| `hardware_base_camera_mount.md` (de `hardware/base_camera_mount/README.md`) | Soportes de las dos cámaras base (D435 y D435i) sobre la plataforma | sin commit (26-nov) | Vigente |
| `hardware_orbit_rig.md` (de `hardware/orbit_rig/README.md`) | Soporte orbital: el tomate fijo en un poste y la cámara (D435i) que gira a su alrededor en azimut y elevación, para escanearlo | 2026-11-24 | Vigente como herramienta de escaneo |

## Fuera de esta carpeta

- **Resultados y nomenclatura de cada experimento:** `docs/experiments/<fecha>/resultados.md` y `pendientes_y_causas.md`. Esa carpeta es un repo git aparte.
- **Docstrings de los scripts:** cada script de `scripts/xarm5/` empieza con su uso y sus parámetros (ver las rutas en `TOOLS_NOT_DOCUMENTED.md`).
- **Fuera del pipeline del paper:** `docs/debug/2026-11-11-flaky-handover-test.md` (un test inestable) no se copió.
