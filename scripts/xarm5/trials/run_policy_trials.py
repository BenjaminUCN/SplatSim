"""Corre ensayos automáticos de la política con el tomate en una grilla de posiciones.

Primero lanzar el servidor (con el mismo --hz con que se entrenó la política):
    python scripts/launch_nodes.py --robot sim_xarm5 --robot_name xarm5_lite_plant_v3 --hz 10
Luego, con un modelo de configs/registry.yaml (--list-models muestra los disponibles):
    python scripts/xarm5/trials/run_policy_trials.py --model "gello benjamin 200 2cam" --trials-per-position 3 --trial-seconds 15

Las posiciones del tomate se leen de configs/apple_grid.yaml (se agregan con el botón
"Save Apple Position to Grid" del servidor con --move_apple, o editando el archivo).

Por cada posición de la grilla y cada ensayo: resetea el brazo, ubica el tomate,
resetea la política, graba y deja actuar a la política hasta que el servidor corta
la grabación (trial_seconds de tiempo simulado). La política se carga una sola vez.

Salida en output_dir/<nombre del modelo>/<fecha>/: una carpeta por ensayo (000/, 001/, ... con meta.json)
y trials.csv con un resumen (distancia final y mínima del efector al tomate).
En una escena con cortadora y tallo (p. ej. --robot_name xarm5_lite_plant_v3_hand_held_down_cam_down en el
servidor), trials.csv suma el corte: min_cut_err (distancia mínima del centro del filo al punto de corte antes
de cortar), cut_err_at_command (esa distancia cuando la política ordena cerrar por primera vez, orden de la
cortadora >= 0.5), cut_err_at_closed (cuando la cortadora llega a 0.8 cerrada, el momento en que se decide el
corte), time_to_cut, y peduncle_cut / peduncle_held al final. Éxito del corte: peduncle_held = 1.

Robot real (launch_nodes.py --robot xarm5): no hay posición del tomate, así que los ensayos se
hacen con el operador, por el panel: antes de cada uno pide poner el tomate en la posición de la
grilla (Start / Skip / Stop trials) y al final marcar el resultado (Success / Fail / Discard), que
queda en la columna manual_success (Discard no escribe fila y repite el ensayo, para completar
trials_per_position por posición). Al apretar Start el brazo vuelve a home y la cortadora se abre, antes
de la primera observación de la política. La duración es de reloj.
"""
import time
import contextlib
import csv
import json
import datetime
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro
import yaml
from gello.zmq_core.robot_node import ZMQClientRobot

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # raíz del repo, para scripts.xarm5.*

from splatsim.utils.trials.grasp_point import SUCCESS_RADIUS, grasp_error, load_grasp_point
from splatsim.utils.remote_call import ask_operator, call
from splatsim.utils.trials.durations import other_durations
from splatsim.utils.trials import cut_outcome

from splatsim.robots.xarm.config import APPLE_KEY, APPLE_NAME
from splatsim.utils.scene.peduncle import CLOSED_FRACTION
from splatsim.utils.render.camera_setup import base_camera_poses
from splatsim.utils.scene.scene_variation import VariationRanges, draw_variation, turn_about_own_z

APPLE_QUAT = (0.0, 0.0, 0.0, 1.0)


@dataclass
class Args:
    trials_per_position: int = 3
    trial_seconds: float = 15.0   # duración de cada ensayo, en tiempo simulado
    positions: tuple[int, ...] | None = None  # índices de la grilla a usar (por defecto todos)
    # robot real: recorre la grilla en zigzag (fila por fila en z, alternando el sentido en y), para mover
    # el tomate a la posición vecina en vez de cruzar la fila. None = sí en el robot real, no en el sim
    zigzag: bool | None = None
    grid_path: str = "configs/apple_grid.yaml"
    output_dir: str = "~/data/policy_trials"
    robot_port: int = 6001
    hostname: str = "127.0.0.1"
    # modelo a evaluar por su nombre en configs/registry.yaml (name, carpeta o parte única de
    # ellos; --list-models los muestra), o por su carpeta / repo del Hub con --checkpoint
    # (ninguno -> el por defecto del agente); dataset: carpeta o repo del Hub, None -> del registro
    model: str | None = None
    list_models: bool = False     # muestra los modelos del registro y termina
    checkpoint: str | None = None
    # varios modelos en la misma corrida, en vez de --model / --checkpoint: nombres del registro o carpetas.
    # Por cada posición y ensayo pasan todos con el tomate en el mismo lugar (en el robot real se pone una vez
    # por ronda), en orden rotado para que cada uno vaya primero igual número de veces. Cada modelo escribe su
    # propia carpeta output_dir/<modelo>/<fecha>/ con su trials.csv, como si se hubiera corrido solo
    models: tuple[str, ...] = ()
    dataset_root: str | None = None
    # subcarpeta de output_dir; None -> nombre del modelo en el registro (o su carpeta)
    run_name: str | None = None
    # retoma una corrida detenida (p. ej. 261214_182338, la fecha de su carpeta): escribe en las mismas
    # carpetas y salta cada (posición, ensayo) que el modelo ya tiene en su trials.csv. Hay que pasar los
    # mismos --models/--model, --positions y --trials_per_position: los bloques se comprueban contra lo grabado
    resume: str | None = None
    # robot real: hoja delante del tomate en una cámara (p. ej. base_left_rgb), tapando leaf_cover_pct % de él
    # (± leaf_cover_tol). Antes de cada ensayo el panel mide en vivo cuánto tapa
    # (splatsim/robots/station/occlusion_overlay.py) y la medición queda en trials.csv (leaf_cover_measured)
    leaf_cover_camera: str | None = None
    leaf_cover_pct: float = 50.0
    leaf_cover_tol: float = 10.0
    # robot real: varias condiciones con el tomate en la misma posición, como --models aprovecha la posición con
    # varios modelos: "none" (sin hoja) y/o cámaras, p. ej. none base_left_rgb base_right_rgb wrist_rgb. Por cada
    # posición y ensayo se corren todas (en orden rotado); en cada una, los modelos que usan esa cámara (todos con
    # none o --leaf_all_models). El panel mide la hoja en todas las cámaras: la de la condición tapada
    # leaf_cover_pct %, las demás despejadas. La condición queda en leaf_cover_camera ("" = sin hoja).
    # Reemplaza a --leaf_cover_camera (que equivale a una sola condición)
    leaf_conditions: tuple[str, ...] = ()
    leaf_all_models: bool = False
    # etiqueta libre de la condición de la corrida (p. ej. wind, lamp_left, occl_left): columna condition
    condition: str = ""
    # ensayos en la posición actual del tomate, sin moverlo (en vez de recorrer la grilla): lo usa
    # "Record one trial here" de la pestaña Trials del panel; pos_idx es el índice de la grilla si coincide (a 1 cm), si no -1
    here: bool = False
    # oclusión con hojas: por cada posición y cada objetivo (%), una hoja de leaf_dir ajustada a ese
    # objetivo en las cámaras base (0 = sin hoja). La hoja depende solo de leaf_seed y la posición,
    # así todos los modelos ven la misma. None -> sin hojas (como antes)
    occlusion_targets: tuple[float, ...] | None = None
    leaf_dir: str = "~/data/occluders/xarm5_lite_plant_v3"
    leaf_seed: int = 0
    # hojas de fondo al azar detrás del tomate en cada ensayo (splatsim/utils/scene/background_leaves.py),
    # de esta carpeta (p. ej. ~/data/occluders/xarm5_realscan_v1w100, de auto_leaves.py). El sorteo depende
    # solo de background_seed, la posición y el ensayo: todos los modelos ven el mismo fondo
    background_leaf_dir: str | None = None
    background_seed: int = 0
    background_n: tuple[int, int] = (40, 60)
    # cámara en que la hoja tapa el tomate (None: las cámaras base, como antes). Con wrist_rgb, la hoja
    # se ajusta con el brazo en la pose de pregrasp del planner (efector a leaf_pregrasp m del punto de
    # agarre, inclinación leaf_pitch_deg o la más cercana que alcance), porque en la pose inicial la
    # muñeca no ve el tomate en casi ninguna posición. La hoja queda fija en el mundo durante el ensayo
    leaf_camera: str | None = None
    leaf_pregrasp: float = 0.09     # el centro del rango de pregrasp de las demos (0.06–0.12 m)
    leaf_pitch_deg: float = -27.5   # el centro del rango de inclinación de las demos (−50 a −5°)
    # IK del agente: off (solo posición, lo de siempre) o hybrid (con la orientación si alcanza)
    ik_orientation: str = "off"
    # muestreador de la difusión (None: el del modelo, DDPM) y sus pasos (None: los del modelo, 100). DDIM
    # muestrea los mismos modelos entrenados con DDPM, sin reentrenar; p. ej. --noise_scheduler DDIM
    # --num_inference_steps 16
    # (políticas de flujo: nada o flow, y --num_inference_steps son los pasos de Euler)
    noise_scheduler: str | None = None
    num_inference_steps: int | None = None
    # acciones que se ejecutan por cada predicción de la política (None: las del modelo, 32 en todos los
    # entrenados hasta ahora); menos = vuelve a mirar más seguido. Hasta horizon - n_obs_steps + 1
    n_action_steps: int | None = None
    # None: una acción por paso de control, llegue o no el brazo (lo de siempre). Con un valor (rad,
    # norma de las 5 articulaciones), repite cada acción hasta que el brazo llegue a esa distancia del
    # comando (0.01 en el agente del SplatSim original) o hasta waypoint_max_steps pasos
    waypoint_tolerance: float | None = None
    waypoint_max_steps: int = 10
    # None: la pinza recibe el valor predicho (lo de siempre). Con un valor, 1 si la predicción lo alcanza y
    # 0 si no, como la orden binaria de las demos del planificador
    gripper_threshold: float | None = None
    # al ordenar cerrar la pinza, el brazo se queda quieto hasta que cierra (como en las demos del planificador)
    hold_while_closing: bool = False
    # una vez cerrada la pinza (>= 0.8), queda cerrada hasta el final del ensayo (como en las demos de cortar y sujetar)
    latch_closed: bool = False
    # oráculo de la simulación: la cortadora cierra cuando cerrar en ese momento cortaría (peduncle_cuttable del
    # servidor), sin importar lo que predice la política; usar con --hold_while_closing --latch_closed
    close_when_cuttable: bool = False
    # detector de cierre desde wrist_rgb (scripts/xarm5/training/close_detector.py): cierra cuando dispara o cuando lo ordena
    # la política, lo primero; usar con --hold_while_closing --latch_closed
    # por ensayo, corre y gira las cámaras base y gira el tomate alrededor del tallo, como render_recordings.py
    # --variation (splatsim/utils/scene/scene_variation.py); variation_scale 2 = B3, el doble de las cámaras.
    # El sorteo es por posición y ensayo: los niveles de oclusión de una posición comparten variación
    variation: bool = False
    variation_scale: float = 1.0
    variation_seed: int = 0
    tomato_yaw_deg: float = 180.0
    # inclinación del pedúnculo (con --variation): el tomate gira hasta esto alrededor del punto de corte
    tomato_tilt_deg: float = 0.0
    close_detector: str | None = None
    # latencia de la inferencia (s). En el sim, sin --async_inference, el brazo sostiene el objetivo anterior
    # round(latencia × sim_hz) pasos cada vez que la política predice un bloque nuevo, como el agente síncrono del
    # robot real, que deja de mandar comandos mientras infiere. Con --async_inference la predicción "tarda" esos
    # pasos mientras sigue el bloque anterior (splatsim/agents/lerobot_diffusion_agent.py). En el robot real la
    # latencia es la verdadera: --async_inference usa un hilo y esta opción no se usa.
    inference_latency: float = 0.0
    async_inference: bool = False
    sim_hz: float = 10.0
    detector_threshold: float = 0.9
    # termina el ensayo estos segundos después de que la cortadora llega a cerrarse (CLOSED_FRACTION); si se
    # vuelve a abrir antes, sigue. None = 5 s en el robot real y nunca en el sim (sus métricas miden hasta el
    # final); 0 = nunca
    end_after_closed_s: float | None = None
    detector_consecutive: int = 2
    # con --hold_while_closing: al detenerse para cortar, baja la herramienta estos mm en z del mundo, en
    # línea recta con la orientación fija y la cortadora abierta, y recién entonces cierra (0 = como
    # siempre). Para probar cortar ~15 mm del fruto con un modelo de ~20 mm. Revisar sin tomate primero
    lower_before_cut_mm: float = 0.0
    lower_speed_mm_s: float = 10.0
    # A/B en cada posición: ensayos pares sin bajar (0 mm) e impares con lower_before_cut_mm. En el robot
    # real además pregunta si la cortadora tocó el fruto y acepta un corte parcial
    lower_ab: bool = False
    # termina el ensayo success_extra_seconds después de que el error de agarre baja de
    # SUCCESS_RADIUS (4 cm): ahorra tiempo y no cambia la tasa de éxito; en esos segundos el brazo
    # sigue acercándose, así el error mínimo no queda cortado en ~4 cm. time_to_success se anota
    # igual con o sin esta opción
    stop_on_success: bool = True
    success_extra_seconds: float = 5.0   # tiempo simulado (de reloj en el robot real)
    # cámaras que la política recibe en negro (p. ej. base_rgb o wrist_rgb), para medir de cuál depende.
    # Solo cambia lo que ve la política: la grabación del ensayo guarda la imagen real
    blank_cameras: tuple[str, ...] = ()
    # color de la cámara del robot real en las imágenes que recibe la política: ganancias R G B y
    # saturación (splatsim/utils/data/color_augment.py; lo medido el 27-nov es 0.81 0.92 1.06 0.6).
    # Como blank_cameras, solo cambia lo que ve la política (y el detector de cierre), no la grabación
    color_shift: tuple[float, ...] = ()
    # realce (unsharp mask) de las imágenes que recibe la política, AMOUNT y SIGMA en px
    # (splatsim/utils/data/sharpness_augment.py): img + amount · (img − gauss(img, sigma)). Para probar la política
    # con un tomate más nítido que el del splat (29-nov: a igual ancho la D415 real es ~1.3–1.5 veces más nítida).
    # Se aplica después de color_shift y, como él, no cambia la grabación
    sharpen: tuple[float, ...] = ()
    # mide cuánto del tomate tapa la escena en esta cámara (p. ej. wrist_rgb) cada track_every pasos
    # de control durante el ensayo, no solo al inicio: guarda la serie en occlusion_track.json de cada
    # episodio y su resumen en trials.csv (track_<cámara>_mean, _max, _pre_success y _in_view)
    track_occlusion: str | None = None
    track_every: int = 5


def run_name_for(checkpoint: str) -> str:
    """Nombre del modelo en configs/registry.yaml (name o suggested_name), o su carpeta."""
    from splatsim.utils.data.registry import model_for_checkpoint, model_label
    found = model_for_checkpoint(checkpoint)
    return model_label(*found) if found else os.path.basename(checkpoint.rstrip("/"))


def policy_cameras(agent) -> list[str]:
    """Cámaras con que se entrenó la política, las únicas que se renderizan y graban en un ensayo."""
    return [key.removeprefix("observation.images.") for key in agent.policy.config.image_features]


def reset_policy(agent) -> None:
    agent.reset()                    # vacía las colas de observaciones y acciones


def leaf_columns(fit: dict | None, target: float | None) -> dict:
    """Columnas de trials.csv para la hoja del ensayo (vacías sin --occlusion-targets)."""
    if fit is None:
        return {}
    return {"occlusion_target": target, "leaf_status": fit.get("status"), "leaf": fit.get("leaf"),
            "leaf_camera": fit.get("camera"), "occlusion_fit": fit.get("occlusion")}


def recolor(obs: dict, cameras, shift, sharpen=()) -> dict:
    """Copia de obs con las imágenes de esas cámaras con el color de shift = (R, G, B, saturación) y después,
    si se pide, el realce sharpen = (amount, sigma)."""
    if not shift and not sharpen:
        return obs
    from splatsim.utils.data.color_augment import shift_image
    from splatsim.utils.data.sharpness_augment import sharpen_image
    out = dict(obs)
    for cam in cameras:
        img = shift_image(obs[cam], shift[:3], shift[3]) if shift else obs[cam]
        out[cam] = sharpen_image(img, sharpen[0], sharpen[1]) if sharpen else img
    return out


def blank(obs: dict, cameras) -> dict:
    """Copia de obs con las imágenes de esas cámaras en negro (mismo tipo y forma)."""
    if not cameras:
        return obs
    out = dict(obs)
    for cam in cameras:
        image = obs[cam]
        out[cam] = image * 0 if hasattr(image, "detach") else np.zeros_like(image)
    return out


def pregrasp_q(kin, tomato, point, seed, back: float, pitch_deg: float) -> list[float] | None:
    """Articulaciones del brazo en la pose de pregrasp de plan_trajectories.plan_episode: el efector
    `back` m antes de la pose de agarre, sobre el eje de la herramienta. Prueba pitch_deg y después
    las inclinaciones del rango de las demos más cercanas a ella; None si ninguna alcanza."""
    from scripts.xarm5.recordings.plan_trajectories import grasp_pose
    for pitch in [pitch_deg, *sorted(np.linspace(-50.0, -5.0, 10), key=lambda p: abs(p - pitch_deg))]:
        pos, rot = grasp_pose(tomato, np.radians(pitch), point)
        q = kin.ik(pos - back * rot[:, 2], rot, seed)
        if q is not None:
            return [float(v) for v in q]
    return None


def zigzag_order(apple_grid, positions) -> list[int]:
    """positions agrupadas por fila (z al mm, en el orden en que aparece cada fila) y dentro de cada fila
    ordenadas por y, en sentido alterno: 4 5 6 7 8 9 10 11 de una grilla 4x4 -> 4 5 6 7 11 10 9 8."""
    rows: dict[float, list[int]] = {}
    for p in positions:
        rows.setdefault(round(float(apple_grid[p][2]), 3), []).append(p)
    order = []
    for i, row in enumerate(rows.values()):
        order += sorted(row, key=lambda p: float(apple_grid[p][1]), reverse=i % 2 == 1)
    return order


def grid_index(apple_grid, pos, tol: float = 0.01) -> int:
    """Índice de la grilla más cercano a pos si está a menos de tol (m), si no -1."""
    if not apple_grid:
        return -1
    d = np.linalg.norm(np.asarray(apple_grid) - np.asarray(pos), axis=1)
    return int(d.argmin()) if d.min() < tol else -1


def occlusion_columns(measured: dict) -> dict:
    """{occlusion_<cámara>: %} (vacío si el tomate no está en cuadro)."""
    return {f"occlusion_{cam}": r["occlusion"] for cam, r in measured.items()}


TRACK_FILE = "occlusion_track.json"
CLOSE_COMMAND = 0.5   # orden de la cortadora desde la que se cuenta como "cerrar" (las demos dan 0/1)
# robot real: si la política ordena cerrar y la cortadora no pasa de STUCK_FRACTION en STUCK_SECONDS, la
# cortadora no respondió (sin Recover, OpenRB desconectado, sin corriente): el ensayo no mide la política
STUCK_SECONDS = 1.0
STUCK_FRACTION = 0.05


def track_columns(camera: str) -> list[str]:
    return [f"track_{camera}_{k}" for k in ("mean", "max", "pre_success", "in_view")]


def track_summary(camera: str, samples: list[tuple[float, float | None]],
                  time_to_success: float | None) -> dict:
    """samples: (segundos desde el inicio, % tapado o None si el tomate no está en cuadro). mean/max
    sobre las muestras en cuadro; pre_success: la media hasta time_to_success (todo el ensayo si no
    llegó); in_view: fracción de muestras con el tomate en cuadro."""
    seen = [o for _, o in samples if o is not None]
    pre = [o for t, o in samples if o is not None and (time_to_success is None or t <= time_to_success + 1e-9)]
    mean = lambda v: round(float(np.mean(v)), 1) if v else None  # noqa: E731
    cols = track_columns(camera)
    return {cols[0]: mean(seen), cols[1]: max(seen) if seen else None, cols[2]: mean(pre),
            cols[3]: round(len(seen) / len(samples), 2) if samples else None}


PRUNER_OPEN_FRACTION = 0.05   # robot real: cortadora abierta bajo esto antes de partir un ensayo
PRUNER_OPEN_SECONDS = 12.0     # de cerrada a abierta tarda ~2.5 s (profile_velocity 240)


def open_pruner(robot) -> bool:
    """Abre la cortadora con el brazo en home (reset_joint_command de la observación) y espera a que
    abra. False si no abrió en PRUNER_OPEN_SECONDS o si el servidor no tiene home_joints."""
    command = robot.get_observations().get("reset_joint_command")
    if command is None:
        print("[Trials] AVISO: sin home_joints en el servidor; no se abre la cortadora")
        return False
    robot.command_joint_state(np.asarray(command, dtype=float))
    deadline = time.monotonic() + PRUNER_OPEN_SECONDS
    while True:
        gripper = float(np.ravel(robot.get_observations()["gripper_position"])[0])
        if gripper < PRUNER_OPEN_FRACTION:
            return True
        if time.monotonic() > deadline:
            print(f"[Trials] AVISO: la cortadora no abrió (posición {gripper:.2f})")
            return False
        time.sleep(0.2)


def lower_columns(mm: float, log: list[dict]) -> dict:
    """Columnas de --lower_before_cut_mm: la primera bajada del ensayo (vacías si no hubo)."""
    first = log[0] if log else {}
    joints = lambda q: "" if q is None else " ".join(f"{v:.5f}" for v in q)
    return {"lower_mm": mm, "lower_ok": "" if not log else int(first["ok"]),
            "lower_flange_dz_mm": first.get("flange_dz_mm"), "lower_wait_steps": first.get("wait_steps"),
            "lower_stop_actual": joints(first.get("stop_actual")),
            "lower_end_actual": joints(first.get("end_actual"))}


NO_LEAF = "none"


def leaf_condition_list(args: Args) -> list[str | None]:
    """Condiciones de hoja de cada bloque: None = sin hoja, o la cámara tapada. [None] sin hojas."""
    if args.leaf_conditions:
        conds = [None if c.lower() == NO_LEAF else c for c in args.leaf_conditions]
        if len(set(conds)) != len(conds):
            raise SystemExit("--leaf_conditions: hay una condición repetida")
        return conds
    return [args.leaf_cover_camera]


def leaf_key(cam: str | None) -> str:
    """Cómo queda la condición en trials.csv (leaf_cover_camera) y en las claves de --resume."""
    return cam or ""


def condition_runs(runs: list, cam: str | None, all_models: bool, cameras_of) -> list:
    """Los modelos que corren con la hoja en cam: los que usan esa cámara (todos sin hoja o con all_models)."""
    return [r for r in runs if cam is None or all_models or cam in cameras_of(r)]


def block_plan(positions, targets, trials: int, conds: list) -> list[tuple]:
    """[(pos_idx, target, trial, condición)] en el orden en que se corren; el índice es el bloque. Las
    condiciones de cada posición × ensayo van seguidas (el tomate se pone una vez) en orden rotado, así cada
    una va primero el mismo número de veces."""
    plan, j = [], 0
    for p in positions:
        for t in targets:
            for trial in range(trials):
                k = j % len(conds)
                plan += [(p, t, trial, c) for c in conds[k:] + conds[:k]]
                j += 1
    return plan


def place_leaf_cover(robot, args: Args, title: str, key: str, pos_idx, apple_pos, apple_grid,
                     cam: str | None, tomato: str = "") -> dict | str | None:
    """Pide poner la hoja delante del tomate en cam (None: sacarla de todas) mientras el panel mide cuánto tapa
    en cada cámara; devuelve las columnas leaf_cover_* con la medición al apretar Start, "Skip" si el operador
    salta la posición o None si detiene. key: la referencia del tomate entero se conserva entre los modelos y
    condiciones de la misma posición (key). tomato: qué hacer con el tomate, en la misma pregunta."""
    pct, tol = (args.leaf_cover_pct, args.leaf_cover_tol) if cam else (0.0, args.leaf_cover_tol)
    reset = False
    while True:
        todo = (f"put the leaf in front of the tomato in {cam} so it covers {pct:g}% of it (± {tol:g}); the "
                "other views must stay clear" if cam else "no leaf this time: take it out so every view is clear")
        answer = ask_operator(
            robot, f"{title}: {tomato + '; ' if tomato else ''}{todo}. Start with the leaf out of view so the panel "
            "measures the whole tomato, then move it in; Re-measure if the blue circle is not the whole tomato",
            ["Start", "Re-measure", "Skip", "Stop trials"],
            target_index=pos_idx, target=apple_pos, grid=[list(map(float, p)) for p in apple_grid],
            leaf_cover={"camera": cam, "target": pct, "tolerance": tol, "key": key, "reset": reset})
        if answer != "Re-measure":
            break
        reset = True
    if answer == "Stop trials":
        return None
    if answer == "Skip":
        return "Skip"
    measured = call(robot, "operator_leaf_cover") or {}
    occ = {name: (m or {}).get("occluded_pct") for name, m in measured.items()}
    for name, value in sorted(occ.items()):
        want = pct if name == cam else 0.0
        if value is None:
            if name == cam:
                print(f"[Trials] AVISO: el panel no midió la hoja en {cam} (¿vista apagada o sin tomate?)")
        elif abs(value - want) > tol:
            what = "la hoja tapa" if name == cam else "debía quedar despejada y se tapa"
            print(f"[Trials] AVISO: en {name} {what} {value:.0f}% del tomate (objetivo {want:g} ± {tol:g})")
    if cam and occ.get(cam) is not None:
        print(f"[Trials] Hoja en {cam}: tapa {occ[cam]:.0f}% del tomate")
    by_camera = " ".join(f"{name}={'' if v is None else f'{v:.0f}'}" for name, v in sorted(occ.items()))
    return {"leaf_cover_camera": leaf_key(cam), "leaf_cover_target": pct,
            "leaf_cover_measured": "" if occ.get(cam) is None else occ[cam], "leaf_cover_by_camera": by_camera}


def run_trial(robot, agent, apple_pos, trial_seconds, metadata, root, grasp_point,
              reset: bool = True, measure_occlusion: bool = False, leaf: dict | None = None,
              stop_on_success: bool = False, success_extra_seconds: float = 0.0,
              blank_cameras: tuple[str, ...] = (), track_camera: str | None = None,
              track_every: int = 5, variation: dict | None = None,
              color_shift: tuple[float, ...] = (), color_cameras: tuple[str, ...] = (),
              sharpen: tuple[float, ...] = (), background: dict | None = None, hold_steps: int = 0,
              end_after_closed_s: float = 0.0, stop_buttons: bool = False) -> dict:
    """apple_pos None: el tomate se deja donde está. Sin su posición en la observación (robot
    real) solo se cuentan los frames. leaf: {leaf_dir, target, key, seed} para place_trial_leaf.
    time_to_success: segundos desde el primer comando hasta que el error de agarre baja de
    SUCCESS_RADIUS (tiempo simulado en el sim, de reloj en el robot real); vacío si no llega.
    stop_on_success: corta el ensayo success_extra_seconds después de ese momento.
    blank_cameras: cámaras que la política recibe en negro.
    color_shift, color_cameras: color (R, G, B, saturación) con que la política recibe esas cámaras.
    background: {leaf_dir, key, seed, n_min, n_max} para set_background_leaves (necesita apple_pos).
    track_camera: mide la oclusión del tomate en esa cámara cada track_every pasos (track_summary).
    variation: draw_variation(): las cámaras base y el giro del tomate de este ensayo.
    end_after_closed_s: > 0 termina el ensayo ese tiempo después de que la cortadora se cerró (y sigue cerrada).
    stop_buttons: durante el ensayo el panel ofrece End trial (termina ya y pregunta el resultado) y Discard
    (termina y lo descarta sin preguntar); result["ended_by"] dice cómo terminó y result["discarded"] si se
    descartó."""
    call(robot, "stop_recording")
    if reset:
        call(robot, "reset_robot")
    if variation is not None:
        call(robot, "set_camera_jitter", jitter=variation["camera_jitter"])
        call(robot, "set_tomato_tilt", tilt=variation.get("tomato_tilt"))   # None la quita
    if apple_pos is not None:
        quat = turn_about_own_z(APPLE_QUAT, variation["tomato_yaw"]) if variation else APPLE_QUAT
        robot.set_object_pose(APPLE_NAME, np.array(apple_pos), np.array(quat), use_gravity=False)
    reset_policy(agent)
    leaf_fit = call(robot, "place_trial_leaf", **leaf) if leaf is not None else None
    if background is not None and apple_pos is not None:
        if leaf is None:   # sin place_trial_leaf, las hojas de fondo del ensayo anterior siguen puestas
            call(robot, "place_trial_leaf", leaf_dir=background["leaf_dir"], target=0.0, key=0)
        call(robot, "set_background_leaves", tomato_xyz=[float(v) for v in apple_pos], **background)
    leaf_info = leaf_columns(leaf_fit, leaf["target"] if leaf else None)
    ik_before = dict(agent.ik_counts)
    latencies = getattr(agent, "chunk_latencies_ms", [])   # los agentes de prueba no lo tienen
    chunks_before = len(latencies)
    swaps_before = len(getattr(agent, "async_swaps", []))
    waypoints_before = dict(agent.waypoint_counts)
    holds_before = getattr(agent, "hold_count", 0)
    lowers_before = len(getattr(agent, "lower_log", []))
    fires_before = getattr(agent, "detector_fires", 0)

    # antes de que el brazo se mueva: cuánto tapa la planta (y las hojas) con el brazo en reposo
    occlusion = occlusion_columns(call(robot, "measure_occlusion")) if measure_occlusion else {}
    metadata = {**metadata, **occlusion, **leaf_info, "leaf_fit": leaf_fit,
                "ik_orientation": agent.ik_orientation, "relative_actions": agent.relative_actions}
    obs = robot.get_observations()
    folder = call(robot, "start_recording", max_seconds=trial_seconds,
                  metadata=metadata, root=root, images_in_pkl=False, cameras=policy_cameras(agent))

    # robot real (trae control_hz): un comando por periodo de reloj; en el sim cada comando ya
    # vale 1/hz de tiempo simulado y no hace falta esperar
    period = 1 / obs["control_hz"] if "control_hz" in obs else 0.0
    stop_prompt = (call(robot, "operator_prompt", text="Trial running: end it early?",
                        options=["End trial", "Discard"]) if stop_buttons else None)
    ended_by, closed_since = "time", None
    frames, distances, grasp_errors = 0, [], []
    cut_errors, time_to_cut = [], None   # escena con cortadora y tallo (peduncle_error en la observación)
    # error del filo al punto de corte cuando la política ordena cerrar (orden >= CLOSE_COMMAND por primera
    # vez) y cuando la cortadora llega a CLOSED_FRACTION, el momento en que el simulador decide el corte
    cut_err_at_command = cut_err_at_closed = None
    close_time, gripper_max = None, 0.0   # primera orden de cerrar y cuánto llegó a cerrar la cortadora
    clock = (lambda o: o["sim_time"]) if "sim_time" in obs else (lambda o: time.monotonic())
    start, time_to_success, stopped = clock(obs), None, False

    def track():
        r = call(robot, "measure_occlusion", camera_names=[track_camera]).get(track_camera) or {}
        samples.append((round(clock(obs) - start, 3), r.get("occlusion")))
    samples = []
    if track_camera:
        track()
    while True:
        t0 = time.monotonic()
        action = agent.act(blank(recolor(obs, color_cameras, color_shift, sharpen), blank_cameras))
        if hold_steps and agent.new_chunk and frames > 0:
            # agente síncrono con latencia (sim): mientras "infiere", el brazo sigue con el objetivo anterior
            for _ in range(hold_steps):
                robot.command_joint_state(last_action)
                obs = robot.get_observations()
                frames += 1
        robot.command_joint_state(action)
        last_action = action
        obs = robot.get_observations()
        frames += 1
        if track_camera and frames % track_every == 0:
            track()
        time.sleep(max(0.0, period - (time.monotonic() - t0)))
        if APPLE_KEY in obs:
            ee = np.asarray(obs["state"][:3])
            apple = np.asarray(obs[APPLE_KEY])
            distances.append(float(np.linalg.norm(ee - apple)))
            # distancia del tomate al punto de agarre, en el marco del efector (configs/grasp_point.yaml)
            grasp_errors.append(float(grasp_error(obs["state"], apple, grasp_point)))
            if time_to_success is None and grasp_errors[-1] <= SUCCESS_RADIUS:
                time_to_success = round(clock(obs) - start, 3)
            if (stop_on_success and time_to_success is not None
                    and clock(obs) - start >= time_to_success + success_extra_seconds - 1e-9):
                call(robot, "stop_recording")
                stopped = True
                break
        if "peduncle_error" in obs and obs["peduncle_error"] is not None:
            if not obs["peduncle_cut"]:      # después del corte el tallo se mueve con la cortadora
                cut_errors.append(float(obs["peduncle_error"]))
            elif time_to_cut is None:
                time_to_cut = round(clock(obs) - start, 3)
            if cut_err_at_command is None and float(action[-1]) >= CLOSE_COMMAND:
                cut_err_at_command = cut_errors[-1] if cut_errors else 0.0
            if cut_err_at_closed is None and float(np.ravel(obs["gripper_position"])[0]) >= CLOSED_FRACTION:
                cut_err_at_closed = cut_errors[-1] if cut_errors else 0.0
        if close_time is None and float(action[-1]) >= CLOSE_COMMAND:
            close_time = clock(obs) - start
        if close_time is not None and "gripper_position" in obs:
            gripper_max = max(gripper_max, float(np.ravel(obs["gripper_position"])[0]))
        if end_after_closed_s > 0 and "gripper_position" in obs:
            closed = float(np.ravel(obs["gripper_position"])[0])
            if closed >= CLOSED_FRACTION:
                closed_since = clock(obs) if closed_since is None else closed_since
            elif closed < 0.5:          # se volvió a abrir: la política sigue intentando
                closed_since = None
            if closed_since is not None and clock(obs) - closed_since >= end_after_closed_s:
                call(robot, "stop_recording")
                ended_by = "closed"
                break
        if stop_prompt is not None:
            answer = call(robot, "operator_answer", prompt_id=stop_prompt)
            if answer is not None:
                call(robot, "stop_recording")
                ended_by = "discard" if answer == "Discard" else "operator"
                break
        if not obs["recording"]:   # el servidor cortó al llegar a trial_seconds
            break
    if stop_prompt is not None:
        call(robot, "operator_prompt")   # quita los botones del panel

    if stopped:
        ended_by = "success"
    result = {"folder": folder, "frames": frames, "time_to_success": time_to_success,
              "stopped_on_success": int(stopped), "ended_by": ended_by, "discarded": ended_by == "discard",
              "duration_s": round(clock(obs) - start, 2),
              **occlusion, **leaf_info}
    # la política ordenó cerrar (s desde el inicio) y cuánto cerró la cortadora después (0-1)
    result["close_command_s"] = None if close_time is None else round(close_time, 2)
    result["gripper_max_after_close"] = None if close_time is None else round(gripper_max, 3)
    result["gripper_stuck"] = int(close_time is not None and clock(obs) - start - close_time >= STUCK_SECONDS
                                  and gripper_max < STUCK_FRACTION)
    if track_camera:
        result.update(track_summary(track_camera, samples, time_to_success))
        with open(os.path.join(folder, TRACK_FILE), "w") as f:
            json.dump({"camera": track_camera, "every": track_every,
                       "samples": [{"t": t, "occlusion": o} for t, o in samples]}, f)
    chunks = latencies[chunks_before:]
    if chunks:   # el primer bloque del primer ensayo incluye la carga de CUDA: la mediana lo absorbe
        result.update(chunk_latency_ms=round(float(np.median(chunks)), 2), chunks=len(chunks))
    swaps = getattr(agent, "async_swaps", [])[swaps_before:]
    if chunks or swaps:   # para revisar la inferencia asíncrona en el robot real
        print(f"[Trials] bloques {len(chunks)}, latencia mediana "
              f"{np.median(chunks) if chunks else float('nan'):.0f} ms"
              + (f", descartadas por cambio {np.bincount(swaps).tolist()} (índice = acciones)" if swaps else ""))
    if agent.ik_orientation != "off":
        result["ik_fallbacks"] = agent.ik_counts["fallback"] - ik_before["fallback"]
    if agent.waypoint_tolerance is not None:
        # acciones terminadas al llegar y por agotar waypoint_max_steps
        result["waypoints_reached"] = agent.waypoint_counts["reached"] - waypoints_before["reached"]
        result["waypoint_timeouts"] = agent.waypoint_counts["timeout"] - waypoints_before["timeout"]
    if getattr(agent, "hold_while_closing", False):
        result["closing_holds"] = agent.hold_count - holds_before
    if getattr(agent, "close_detector", None) is not None:
        result["detector_fired"] = agent.detector_fires - fires_before
    if getattr(agent, "lower_columns", False):
        result.update(lower_columns(agent.lower_before_cut_mm, agent.lower_log[lowers_before:]))
    if distances:
        result.update(final_dist=distances[-1], min_dist=min(distances),
                      final_grasp_err=grasp_errors[-1], min_grasp_err=min(grasp_errors))
    if "peduncle_error" in obs and obs["peduncle_error"] is not None:
        # éxito del corte: cortado y con el tomate sujeto al final (cut-and-hold)
        result.update(min_cut_err=min(cut_errors) if cut_errors else 0.0, time_to_cut=time_to_cut,
                      cut_err_at_command=cut_err_at_command, cut_err_at_closed=cut_err_at_closed,
                      peduncle_cut=int(bool(obs["peduncle_cut"])), peduncle_held=int(bool(obs["peduncle_held"])))
    return result


def main(args: Args) -> None:
    from splatsim.utils.data.registry import find_model, models_table, model_label
    if args.list_models:
        print(models_table())
        return
    if args.models and (args.model or args.checkpoint or args.run_name):
        raise SystemExit("--models reemplaza a --model / --checkpoint / --run_name")
    if args.model:
        if args.checkpoint:
            raise SystemExit("Usa --model o --checkpoint, no ambos")
        args.models = (args.model,)
    from splatsim.utils.data.registry import load_local_models
    local = load_local_models()      # los cargados con "Load model" del panel: traen su dataset_root
    checkpoints, datasets = [], {}
    for name in args.models:
        entry = local.get(name) or next((m for m in local.values()
                                         if os.path.realpath(m["path"]) == os.path.realpath(os.path.expanduser(name))), None)
        if entry is not None:
            path = entry["path"]
            datasets[path] = entry.get("dataset_root")
        elif os.path.isdir(os.path.expanduser(name)):
            path = os.path.expanduser(name)
        else:
            try:
                key, model = find_model(name)
            except ValueError as e:
                raise SystemExit(f"{e}\n(o uno de configs/local_models.yaml: {', '.join(local)})") from None
            path = model["path"]
        checkpoints.append(path)
        print(f"[Trials] Modelo {name}: {path}")
    if len(set(checkpoints)) != len(checkpoints):
        raise SystemExit("--models: hay un modelo repetido")
    with open(args.grid_path) as f:
        apple_grid = [tuple(p) for p in (yaml.safe_load(f) or {}).get("positions") or []]
    if not apple_grid and not args.here:
        raise SystemExit(f"{args.grid_path} no tiene posiciones: guárdalas con el botón "
                         "'Save Apple Position to Grid' (launch_nodes.py --move_apple).")
    print(f"[Trials] {len(apple_grid)} posiciones cargadas de {args.grid_path}")

    from splatsim.agents.lerobot_diffusion_agent import DEFAULT_CHECKPOINT, LeRobotDiffusionAgent

    stamp = args.resume or datetime.datetime.now().strftime("%y%m%d_%H%M%S")
    runs = []    # uno por modelo: checkpoint, run_name, root, agent (y su trials.csv)
    runs_wanted = checkpoints or [args.checkpoint or DEFAULT_CHECKPOINT]
    for checkpoint in runs_wanted:
        # apto para nombre de carpeta (el panel pasa la etiqueta del modelo, que puede tener espacios)
        # --models: la carpeta del checkpoint, como los ensayos reales anteriores (las etiquetas del registro
        # pueden repetirse, p. ej. A2R y A2L dan "2cam-..."); un solo modelo: la etiqueta del registro
        name = (args.run_name or (os.path.basename(checkpoint.rstrip("/")) if len(runs_wanted) > 1
                                  else run_name_for(checkpoint)))
        run_name = re.sub(r"[^\w.+-]+", "_", name).strip("_")
        root = os.path.join(os.path.expanduser(args.output_dir), run_name, stamp)
        if args.resume and not os.path.isfile(os.path.join(root, "trials.csv")):
            raise SystemExit(f"--resume {args.resume}: no existe {root}/trials.csv (¿mismos modelos y output_dir?)")
        os.makedirs(root, exist_ok=True)
        # corridas anteriores del mismo modelo con otra duración: compare_trials.py no las mezcla
        for seconds, old in other_durations(os.path.dirname(root), args.trial_seconds, skip=root).items():
            print(f"[Trials] AVISO: {run_name} ya tiene corridas de {seconds:g} s ({', '.join(old)}) y esta "
                  f"es de {args.trial_seconds:g} s. Sus resultados no son comparables: compare_trials.py "
                  "las separa por duración; usa la misma --trial_seconds para juntarlas.")
        runs.append({"checkpoint": checkpoint, "run_name": run_name, "root": root})
    if len({r["run_name"] for r in runs}) != len(runs):
        raise SystemExit("--models: dos modelos dan el mismo nombre de carpeta")

    robot = ZMQClientRobot(port=args.robot_port, host=args.hostname)
    latency_steps = round(args.inference_latency * args.sim_hz)
    for run in runs:
        run["agent"] = LeRobotDiffusionAgent(
            checkpoint=run["checkpoint"], dataset_root=args.dataset_root or datasets.get(run["checkpoint"]),
            device="cuda", ik_orientation=args.ik_orientation,
            n_action_steps=args.n_action_steps,
            waypoint_tolerance=args.waypoint_tolerance,
            waypoint_max_steps=args.waypoint_max_steps,
            noise_scheduler=args.noise_scheduler,
            num_inference_steps=args.num_inference_steps,
            gripper_threshold=args.gripper_threshold,
            hold_while_closing=args.hold_while_closing,
            latch_closed=args.latch_closed,
            close_when_cuttable=args.close_when_cuttable,
            close_detector=args.close_detector,
            detector_threshold=args.detector_threshold,
            detector_consecutive=args.detector_consecutive,
            lower_before_cut_mm=args.lower_before_cut_mm,
            lower_speed_mm_s=args.lower_speed_mm_s,
            # con latencia dada: sim, determinista; sin ella: robot real, en un hilo
            async_steps=latency_steps if args.async_inference and latency_steps else None,
            async_thread=args.async_inference and not latency_steps)
        run["agent"].lower_columns = bool(args.lower_before_cut_mm)   # run_trial anota las columnas lower_*
    agent = runs[0]["agent"]
    if len(runs) > 1:
        print(f"[Trials] {len(runs)} modelos por ronda: {', '.join(r['run_name'] for r in runs)}")
    if args.lower_before_cut_mm and not args.hold_while_closing:
        raise SystemExit("--lower_before_cut_mm necesita --hold_while_closing (baja con el brazo detenido)")
    if args.lower_ab and not args.lower_before_cut_mm:
        raise SystemExit("--lower_ab necesita --lower_before_cut_mm > 0")

    first_obs = robot.get_observations()
    missing = sorted({c for r in runs for c in policy_cameras(r["agent"]) if first_obs.get(c) is None})
    if missing:
        raise SystemExit(f"La política usa {missing}, pero el servidor no las tiene: "
                         "relanza launch_nodes.py con esas cámaras.")

    # robot real: sin posición del tomate, el operador lo pone y marca el resultado
    manual = APPLE_KEY not in first_obs
    if manual:
        print("[Trials] Sin posición del tomate (robot real): ensayos con el operador, en el panel")
    end_after_closed = (args.end_after_closed_s if args.end_after_closed_s is not None
                        else 5.0 if manual else 0.0)
    if end_after_closed:
        print(f"[Trials] Cada ensayo termina {end_after_closed:g} s después de que la cortadora se cierra")
    here = None
    if args.here:
        if not manual:
            here = tuple(float(v) for v in robot.get_observations()[APPLE_KEY])
        positions = [grid_index(apple_grid, here) if here else -1]
    else:
        positions = list(args.positions if args.positions is not None else range(len(apple_grid)))
        if args.zigzag if args.zigzag is not None else manual:
            positions = zigzag_order(apple_grid, positions)
            print(f"[Trials] Orden en zigzag: {' '.join(map(str, positions))}")
    targets = list(args.occlusion_targets) if args.occlusion_targets and not manual else [None]
    conds = leaf_condition_list(args)
    leaf_mode = any(c is not None for c in conds)   # el operador pone (o saca) la hoja antes de cada ensayo
    cameras_of = lambda r: policy_cameras(r["agent"])
    plan = block_plan(positions, targets, args.trials_per_position, conds)
    total = sum(len(condition_runs(runs, c, args.leaf_all_models, cameras_of)) for *_, c in plan)
    fields = ["pos_idx", "trial", "x", "y", "z", "folder", "frames", "final_dist", "min_dist",
              "final_grasp_err", "min_grasp_err", "manual_success", "grasp_point", "trial_seconds",
              "time_to_success", "stopped_on_success", "success_extra_seconds", "n_action_steps",
              "noise_scheduler", "num_inference_steps", "chunk_latency_ms", "chunks",
              "inference_latency", "async_inference", "control_mode", "ended_by", "duration_s", "close_command_s", "gripper_max_after_close", "gripper_stuck",
              "block", "model_order", "model_index", "cut_outcome", "condition",
              "leaf_cover_camera", "leaf_cover_target", "leaf_cover_measured", "leaf_cover_by_camera"]
    if first_obs.get("peduncle_error") is not None:   # escena con cortadora: métricas del corte
        fields += ["min_cut_err", "cut_err_at_command", "cut_err_at_closed", "time_to_cut", "peduncle_cut",
                   "peduncle_held"]
    if targets != [None]:
        fields += ["occlusion_target", "leaf_status", "leaf", "leaf_camera", "occlusion_fit"]
    elif not manual:
        # la hoja de una corrida anterior con --occlusion_targets sigue en el servidor: se quita
        call(robot, "place_trial_leaf", leaf_dir=args.leaf_dir, target=0.0, key=0, seed=args.leaf_seed)
    if args.ik_orientation != "off":
        fields += ["ik_fallbacks"]
    if args.gripper_threshold is not None:
        fields += ["gripper_threshold"]
    if args.hold_while_closing:
        fields += ["closing_holds"]
    if args.close_detector:
        fields += ["detector_fired"]
    if args.lower_before_cut_mm:
        fields += ["lower_mm", "lower_ok", "lower_flange_dz_mm", "lower_wait_steps", "lower_stop_actual",
                   "lower_end_actual"]
        if manual and args.lower_ab:
            fields += ["cut_result", "fruit_contact"]
    if args.variation:
        fields += ["tomato_yaw_deg", "camera_jitter_mm", "camera_jitter_deg"]
        if args.tomato_tilt_deg > 0:
            fields += ["tomato_tilt_deg", "tomato_tilt_azimuth_deg"]
    ranges = (VariationRanges(tomato_yaw_deg=args.tomato_yaw_deg, tomato_tilt_deg=args.tomato_tilt_deg)
              .scaled(args.variation_scale) if args.variation else None)
    base_cameras = list(base_camera_poses())
    if args.blank_cameras:
        fields += ["blank_cameras"]
    if args.color_shift and len(args.color_shift) != 4:
        raise SystemExit("--color_shift lleva 4 valores: ganancia R, G, B y saturación")
    if args.color_shift:
        fields += ["color_shift"]
    if args.sharpen and len(args.sharpen) != 2:
        raise SystemExit("--sharpen lleva 2 valores: amount y sigma (px)")
    if args.sharpen:
        fields += ["sharpen"]
    for r in runs:
        unknown = set(args.blank_cameras) - set(policy_cameras(r["agent"]))
        if unknown:
            raise SystemExit(f"--blank_cameras: {r['run_name']} no usa {sorted(unknown)} "
                             f"(usa {policy_cameras(r['agent'])})")
    if args.waypoint_tolerance is not None:
        fields += ["waypoint_tolerance", "waypoint_max_steps", "waypoints_reached", "waypoint_timeouts"]
    if not manual:
        fields += list(occlusion_columns(call(robot, "measure_occlusion")))
    if args.track_occlusion:
        if manual or args.track_occlusion not in first_obs:
            raise SystemExit(f"--track_occlusion {args.track_occlusion}: solo en el sim y con una cámara del servidor")
        fields += track_columns(args.track_occlusion)
    grasp_point = load_grasp_point()
    pregrasp = {}   # pos_idx -> articulaciones de pregrasp (--leaf_camera wrist_rgb)
    if args.leaf_camera and targets != [None]:
        if args.leaf_camera not in first_obs:
            raise SystemExit(f"--leaf_camera {args.leaf_camera}: el servidor no tiene esa cámara")
        if "wrist" in args.leaf_camera:
            from scripts.xarm5.recordings.plan_trajectories import ARM_JOINTS, Kinematics
            kin = Kinematics(call(robot, "robot_urdf"))
            call(robot, "reset_robot")
            sim_q = robot.get_observations()["sim_joint_positions"]
            seed = [sim_q[i] for i in kin.movable[:ARM_JOINTS]]
            for pos_idx in positions:
                apple_pos = here if args.here else apple_grid[pos_idx]
                pregrasp[pos_idx] = pregrasp_q(kin, apple_pos, grasp_point, seed,
                                               args.leaf_pregrasp, args.leaf_pitch_deg)
                if pregrasp[pos_idx] is None:
                    print(f"[Trials] AVISO: sin pregrasp para la posición {pos_idx}: la hoja se ajusta "
                          "con el brazo en la pose inicial")
    # con qué punto se midió el error de agarre: compare_trials.py recalcula si cambió
    point_text = " ".join(f"{v:.4f}" for v in grasp_point)

    # --resume: (posición, ensayo) -> bloque de lo ya grabado por cada modelo
    for run in runs:
        run["done"] = {}
        if args.resume:
            with open(os.path.join(run["root"], "trials.csv"), newline="") as f:
                reader = csv.DictReader(f)
                run["fields"] = reader.fieldnames
                for r in reader:
                    key = (int(r["pos_idx"]), int(r["trial"]), r.get("leaf_cover_camera") or "")
                    run["done"][key] = r.get("block")
    if args.leaf_conditions and args.leaf_cover_camera:
        raise SystemExit("--leaf_conditions reemplaza a --leaf_cover_camera: usa solo uno")
    if leaf_mode:
        if not manual:
            raise SystemExit("--leaf_conditions / --leaf_cover_camera: solo en el robot real (en el sim, "
                             "--occlusion_targets)")
        for cam in filter(None, conds):
            if cam not in first_obs:
                raise SystemExit(f"--leaf_conditions {cam}: el servidor no tiene esa cámara")
            if not condition_runs(runs, cam, args.leaf_all_models, cameras_of):
                raise SystemExit(f"--leaf_conditions {cam}: ningún modelo usa esa cámara (--leaf_all_models los "
                                 "corre igual)")
            if "wrist" in cam:
                print("[Trials] AVISO: desde home la muñeca no ve el tomate; el panel no podrá medir la hoja")
        for cam in conds:
            names = [r["run_name"] for r in condition_runs(runs, cam, args.leaf_all_models, cameras_of)]
            print(f"[Trials] Condición {cam or 'sin hoja'}: {', '.join(names)}")
    if args.resume and targets != [None]:
        raise SystemExit("--resume no funciona con --occlusion_targets")
    if args.resume:
        # el bloque que tendría cada (posición, ensayo, condición) con estos argumentos
        expected = {(p, t, leaf_key(c)): b for b, (p, _, t, c) in enumerate(plan)}
        for run in runs:
            wrong = [key for key, blk in run["done"].items()
                     if key not in expected or (blk not in (None, "") and int(blk) != expected[key])]
            if wrong:
                raise SystemExit(f"--resume: {run['run_name']} tiene (posición, ensayo) {wrong[:5]} fuera de lugar "
                                 "con estos argumentos: pasa los mismos --positions, --trials_per_position y "
                                 "--leaf_conditions")
        left = sum(1 for p, _, t, c in plan for run in condition_runs(runs, c, args.leaf_all_models, cameras_of)
                   if (p, t, leaf_key(c)) not in run["done"])
        print(f"[Trials] Retomando {stamp}: {total - left} ensayos ya hechos, faltan {left}")

    with contextlib.ExitStack() as files:
        for run in runs:
            path = os.path.join(run["root"], "trials.csv")
            run["file"] = files.enter_context(open(path, "a" if args.resume else "w", newline=""))
            # al retomar se sigue con las columnas del archivo (las nuevas que no estén se pierden)
            names = run.get("fields") or fields
            missing = [c for c in fields if c not in names]
            if missing:
                print(f"[Trials] AVISO: {path} no tiene las columnas {missing}; no se guardan al retomar")
            run["writer"] = csv.DictWriter(run["file"], fieldnames=names, extrasaction="ignore")
            if not args.resume:
                run["writer"].writeheader()
        done = 0     # ensayos terminados o saltados (los descartados se repiten)
        stop = False
        try:
            last_place, skip_place = None, False
            for block, (pos_idx, target, trial, cover_cam) in enumerate(plan):
                apple_pos = here if args.here else apple_grid[pos_idx]
                # la misma hoja (sorteada por posición) en todos los niveles: solo cambia cuánto tapa
                leaf = None if target is None else {"leaf_dir": args.leaf_dir, "target": target,
                                                    "key": pos_idx, "seed": args.leaf_seed}
                if leaf is not None and args.leaf_camera:
                    leaf.update(cameras=[args.leaf_camera], reference_q=pregrasp.get(pos_idx))
                cond_runs = condition_runs(runs, cover_cam, args.leaf_all_models, cameras_of)
                if (pos_idx, target, trial) != last_place:
                    # posición × ensayo nueva: el tomate se pone una vez para todas sus condiciones
                    last_place, skip_place = (pos_idx, target, trial), False
                    first = True    # el primero que corre pone el tomate (al retomar puede no ser m = 0)
                if skip_place:      # el operador saltó esta posición: también sus otras condiciones
                    done += len(cond_runs)
                    continue
                k = block % len(cond_runs)
                order = cond_runs[k:] + cond_runs[:k]
                skip_round = False
                cond_text = ("" if not leaf_mode else
                             f", hoja en {cover_cam}" if cover_cam else ", sin hoja")
                for m, run in enumerate(order):
                    if (pos_idx, trial, leaf_key(cover_cam)) in run["done"]:   # --resume: ya grabado
                        done += 1
                        continue
                    agent, checkpoint, run_name, root = run["agent"], run["checkpoint"], run["run_name"], run["root"]
                    while True:   # se repite si el operador descarta el ensayo
                        n = done + 1
                        variation = (draw_variation(pos_idx * 100 + trial, list(base_cameras), ranges, args.variation_seed)
                                     if ranges else None)
                        where = "actual" if args.here else ""
                        level = "" if target is None else f", oclusión {target:g}%"
                        lower = ""
                        if args.lower_ab:   # A/B: pares sin bajar, impares bajando
                            agent.lower_before_cut_mm = args.lower_before_cut_mm if trial % 2 else 0.0
                            lower = f", bajar {agent.lower_before_cut_mm:g} mm antes de cortar"
                        model = f", modelo {m + 1}/{len(order)} {run_name}" if len(runs) > 1 else ""
                        print(f"\n[Trials] {n}/{total} — posición {where} {pos_idx} {apple_pos}{level}, ensayo {trial}"
                              f"{cond_text}{lower}{model}")
                        if manual:
                            call(robot, "stop_recording")
                            call(robot, "reset_robot")
                            place = (f"at grid position #{pos_idx} {tuple(apple_pos)}" if apple_pos
                                     else "where you want it")
                            variant = (f" (variant: lower {agent.lower_before_cut_mm:g} mm before the cut)"
                                       if args.lower_ab else "")
                            # con varios modelos el panel solo dice cuál de la ronda es, no su nombre
                            which = f" (model {m + 1}/{len(order)})" if len(runs) > 1 else ""
                            todo = ("place the tomato " + place if first else
                                    f"same position #{pos_idx}: put the tomato back if it moved or was cut")
                            # con hojas, el tomate y la hoja van en una sola pregunta, ya con el brazo en home
                            answer = "Start" if leaf_mode else ask_operator(
                                robot, f"Trial {n}/{total}{which}{variant}: {todo}, then press Start",
                                ["Start", "Skip", "Stop trials"], target_index=None if args.here else pos_idx,
                                target=apple_pos, grid=[list(map(float, p)) for p in apple_grid])
                            if answer == "Stop trials":
                                stop = True
                                break
                            if answer == "Skip":   # la posición del tomate es de toda la ronda
                                print("[Trials] Saltado por el operador"
                                      + (" (el resto de los modelos y condiciones de esta posición también)"
                                     if len(runs) > 1 or len(conds) > 1 else ""))
                                done += len(order) - m
                                skip_round = True
                                break
                            # el operador pudo mover el brazo o la cortadora mientras ponía el tomate: home y
                            # cortadora abierta antes de que la política reciba la primera observación
                            call(robot, "reset_robot")
                            if not open_pruner(robot):
                                answer = ask_operator(robot, "The pruner did not open (Recover? OpenRB?). Fix it, "
                                                      "then Start, or Stop trials", ["Start", "Stop trials"])
                                if answer == "Stop trials":
                                    stop = True
                                    break
                                call(robot, "reset_robot")
                                if not open_pruner(robot):
                                    print("[Trials] AVISO: la cortadora sigue sin abrir; el ensayo parte igual")
                            if leaf_mode:
                                leaf_cover = place_leaf_cover(robot, args, f"Trial {n}/{total}{which}{variant}",
                                                              f"{pos_idx}/{trial}", pos_idx, apple_pos, apple_grid,
                                                              cover_cam, tomato=todo)
                                if leaf_cover is None:
                                    stop = True
                                    break
                                if leaf_cover == "Skip":
                                    print("[Trials] Saltado por el operador (el resto de los modelos y "
                                          "condiciones de esta posición también)")
                                    done += len(order) - m
                                    skip_round = True
                                    break
                        if not (manual and leaf_mode):
                            leaf_cover = {}
                        metadata = {"pos_idx": pos_idx, "trial": trial, "apple_position": apple_pos,
                                    "condition": args.condition, **leaf_cover,
                                    "trial_seconds": args.trial_seconds, "manual": manual,
                                    "success_extra_seconds": args.success_extra_seconds if args.stop_on_success else None,
                                    "n_action_steps": agent.policy.config.n_action_steps,
                                    "inference_latency": args.inference_latency, "async_inference": args.async_inference,
                                    "waypoint_tolerance": args.waypoint_tolerance,
                                    "gripper_threshold": args.gripper_threshold,
                                    "hold_while_closing": args.hold_while_closing,
                                    "latch_closed": args.latch_closed,
                                    "close_when_cuttable": args.close_when_cuttable,
                                    "close_detector": args.close_detector,
                                    "detector_threshold": args.detector_threshold if args.close_detector else None,
                                    "detector_consecutive": args.detector_consecutive if args.close_detector else None,
                                    "lower_before_cut_mm": getattr(agent, "lower_before_cut_mm", 0.0),
                                    "lower_speed_mm_s": args.lower_speed_mm_s if args.lower_before_cut_mm else None,
                                    "waypoint_max_steps": args.waypoint_max_steps if args.waypoint_tolerance else None,
                                    "checkpoint": checkpoint, "run_name": run_name,
                                    "blank_cameras": list(args.blank_cameras),
                                    "color_shift": " ".join(f"{v:g}" for v in args.color_shift),
                                    "sharpen": " ".join(f"{v:g}" for v in args.sharpen),
                                    "background_leaf_dir": args.background_leaf_dir,
                                    "background_seed": args.background_seed if args.background_leaf_dir else None,
                                    "leaf_reference": "pregrasp" if pregrasp.get(pos_idx) else None,
                                    "leaf_pregrasp": args.leaf_pregrasp if pregrasp else None,
                                    "variation": variation,
                                    "variation_ranges": ranges.as_dict() if ranges else None}
                        result = run_trial(robot, agent, None if (args.here or manual) else apple_pos,
                                           args.trial_seconds, metadata, root, grasp_point,
                                           reset=not manual, measure_occlusion=not manual, leaf=leaf,
                                           stop_on_success=args.stop_on_success and not manual,
                                           success_extra_seconds=args.success_extra_seconds,
                                           blank_cameras=args.blank_cameras,
                                           color_shift=args.color_shift, sharpen=args.sharpen,
                                           background={"leaf_dir": args.background_leaf_dir,
                                                       "key": pos_idx * 100 + trial,
                                                       "seed": args.background_seed,
                                                       "n_min": args.background_n[0],
                                                       "n_max": args.background_n[1]}
                                           if args.background_leaf_dir else None,
                                           color_cameras=tuple(policy_cameras(agent)),
                                           track_camera=args.track_occlusion, track_every=args.track_every,
                                           variation=variation,
                                           hold_steps=0 if args.async_inference else latency_steps,
                                           end_after_closed_s=end_after_closed, stop_buttons=manual)
                        if result.pop("discarded"):
                            print(f"[Trials] Descartado por el operador durante el ensayo ({result['folder']}); "
                                  "se repite el ensayo")
                            continue
                        if manual:
                            call(robot, "stop_recording")
                            question = f"Trial {n}/{total} finished: result?"
                            if result["gripper_stuck"]:
                                print("[Trials] AVISO: la política ordenó cerrar y la cortadora no se movió")
                                question = (f"⚠ The policy commanded the cut at {result['close_command_s']:.1f} s "
                                            "but the pruner did not move (Recover? OpenRB?). Discard unless the "
                                            "trial should count. " + question)
                            options = ["Success", "Partial cut", "Fail", "Discard"] if args.lower_ab else \
                                ["Success", "Fail", "Discard"]
                            answer = ask_operator(robot, question, options)
                            if answer == "Discard":
                                print(f"[Trials] Descartado por el operador ({result['folder']}); "
                                      "se repite el ensayo")
                                continue
                            result["manual_success"] = int(answer == "Success")
                            if answer == "Success" and not args.lower_ab:
                                # qué pasó con el tomate (splatsim/utils/trials/cut_outcome.py); se puede
                                # dejar para después y marcar en review_recordings.py
                                how = ask_operator(
                                    robot, f"Trial {n}/{total} success: what happened to the tomato? Cut and "
                                    "held or fell; Uncut = gripped but not fully cut, for lack of torque on the "
                                    "peduncle alone or because it also bit the cable; Later = mark it in "
                                    "review_recordings.py", [*cut_outcome.OUTCOMES.values(), cut_outcome.LATER])
                                result["cut_outcome"] = cut_outcome.from_label(how) or ""
                            if args.lower_ab:
                                result["cut_result"] = {"Success": "yes", "Partial cut": "partial"}.get(answer, "no")
                                contact = ask_operator(robot, f"Trial {n}/{total}: did the pruner touch or push "
                                                       "the fruit?", ["No", "Touched", "Pushed"])
                                result["fruit_contact"] = contact.lower()
                                if contact == "Pushed":
                                    print("[Trials] AVISO: la cortadora empujó el fruto")
                        row = {"pos_idx": pos_idx, "trial": trial, **result, "grasp_point": point_text,
                               "trial_seconds": args.trial_seconds,
                               "success_extra_seconds": args.success_extra_seconds if args.stop_on_success else "",
                               "n_action_steps": agent.policy.config.n_action_steps,
                               "inference_latency": args.inference_latency, "async_inference": args.async_inference,
                               "noise_scheduler": agent.sampler[0], "num_inference_steps": agent.sampler[1]}
                        if args.waypoint_tolerance is not None:
                            row.update(waypoint_tolerance=args.waypoint_tolerance,
                                       waypoint_max_steps=args.waypoint_max_steps)
                        if args.gripper_threshold is not None:
                            row["gripper_threshold"] = args.gripper_threshold
                        if args.blank_cameras:
                            row["blank_cameras"] = " ".join(args.blank_cameras)
                        if apple_pos:
                            row.update(x=apple_pos[0], y=apple_pos[1], z=apple_pos[2])
                        if variation:
                            jit = np.array(list(variation["camera_jitter"].values())).reshape(-1, 6)
                            if variation.get("tomato_tilt"):
                                row.update(tomato_tilt_deg=round(np.degrees(variation["tomato_tilt"][0]), 1),
                                           tomato_tilt_azimuth_deg=round(np.degrees(variation["tomato_tilt"][1]), 1))
                            row.update(tomato_yaw_deg=round(np.degrees(variation["tomato_yaw"]), 1),
                                       camera_jitter_mm=round(float(np.abs(jit[:, :3]).max()) * 1000, 1),
                                       camera_jitter_deg=round(float(np.degrees(np.abs(jit[:, 3:]).max())), 2))
                        # cómo siguió el servidor los objetivos (position / interp / velocity / vtrack)
                        row["control_mode"] = robot.get_observations().get("control_mode", "")
                        # bloque (posición × ensayo × condición de hoja, en el orden en que se corrió) y lugar del
                        # modelo en él (1 = primero): con --models el orden rota de bloque en bloque; sirve para ver
                        # si el desgaste del tomate entre modelos del mismo bloque favorece a alguno. model_index:
                        # su lugar en --models (el panel lo usa para retomar en el mismo orden)
                        row.update(block=block, model_order=m + 1, model_index=runs.index(run),
                                   condition=args.condition, **leaf_cover)
                        run["writer"].writerow(row)
                        run["file"].flush()
                        if manual:
                            print(f"[Trials] {result['frames']} frames, resultado: {answer.lower()}")
                        else:
                            reached = ("" if result["time_to_success"] is None
                                       else f", éxito a los {result['time_to_success']:.1f} s")
                            print(f"[Trials] {result['frames']} frames, error de agarre final "
                                  f"{result['final_grasp_err']:.3f} m, mín {result['min_grasp_err']:.3f} m{reached}")
                        done += 1
                        first = False
                        break
                    if stop or skip_round:
                        break
                if skip_round:
                    skip_place = True
                if stop:
                    print("[Trials] Detenido por el operador")
                    break
        except KeyboardInterrupt:
            print("\n[Trials] Interrumpido.")
        finally:
            # socket nuevo: si Ctrl+C cortó un request a medias, el anterior queda inutilizable
            cleanup = ZMQClientRobot(port=args.robot_port, host=args.hostname)
            call(cleanup, "operator_prompt")     # quita una pregunta pendiente del panel
            call(cleanup, "stop_recording")
            call(cleanup, "reset_robot")

    for run in runs:
        print(f"\n[Trials] Resultados de {run['run_name']} en {run['root']}")


if __name__ == "__main__":
    main(tyro.cli(Args))
