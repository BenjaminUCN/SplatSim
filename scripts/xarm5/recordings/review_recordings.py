"""Revisa grabaciones de GELLO: trayectoria 3D del efector con gradiente inicio→fin, imágenes
por frame y selección de episodios (los descartados no entran a los datasets).

    python scripts/xarm5/recordings/review_recordings.py                      # carpetas de ~/data/bc_data
    python scripts/xarm5/recordings/review_recordings.py --root ~/data/bc_data --port 8081

Abre http://localhost:8081. No necesita el simulador.

Los .pkl traen las imágenes (≈7 MB cada uno), así que leer un episodio toma ~1-2 s. Las
trayectorias se guardan en caché (~/.cache/splatsim/trails/) y un hilo carga el resto de la
carpeta en segundo plano para poder mostrar todas a la vez.

La selección se guarda en <carpeta>/selection.yaml (splatsim/utils/data/episode_selection.py);
lerobot_conversion.py omite los episodios descartados.

Etiquetas de parada para el clasificador visual (splatsim/utils/data/stop_labels.py): en sim se
proponen solas con el error de agarre (configs/grasp_point.yaml); en la carpeta Stop labels se
aceptan, se corrigen ("válido desde este frame") o se excluyen, y quedan en
<carpeta>/stop_labels.yaml. Las grabaciones reales (sin posición del tomate) se etiquetan a mano.

Carpetas renderizadas con scripts/xarm5/recordings/render_recordings.py (traen render_info.yaml): se superpone la
trayectoria original de teleoperación (~30 Hz, naranja) a la remuestreada (puntos azules, un
punto por frame) y la carpeta Resampling compara ambas en el tiempo.

Renders cuyos PNG se borraron con scripts/xarm5/upkeep/prune_render_images.py (traen dataset_images.yaml): las imágenes
salen del dataset LeRobot convertido desde ellos (AV1, con pérdida); el resto funciona igual.

Ensayos cuyas imágenes se borraron con scripts/xarm5/upkeep/prune_trial_images.py (traen trial_images.yaml): cada
cuadro se vuelve a renderizar desde su .pkl al mostrarlo (splatsim/utils/data/sim_frames.py, necesita la GPU).

Ensayos de scripts/xarm5/trials/run_policy_trials.py (carpetas con trials.csv):
    python scripts/xarm5/recordings/review_recordings.py --root ~/data/policy_trials
Las corridas aparecen como "<fecha hora> · <modelo> · <éxitos>/<ensayos>", la más reciente primero. Folder
filters (splatsim/utils/trials/run_index.py) filtra el desplegable por fecha, tarea (agarre o corte), hoja,
muestreador y texto (palabras de la ruta o de los parámetros, p. ej. "a4j s2 -n4"); debajo se muestran los
parámetros de la corrida abierta (modelo, pasos de acción, IK, cámaras apagadas, umbral de la pinza, ...).
Cada episodio muestra su resultado (✓/✗, error mínimo, oclusión, posición) y la carpeta Trial filters filtra
por éxito, nivel de oclusión, fila z y posición de la grilla. En las corridas de corte, éxito = pedúnculo
cortado y sujeto (peduncle_held).
En los éxitos de ensayos reales (manual_success = 1), Cut outcome muestra qué pasó con el tomate (lo que
marcó el operador en run_policy_trials.py) y permite marcarlo o corregirlo: cortado y sujeto, cortado y
caído, o sin cortar del todo por falta de torque o por morder el cable (<corrida>/cut_outcomes.yaml,
splatsim/utils/trials/cut_outcome.py); el resumen de Trial filters los cuenta.
"""
import io
import hashlib
import os
import pickle
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import tyro
import viser
import yaml
from matplotlib import colormaps
from PIL import Image
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from splatsim.robots.station.urdf_view import xarm5_urdf_joints  # noqa: E402
from splatsim.utils.render.camera_setup import load_camera_setup  # noqa: E402
from splatsim.utils.paths import load_yaml  # noqa: E402
from splatsim.utils.data.episode_selection import load_discarded, save_discarded  # noqa: E402
from splatsim.utils.data.frame_video import open_frame, video_cameras  # noqa: E402
from splatsim.utils.data.dataset_frames import dataset_cameras  # noqa: E402
from splatsim.utils.data.sim_frames import sim_cameras  # noqa: E402
from splatsim.utils.viser_page import set_page_title  # noqa: E402
from splatsim.utils.trials.grasp_point import (  # noqa: E402
    GRASP_POINT_PATH,
    SUCCESS_RADIUS,
    grasp_error,
    gripper_center,
    load_demo_point,
    load_grasp_point,
    load_point_source,
    save_grasp_point,
    tomato_in_ee,
)
from splatsim.utils.trials import cut_outcome, run_index, trial_table  # noqa: E402
from splatsim.utils.scene.peduncle import CLOSED_FRACTION  # noqa: E402
from splatsim.utils.data.stop_labels import (  # noqa: E402
    VALID_RADIUS,
    auto_valid_from,
    episode_labels,
    load_stop_labels,
    save_stop_labels,
)

CACHE_DIR = Path("~/.cache/splatsim/trails").expanduser()
from splatsim.robots.xarm.config import APPLE_KEY  # noqa: E402
COLORMAP = "viridis"         # inicio (violeta) -> fin (amarillo)
PLAYBACK_FPS = 10
_IMG = re.compile(r"^(.+_rgb)_(\d+)\.png$")
# colores de la trayectoria por etiqueta de parada (paleta de referencia)
LABEL_COLORS = {1: (0, 131, 0), 0: (42, 120, 214), -1: (175, 175, 170)}
from splatsim.utils.paths import DATASETS_DIR, OBJECTS_CONFIG  # noqa: E402
ROBOT_COLOR = (0.82, 0.82, 0.8)   # "Show robot (URDF)": un color, para poder hacerlo translúcido
ROBOT_OPACITY = 0.5
from splatsim.utils.data.dataset_sources import RENDER_INFO_FILE  # noqa: E402
# comparación original / remuestreada (paleta de referencia: serie 1 azul, serie 2 naranja)
RESAMPLED_HEX, SOURCE_HEX = "#2a78d6", "#eb6834"
RESAMPLED_RGB, SOURCE_RGB = (42, 120, 214), (235, 104, 52)
# "Show grasp point": zona de éxito (verde con el tomate dentro), punto de agarre y centro de la pinza
ZONE_IN_RGB, ZONE_OUT_RGB = (0, 131, 0), (175, 175, 170)
GRASP_RGB, CENTER_RGB = (0, 131, 0), (42, 120, 214)


@dataclass
class Args:
    root: str = "~/data/bc_data"   # carpeta con carpetas de grabaciones (gello, gello_3plants, ...)
    port: int = 8081
    # robot de "Show robot (URDF)": su urdf_path en objects.yaml, o un URDF dado con --urdf
    robot_name: str = "xarm5_lite_plant_v3"
    urdf: str | None = None


def recording_folders(root: Path, depth: int = 2) -> list[str]:
    """Carpetas con episodios (subcarpetas con .pkl), como rutas relativas a root. Busca hasta `depth`
    niveles: las corridas de ensayos están en <modelo>/<fecha>/. No sigue enlaces simbólicos (las
    carpetas de comparisons/ apuntan a corridas que ya aparecen)."""
    found = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.is_symlink():
            continue
        children = [e for e in d.iterdir() if e.is_dir() and not e.is_symlink()]
        if any(any(e.glob("*.pkl")) for e in children):
            found.append(d.name)
        elif depth > 1:
            found += [f"{d.name}/{sub}" for sub in recording_folders(d, depth - 1)]
    return found


def _pkl_key(p: Path):
    return (0, int(p.stem), "") if p.stem.isdigit() else (1, 0, p.stem)


# ── datos de una carpeta ─────────────────────────────────────────────────────
class RecordingFolder:
    """Episodios de una carpeta y sus trayectorias (con caché en disco)."""

    def __init__(self, path: Path):
        self.path = path
        self.trials = trial_table.load_trials(path)   # {} si no es una corrida de run_policy_trials.py
        # ensayos reales exitosos: si el tomate quedó sujeto, se cayó o no se cortó del todo (cut_outcomes.yaml)
        # (columna cut_outcome que marcó el operador; cut_outcomes.yaml, lo corregido aquí, manda)
        self.outcomes = cut_outcome.load_outcomes(path) if self.trials else {}
        for name, row in self.trials.items():
            row["cut_outcome_csv"] = row.get("cut_outcome") or ""
            row["cut_outcome"] = self.outcomes.get(name, row["cut_outcome_csv"])
        self.episodes = sorted((d for d in path.iterdir() if d.is_dir() and any(d.glob("*.pkl"))),
                               key=lambda d: (not d.name.isdigit(), int(d.name) if d.name.isdigit() else 0, d.name))
        self.names = [d.name for d in self.episodes]
        self.discarded = load_discarded(path)
        self.stop_labels = load_stop_labels(path)
        try:
            self.grasp_point = load_grasp_point()
        except FileNotFoundError:
            self.grasp_point = None
            print(f"[Review] Falta {GRASP_POINT_PATH} (scripts/xarm5/scene/estimate_grasp_point.py): "
                  "sin etiquetas automáticas")
        key = hashlib.md5(str(path.resolve()).encode()).hexdigest()[:8]
        self._cache_path = CACHE_DIR / f"{path.name}-{key}.pkl"
        self._cache = self._load_cache()
        self._lock = threading.Lock()
        self._images = {}
        # carpeta renderizada desde grabaciones de solo estado: de dónde salió
        info_path = path / RENDER_INFO_FILE
        self.render_info = yaml.safe_load(info_path.read_text()) if info_path.exists() else None
        self._source = None

    @property
    def source(self) -> "RecordingFolder | None":
        """Carpeta original (teleoperación, solo estado) si esta es una renderizada."""
        if self._source is None and self.render_info:
            src = Path(self.render_info["source"])
            if src.is_dir():
                self._source = RecordingFolder(src)
        return self._source

    def _load_cache(self) -> dict:
        try:
            with open(self._cache_path, "rb") as f:
                return pickle.load(f)
        except (FileNotFoundError, EOFError, pickle.UnpicklingError):
            return {}

    def save_cache(self) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with self._lock:
            data = dict(self._cache)
        tmp = self._cache_path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(data, f)
        os.replace(tmp, self._cache_path)

    def cached(self, name: str) -> dict | None:
        """Trayectoria en caché si sigue vigente (misma fecha de modificación)."""
        with self._lock:
            entry = self._cache.get(name)
        ep = self.path / name
        if entry and entry["mtime"] == ep.stat().st_mtime and "cut_err" in entry:
            return entry
        return None

    def trail(self, name: str) -> dict:
        """Posición del efector, gripper y tomate por frame (lee los .pkl si no está en caché)."""
        entry = self.cached(name)
        if entry is not None:
            return entry
        ep = self.path / name
        ee, rpy, grip, t, apple, bad, src, joints = [], [], [], [], None, [], [], []
        cut_err, cuttable, cut = [], [], []   # escenas con pedúnculo (server.py: peduncle_*)
        for p in sorted(ep.glob("*.pkl"), key=_pkl_key):
            try:
                with open(p, "rb") as f:
                    obs = pickle.load(f)
            except Exception:  # noqa: BLE001  p.ej. un .pkl cortado al detener la grabación
                bad.append(p.name)
                continue
            ee.append(np.asarray(obs["state"][:3], dtype=float))
            rpy.append(np.asarray(obs["state"][3:6], dtype=float))
            grip.append(float(np.ravel(obs["state"])[6]) if len(obs["state"]) > 6 else 0.0)
            t.append(obs.get("sim_time", np.nan))
            joints.append(np.asarray(obs.get("joint_positions", np.full(6, np.nan)), dtype=float))
            if apple is None and obs.get(APPLE_KEY) is not None:
                apple = np.asarray(obs[APPLE_KEY], dtype=float)
            if "source_frames" in obs:
                src.append(obs["source_frames"])
            e = obs.get("peduncle_error")
            cut_err.append(np.nan if e is None else float(e))
            cuttable.append(bool(obs.get("peduncle_cuttable")))
            cut.append(bool(obs.get("peduncle_cut")))
        entry = {"mtime": ep.stat().st_mtime, "ee": np.array(ee).reshape(-1, 3),
                 "rpy": np.array(rpy).reshape(-1, 3),
                 "gripper": np.array(grip), "sim_time": np.array(t, dtype=float), "apple": apple,
                 "unreadable": bad,
                 "joints": np.array(joints).reshape(len(joints), -1),
                 # render_recordings.py: (frame i, frame i+1, peso) de la grabación original
                 "source_frames": np.array(src, dtype=float) if src else None,
                 # distancia (m) del filo al punto de corte; None sin pedúnculo en la escena
                 "cut_err": np.array(cut_err) if np.isfinite(cut_err).any() else None,
                 "cuttable": np.array(cuttable, dtype=bool), "peduncle_cut": np.array(cut, dtype=bool)}
        with self._lock:
            self._cache[name] = entry
        return entry

    def joints(self, name: str) -> np.ndarray:
        """joint_positions por frame; las entradas de caché anteriores no las tienen: se releen."""
        entry = self.trail(name)
        if "joints" not in entry:
            with self._lock:
                self._cache.pop(name, None)
            entry = self.trail(name)
            self.save_cache()
        return entry["joints"]

    def images(self, name: str) -> dict[str, list[Path]]:
        """Cámara -> imágenes del episodio en orden (una por frame, sirve para ambas numeraciones): rutas de PNG
        o, si la cámara está en video, un VideoFrames (splatsim/utils/data/frame_video.py)."""
        if name not in self._images:
            image_dir = next((self.path / name / d for d in ("image_1", "images")
                              if (self.path / name / d).is_dir()), None)
            per_cam = {}
            if image_dir is not None:
                for f in os.scandir(image_dir):
                    if m := _IMG.match(f.name):
                        per_cam.setdefault(m.group(1), []).append((int(m.group(2)), Path(f.path)))
            images = {cam: [p for _, p in sorted(files)] for cam, files in per_cam.items()}
            if image_dir is not None:             # cámaras empaquetadas en video (scripts/xarm5/upkeep/pack_trial_images.py)
                images.update(video_cameras(image_dir))
            if not images:   # render sin PNG (scripts/xarm5/upkeep/prune_render_images.py): cuadros del dataset LeRobot
                images = dataset_cameras(self.path, name)
            if not images:   # ensayo sin imágenes (scripts/xarm5/upkeep/prune_trial_images.py): se renderizan al verlas
                images = sim_cameras(self.path, name)
            self._images[name] = dict(sorted(images.items()))
        return self._images[name]

    def grasp_err(self, entry: dict) -> np.ndarray | None:
        """Error de agarre por frame (None si no hay tomate o punto de agarre)."""
        if entry["apple"] is None or self.grasp_point is None or not len(entry["ee"]):
            return None
        state = np.hstack([entry["ee"], entry["rpy"]])
        return grasp_error(state, entry["apple"], self.grasp_point)

    def labels(self, name: str, entry: dict) -> tuple[np.ndarray, str]:
        return episode_labels(len(entry["ee"]), self.stop_labels.get(name), self.grasp_err(entry))

    def set_stop_label(self, name: str, label: dict | None) -> None:
        if label is None:
            self.stop_labels.pop(name, None)
        else:
            self.stop_labels[name] = label
        save_stop_labels(self.path, self.stop_labels)

    def set_outcome(self, name: str, outcome: str | None) -> None:
        if outcome is None:      # vuelve a lo que marcó el operador en trials.csv (o a nada)
            self.outcomes.pop(name, None)
            if name in self.trials:
                self.trials[name]["cut_outcome"] = self.trials[name].get("cut_outcome_csv", "")
        else:
            self.outcomes[name] = outcome
            self.trials[name]["cut_outcome"] = outcome
        cut_outcome.save_outcomes(self.path, self.outcomes)

    def set_discarded(self, name: str, discarded: bool) -> None:
        (self.discarded.add if discarded else self.discarded.discard)(name)
        save_discarded(self.path, self.discarded)

    def delete(self, names) -> None:
        """Borra los episodios del disco (con sus imágenes), su descarte y su etiqueta de parada."""
        for name in names:
            shutil.rmtree(self.path / name)
            self.discarded.discard(name)
            self.stop_labels.pop(name, None)
            with self._lock:
                self._cache.pop(name, None)
            self._images.pop(name, None)
        save_discarded(self.path, self.discarded)
        save_stop_labels(self.path, self.stop_labels)
        self.save_cache()
        self.episodes = [d for d in self.episodes if d.name not in names]
        self.names = [d.name for d in self.episodes]


# ── app ──────────────────────────────────────────────────────────────────────
class Reviewer:
    def __init__(self, root: Path, port: int, urdf_path: str | None = None):
        self.root = root
        self.urdf_path = urdf_path
        self._robot = None            # RobotUrdfView, al marcar "Show robot (URDF)"
        self.folder: RecordingFolder | None = None
        self._runs: dict[str, run_index.RunInfo] = {}   # carpeta (relativa a root) -> fecha y parámetros
        self._folder_by_label: dict[str, str] = {}      # texto del desplegable -> carpeta
        self.episode: str | None = None
        self.trail_data: dict | None = None
        self.playing = False
        self._loader_gen = 0          # al cambiar de carpeta, el hilo de carga anterior se detiene
        self._loaded = 0
        self._need_background = False

        self._to_delete: list[str] = []   # episodios esperando confirmación para borrarse
        self._grasp_handles = {}          # "Show grasp point": zona, punto de agarre y centro de la pinza
        self._gripper_center = None       # en el marco del efector, desde la URDF (se calcula una vez)
        # carpeta Grasp point: el punto que se está editando (se aplica a la vista al instante y a
        # configs/grasp_point.yaml solo con Save); None = el del archivo
        self._edit_point = None
        self._edit_source = None
        self._gizmo = None
        self._ee_frame = None             # pose del efector en el frame actual (padre del gizmo)

        self.v = viser.ViserServer(port=port, label="Recordings review", verbose=False)
        set_page_title(self.v, "Recordings review")
        self.v.scene.add_frame("/world", axes_length=0.15, axes_radius=0.005)
        self.v.scene.add_grid("/ground", width=2.0, height=2.0, cell_size=0.1, section_size=0.5)
        self._build_gui()
        self.v.gui.main_panel.dock_right()
        self.v.gui.main_panel.set_width(380)
        shown = self._reindex()
        if shown:
            self.open_folder(shown[0])
        print(f"[Review] http://localhost:{port}")

    def _reindex(self) -> list[str]:
        """Vuelve a leer las carpetas (fecha y parámetros de cada corrida) y actualiza los filtros y el
        desplegable. Devuelve las carpetas que pasan los filtros, en el orden elegido."""
        t0 = time.monotonic()
        self._runs = {n: run_index.describe(self.root, n) for n in recording_folders(self.root)}
        infos = list(self._runs.values())
        for widget, options in ((self.run_date, run_index.date_options(infos)),
                                (self.run_sampler, run_index.sampler_options(infos))):
            value = widget.value
            widget.options = options
            widget.value = value if value in options else run_index.ALL
        has_runs = any(i.is_run for i in infos)
        for widget in (self.run_task, self.run_leaf, self.run_sampler):
            widget.visible = has_runs
        if time.monotonic() - t0 > 1.0:
            print(f"[Review] {len(infos)} carpetas indexadas en {time.monotonic() - t0:.1f} s")
        return self._update_folder_options()

    def _shown_folders(self) -> list[str]:
        infos = [i for i in self._runs.values() if run_index.matches(
            i, self.run_date.value, self.run_search.value, self.run_task.value, self.run_leaf.value,
            self.run_sampler.value)]
        return [i.path for i in run_index.ordered(infos, self.run_sort.value)]

    def _update_folder_options(self) -> list[str]:
        """Desplegable de carpetas con los filtros; la carpeta abierta queda arriba aunque no pase."""
        shown = self._shown_folders()
        current = self._folder_name()
        listed = shown if current is None or current in shown or current not in self._runs else [current, *shown]
        labels = [run_index.label(self._runs[n]) for n in listed]
        dup = {t for t in labels if labels.count(t) > 1}
        labels = [run_index.label(self._runs[n], short=False) if t in dup else t for n, t in zip(listed, labels)]
        if current is not None and current not in shown and current in listed:
            labels[0] = "(filtered out) " + labels[0]
        self._folder_by_label = dict(zip(labels, listed))
        self.folder_select.options = labels or ["-"]
        if current in listed:
            self.folder_select.value = labels[listed.index(current)]
        total = len(self._runs)
        self.run_count.content = (f"{len(shown)} of {total} folders" if len(shown) < total
                                  else f"{total} folders")
        return shown

    def _select_folder_label(self, label: str):
        name = self._folder_by_label.get(label)
        if name is not None and name != self._folder_name():
            self.open_folder(name)

    def _folder_name(self) -> str | None:
        """Nombre de la carpeta abierta en el desplegable (ruta relativa a --root)."""
        return self.folder.path.relative_to(self.root).as_posix() if self.folder is not None else None

    # ── GUI ──────────────────────────────────────────────────────────────────
    def _build_gui(self):
        gui = self.v.gui
        with gui.add_folder("Recordings"):
            with gui.add_folder("Folder filters"):
                self.run_search = gui.add_text(
                    "Search", "", hint="Words that must all appear in the folder path or the run's parameters "
                                       "(model, IK, blanked cameras...); -word excludes. E.g. a4j s2 -n4")
                self.run_date = gui.add_dropdown("Date", [run_index.ALL], hint="Day the run started")
                self.run_task = gui.add_dropdown(
                    "Task", list(run_index.TASKS),
                    hint="grasp / cut: policy trial runs (cut = scene with the peduncle); recordings: the rest")
                self.run_leaf = gui.add_dropdown("Leaf", list(run_index.LEAF),
                                                 hint="leaf: the run has trials with a leaf occluding the tomato")
                self.run_sampler = gui.add_dropdown("Sampler", [run_index.ALL],
                                                    hint="Diffusion sampler at evaluation (older runs didn't save it)")
                self.run_sort = gui.add_dropdown("Sort", list(run_index.SORTS))
                self.run_count = gui.add_markdown("")
            self.folder_select = gui.add_dropdown("Folder", ["-"])
            self.run_info = gui.add_markdown("")
            refresh = gui.add_button("Refresh", icon=viser.Icon.REFRESH,
                                     hint="Re-read the folders and open the newest episode "
                                          "(e.g. the one just recorded, to delete it)")
            self.load_progress = gui.add_progress_bar(0.0)
            self.load_status = gui.add_markdown("")
        self._build_dataset_gui()
        with gui.add_folder("Episode"):
            self.filter_select = gui.add_dropdown("Show", ["all", "kept", "discarded", "stop: unlabeled"],
                                                  initial_value="all")
            self.trials_folder = gui.add_folder("Trial filters")
            with self.trials_folder:
                self.trial_result = gui.add_dropdown("Result", list(trial_table.RESULTS),
                                                     hint=f"Success: min grasp error ≤ {SUCCESS_RADIUS * 100:.0f} cm; "
                                                          "cut runs: peduncle cut and held")
                self.trial_occlusion = gui.add_dropdown("Occlusion (%)", ["all"], hint="Target occlusion level")
                self.trial_z = gui.add_dropdown("Row z (m)", ["all"])
                self.trial_position = gui.add_dropdown("Position", ["all"], hint="Index in the grid")
                self.trial_summary = gui.add_markdown("")
            self.trials_folder.visible = False
            self.episode_select = gui.add_dropdown("Episode", ["-"])
            nav = gui.add_button_group("Navigate", ["◀ Prev", "Next ▶"])
            self.discard_box = gui.add_checkbox("Discard episode", False,
                                                hint="Excluded from datasets (selection.yaml)")
            self.outcome_select = gui.add_dropdown(
                "Cut outcome", [cut_outcome.UNSET, *cut_outcome.OUTCOMES.values()], visible=False,
                hint="Real successful trials only: what happened to the tomato (cut_outcomes.yaml)")
            delete = gui.add_button_group("Delete", ["This episode", "All discarded"])
            self.delete_info = gui.add_markdown("")
            self.delete_confirm = gui.add_button_group("Confirm", ["Delete from disk", "Cancel"],
                                                       visible=False)
            self.episode_info = gui.add_markdown("")
        with gui.add_folder("Stop labels"):
            self.stop_info = gui.add_markdown("")
            self.stop_plot = gui.add_uplot(
                (np.arange(2.0), np.zeros(2), np.zeros(2)),
                ({"label": "frame"},
                 {"label": "grasp error (cm)", "stroke": "#2a78d6", "width": 2},
                 {"label": f"in position ≤ {VALID_RADIUS * 100:.0f} cm", "stroke": "#008300",
                  "width": 1, "dash": [4, 3]}),
                height=170, aspect=2.0)
            self.cut_plot = gui.add_uplot(
                (np.arange(2.0), np.zeros(2), np.zeros(2)),
                ({"label": "frame"},
                 {"label": "blade → cut point (cm)", "stroke": "#2a78d6", "width": 2},
                 {"label": "pruner closed (%)", "stroke": "#eb6834", "width": 1, "dash": [4, 3], "scale": "%"}),
                scales={"x": {"time": False}, "%": {"auto": False, "range": (0, 100)}},
                axes=({}, {"label": "cm"}, {"scale": "%", "side": 1, "label": "%", "grid": {"show": False}}),
                height=170, aspect=2.0, visible=False)
            set1 = gui.add_button_group("Label", ["Accept auto", "Valid from this frame"])
            set2 = gui.add_button_group("Other", ["No valid frames", "Exclude", "Reset"])
        with gui.add_folder("Playback"):
            self.frame_slider = gui.add_slider("Frame", 0, 1, 1, 0)
            self.play_button = gui.add_button("Play", icon=viser.Icon.PLAYER_PLAY)
            self.frame_info = gui.add_markdown("")
        with gui.add_folder("View"):
            self.show_all = gui.add_checkbox("Show other trails", True)
            self.color_mode = gui.add_dropdown("Trail color", ["gradient", "stop label"],
                                               initial_value="gradient")
            self.show_robot = gui.add_checkbox(
                "Show robot (URDF)", False,
                hint="The robot at the playback frame, from the recorded joint_positions")
            self.robot_opacity = gui.add_slider("Robot opacity", 0.05, 1.0, 0.05, ROBOT_OPACITY,
                                                hint="Lower it to see the trail through the robot")
            self.show_grasp = gui.add_checkbox(
                "Show grasp point", True,
                hint=f"Success zone: {SUCCESS_RADIUS * 100:.0f} cm around the grasp point "
                     f"({GRASP_POINT_PATH}), green with the tomato inside; blue = center between the fingers")
            self.show_source = gui.add_checkbox(
                "Show source recording", True,
                hint="Rendered folders: original teleoperation trail (orange) and resampled frames (blue)")
            gui.add_markdown(f"Gradient: start → end (`{COLORMAP}`). Stop label: green = in position, "
                             "blue = not yet, gray = not used. Other trails: gray = kept, red = discarded; "
                             "trial runs: green = success")

        with gui.add_folder("Grasp point", expand_by_default=False):
            gui.add_markdown("Where the tomato's center must be in the end-effector frame for success "
                             f"(≤ {SUCCESS_RADIUS * 100:.0f} cm). Edits show here at once; **Save** "
                             f"writes `{GRASP_POINT_PATH}` (trials, stop labels, planner).")
            self.gp_info = gui.add_markdown("")
            self.gp_xyz = gui.add_vector3("Point (m)", (0.0, 0.0, 0.0), step=0.001,
                                          hint="In the end-effector frame (link_eef): z = along the tool")
            presets = gui.add_button_group("Set to", ["Gripper center", "Demos' end", "Tomato here"])
            self.gp_gizmo = gui.add_checkbox("Move with gizmo", False,
                                             hint="Drag the point in the 3D view (moves with the end effector)")
            gp_save = gui.add_button_group("File", ["Save", "Revert"])

        self.resample_folder = gui.add_folder("Resampling", expand_by_default=True)
        with self.resample_folder:
            self.resample_info = gui.add_markdown("")
            self.resample_plot = gui.add_image(np.full((8, 8, 3), 252, np.uint8), format="png")
        self.resample_folder.visible = False

        cams = gui.add_panel()
        self._cams_tab = cams.add_tab("Cameras", viser.Icon.CAMERA)
        with self._cams_tab:
            self.image_area = gui.add_markdown("")
        self.images = {}
        cams.dock_left()
        cams.set_width(340)

        self.folder_select.on_update(lambda e: e.client and self._select_folder_label(self.folder_select.value))
        for w in (self.run_search, self.run_date, self.run_task, self.run_leaf, self.run_sampler, self.run_sort):
            w.on_update(lambda e: e.client and self._update_folder_options())
        refresh.on_click(lambda _: self._refresh())
        self.filter_select.on_update(lambda e: e.client and self._refresh_episode_list())
        for w in (self.trial_result, self.trial_occlusion, self.trial_z, self.trial_position):
            w.on_update(lambda e: e.client and self._apply_trial_filters())
        self.episode_select.on_update(
            lambda e: e.client and self.open_episode(self.episode_select.value.split(" ")[0]))
        nav.on_click(lambda e: self._step_episode(-1 if e.target.value.startswith("◀") else 1))
        self.discard_box.on_update(lambda e: e.client and self._toggle_discard())
        self.outcome_select.on_update(lambda e: e.client and self._set_outcome())
        delete.on_click(lambda e: self._ask_delete(e.target.value))
        self.delete_confirm.on_click(lambda e: self._confirm_delete(e.target.value == "Delete from disk"))
        self.frame_slider.on_update(lambda _: self._show_frame(int(self.frame_slider.value)))
        self.play_button.on_click(lambda _: self._toggle_play())
        self.show_all.on_update(lambda _: self._draw_background())
        self.show_robot.on_update(lambda _: self._toggle_robot())
        self.show_grasp.on_update(lambda _: self._show_frame(int(self.frame_slider.value)))
        self.gp_xyz.on_update(lambda e: e.client and self._set_point(np.array(self.gp_xyz.value), "manual"))
        presets.on_click(lambda e: self._preset_point(e.target.value))
        self.gp_gizmo.on_update(lambda _: self._toggle_gizmo())
        gp_save.on_click(lambda e: self._save_point() if e.target.value == "Save" else self._revert_point())
        self.robot_opacity.on_update(
            lambda _: self._robot is not None and setattr(self._robot, "opacity", self.robot_opacity.value))
        self.color_mode.on_update(lambda _: self.trail_data is not None and self._draw_trail())
        self.show_source.on_update(lambda _: self.trail_data is not None and self._draw_source())
        set1.on_click(lambda e: self._stop_action(e.target.value))
        set2.on_click(lambda e: self._stop_action(e.target.value))

    # ── dataset LeRobot: renderizar (solo estado) y convertir ────────────────
    def _build_dataset_gui(self):
        gui = self.v.gui
        self._job = None              # proceso en curso (render o conversión)
        arrangements = list(load_camera_setup().get("arrangements") or {})
        with gui.add_folder("LeRobot dataset", expand_by_default=False):
            self.ds_info = gui.add_markdown("")
            self.render_folder = gui.add_folder("Render (state-only recordings)")
            with self.render_folder:
                self.render_fps = gui.add_number("Render fps", 10, min=1, max=60, step=1)
                self.render_cams = gui.add_dropdown("Render cameras", ["all", *arrangements],
                                                    initial_value="all")
                render = gui.add_button("Render", color="blue")
            self.convert_folder = gui.add_folder("Convert")
            with self.convert_folder:
                self.conv_out = gui.add_text("Output folder", DATASETS_DIR)
                self.conv_fps = gui.add_number("fps", 10, min=1, max=60, step=1,
                                               hint="Must be the recordings' rate (and the policy's --hz)")
                self.conv_cams = gui.add_text("Cameras", "", hint="Space-separated; empty = all")
                self.conv_suffix = gui.add_text("Name suffix", "", hint="Dataset name ends in it; empty = date")
                self.conv_discarded = gui.add_checkbox("Include discarded", False)
                self.conv_push = gui.add_checkbox("Push to Hub", False, hint="Push the dataset to the Hugging Face Hub")
                self.conv_registry = gui.add_checkbox("Update registry", True,
                                                      hint="Run build_registry.py afterwards (Reload Registry in the robot panel)")
                convert = gui.add_button("Convert", color="green")
            self.job_progress = gui.add_progress_bar(0.0, visible=False)
            self.job_status = gui.add_markdown("")
        render.on_click(lambda _: self._start_render())
        convert.on_click(lambda _: self._start_convert())

    def _folder_kind(self) -> tuple[str, list[str]]:
        """("images" | "state" | "empty", cámaras) según el primer episodio no descartado."""
        f = self.folder
        names = [n for n in f.names if n not in f.discarded] or f.names
        if not names:
            return "empty", []
        cams = list(f.images(names[0]))
        return ("images" if cams else "state"), cams

    def _show_dataset(self, reset_fields: bool = True):
        """reset_fields: proponer fps y cámaras de la carpeta (al abrirla, no al descartar)."""
        f = self.folder
        kind, cams = self._folder_kind()
        kept = len(f.names) - len(f.discarded)
        if kind == "state":
            self.ds_info.content = (f"{kept} kept episodes, **state only** (`sim_clock=realtime`): "
                                    "render them at a fixed rate first")
        elif kind == "images":
            fps = (f.render_info or {}).get("fps")
            self.ds_info.content = (f"{kept} kept episodes, cameras {', '.join(cams)}"
                                    + (f"; rendered at {fps} fps" if fps else ""))
            if reset_fields:
                if fps:
                    self.conv_fps.value = fps
                self.conv_cams.value = " ".join(cams)
        else:
            self.ds_info.content = "No episodes"
        self.render_folder.visible = kind == "state"
        self.convert_folder.visible = kind == "images"

    def _start_render(self):
        if self._job is not None:
            return
        fps = int(self.render_fps.value)
        cmd = ["scripts/xarm5/recordings/render_recordings.py", str(self.folder.path), "--fps", str(fps)]
        if self.render_cams.value != "all":
            cmd += ["--arrangement", self.render_cams.value]
        out = f"{self.folder.path.name}_{fps}hz"
        self._run_job("Rendering", [cmd], on_done=lambda: self._open_new_folder(out))

    def _start_convert(self):
        if self._job is not None:
            return
        suffix = self.conv_suffix.value.strip() or datetime.now().strftime("%y%m%d_%H%M")
        if not re.fullmatch(r"[\w.-]+", suffix):
            self.job_status.content = "**Name suffix**: letters, digits, `_`, `-` or `.`"
            return
        cmd = ["splatsim/utils/data/lerobot_conversion.py", "--input_dir", str(self.folder.path),
               "--output_dir", os.path.expanduser(self.conv_out.value.strip() or DATASETS_DIR),
               "--fps", str(int(self.conv_fps.value)), "--repo_suffix", suffix]
        if self.conv_cams.value.split():
            cmd += ["--cameras", *self.conv_cams.value.split()]
        if self.conv_discarded.value:
            cmd.append("--ignore_selection")
        if not self.conv_push.value:
            cmd.append("--no_push")
        steps = [cmd]
        if self.conv_registry.value:
            steps.append(["scripts/xarm5/dataset/build_registry.py"])
        self._run_job("Converting", steps)

    def _run_job(self, what: str, steps: list[list[str]], on_done=None):
        """Corre los pasos en orden en otro proceso, con el avance (x/y) en la barra."""
        self._job = True
        self.job_progress.value, self.job_progress.visible = 0.0, True
        self.job_status.content = f"{what} `{self.folder.path.name}`..."

        def run():
            last = ""
            for i, args in enumerate(steps):
                name = Path(args[0]).name
                proc = subprocess.Popen([sys.executable, "-u", *args], cwd=REPO_ROOT, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                buf = b""
                while chunk := proc.stdout.read1(4096):
                    sys.stdout.write(chunk.decode(errors="replace"))
                    buf = (buf + chunk)[-4096:]
                    lines = [ln for ln in re.split(rb"[\r\n]", buf) if ln.strip()]
                    if not lines:
                        continue
                    last = lines[-1].decode(errors="replace").strip()
                    # tqdm del convertidor ("3/20") o "[3/20]" de render_recordings.py
                    if m := re.search(r"(\d+)/(\d+)", last):
                        done, total = int(m.group(1)), int(m.group(2))
                        self.job_progress.value = 100.0 * (i + done / max(total, 1)) / len(steps)
                    self.job_status.content = f"{what}: `{name}` — {last[-120:]}"
                if proc.wait() != 0:
                    self.job_status.content = (f"**{name} failed** (code {proc.returncode}): "
                                               f"{last[-200:]} — see the terminal")
                    break
            else:
                self.job_progress.value = 100.0
                self.job_status.content = f"**Done**: {last[-200:]}"
                if on_done:
                    on_done()
            self._job = None

        threading.Thread(target=run, daemon=True).start()

    def _open_new_folder(self, name: str):
        self._reindex()
        if name in self._runs:
            self.open_folder(name)
            self.job_status.content = f"**Rendered** into `{name}`, now open: review it and Convert"

    # ── carpeta ──────────────────────────────────────────────────────────────
    def _refresh(self):
        """Vuelve a leer las carpetas y la actual (episodios nuevos o borrados afuera) y abre el
        último episodio."""
        shown = self._reindex()
        name = self._folder_name()
        if name not in self._runs:
            name = shown[0] if shown else None
        if name is None:
            self.episode_select.options = ["-"]
            return
        self.open_folder(name, newest=True)
        self.load_status.content = f"Refreshed: {len(self.folder.names)} episodes"

    def open_folder(self, name: str, newest: bool = False):
        self.folder = RecordingFolder(self.root / name)
        if self._edit_point is not None:     # el punto en edición sigue al cambiar de carpeta
            self.folder.grasp_point = self._edit_point
        elif self.folder.grasp_point is not None:
            self._show_point_fields(self.folder.grasp_point, load_point_source())
        if name not in self._runs:
            self._runs[name] = run_index.describe(self.root, name)
        self._update_folder_options()
        self.run_info.content = run_index.details(self._runs[name])
        self._setup_trial_filters()
        self._refresh_episode_list()
        visible = self._visible_names()
        if visible:
            self.open_episode(visible[-1 if newest else 0])
        self._loader_gen += 1
        threading.Thread(target=self._load_all, args=(self.folder, self._loader_gen), daemon=True).start()
        self._show_dataset()

    def _load_all(self, folder: RecordingFolder, gen: int):
        """Hilo: carga (y guarda en caché) todas las trayectorias de la carpeta."""
        t0 = time.monotonic()
        for i, name in enumerate(folder.names):
            if gen != self._loader_gen:
                return
            fresh = folder.cached(name) is None
            try:
                folder.trail(name)
            except Exception as e:  # noqa: BLE001  un episodio roto no detiene la carga del resto
                print(f"[Review] {folder.path.name}/{name}: {type(e).__name__}: {e}")
            self._loaded = i + 1
            if fresh and (i + 1) % 10 == 0:
                folder.save_cache()
            self._need_background = True
        folder.save_cache()
        print(f"[Review] {folder.path.name}: {len(folder.names)} trayectorias en {time.monotonic() - t0:.0f} s")

    def _setup_trial_filters(self):
        """Carpeta Trial filters: solo en corridas con trials.csv, con los valores de esa corrida."""
        rows = self.folder.trials
        self.trials_folder.visible = bool(rows)
        self.trial_result.value = "all"
        for widget, column in ((self.trial_occlusion, "occlusion_target"), (self.trial_z, "z"),
                               (self.trial_position, "pos_idx")):
            widget.options = trial_table.options(rows, column)
            widget.value = "all"

    def _apply_trial_filters(self):
        self._refresh_episode_list()
        visible = self._visible_names()
        if visible and self.episode not in visible:
            self.open_episode(visible[0])
        self._draw_background()

    def _visible_names(self) -> list[str]:
        f, mode = self.folder, self.filter_select.value
        if mode == "kept":
            names = [n for n in f.names if n not in f.discarded]
        elif mode == "discarded":
            names = [n for n in f.names if n in f.discarded]
        elif mode == "stop: unlabeled":
            names = [n for n in f.names if n not in f.stop_labels and n not in f.discarded]
        else:
            names = list(f.names)
        if not f.trials:
            return names
        return [n for n in names if trial_table.matches(
            f.trials.get(n), self.trial_result.value, self.trial_occlusion.value, self.trial_z.value,
            self.trial_position.value)]

    def _label(self, name: str) -> str:
        entry = self.folder.cached(name)
        frames = f" · {len(entry['ee'])} fr" if entry else ""
        broken = " · ⚠" if entry and entry.get("unreadable") else ""
        manual = self.folder.stop_labels.get(name)
        stop = (" · ⊘" if manual.get("exclude") else " · ✓") if manual else ""
        row = self.folder.trials.get(name)
        trial = f" · {trial_table.short_label(row)}" if row else ""
        return f"{name}{trial}{frames}{broken}{stop}" + (" · discarded" if name in self.folder.discarded else "")

    def _refresh_episode_list(self):
        names = self._visible_names()
        options = [self._label(n) for n in names] or ["-"]
        rows = [self.folder.trials[n] for n in names if n in self.folder.trials]
        if self.folder.trials:
            wins = sum(1 for r in rows if r["success"])
            self.trial_summary.content = (f"{len(names)} of {len(self.folder.trials)} trials shown · "
                                          f"{wins}/{len(rows)} successes" if rows else "No trial matches")
            marked = [r.get("cut_outcome") or None for r in rows if cut_outcome.applies(r)]
            if marked:
                counts = " · ".join(f"{cut_outcome.SHORT[key]} {marked.count(key)}" for key in cut_outcome.OUTCOMES)
                self.trial_summary.content += (f"  \nsuccesses: {counts} · unmarked "
                                               f"{sum(m is None for m in marked)}")
        self.episode_select.options = options
        if self.episode in names:
            self.episode_select.value = options[names.index(self.episode)]

    # ── episodio ─────────────────────────────────────────────────────────────
    def open_episode(self, name: str):
        if self.folder is None or name not in self.folder.names:
            return
        self.playing = False
        self.play_button.label = "Play"
        self.episode = name
        self.trail_data = self.folder.trail(name)
        self.discard_box.value = name in self.folder.discarded
        row = self.folder.trials.get(name)
        self.outcome_select.visible = cut_outcome.applies(row)
        self.outcome_select.value = cut_outcome.label((row or {}).get("cut_outcome"))
        self._refresh_episode_list()
        self._draw_trail()
        self._build_image_widgets()
        n = len(self.trail_data["ee"])
        self.frame_slider.max = max(n - 1, 1)
        self.frame_slider.value = 0
        self._show_frame(0)
        self._show_info()
        self._show_stop()
        self._draw_background()
        self._draw_source()
        self._show_resampling()

    def _step_episode(self, delta: int):
        names = self._visible_names()
        if not names:
            return
        i = names.index(self.episode) if self.episode in names else -1
        self.open_episode(names[(i + delta) % len(names)])

    def _set_outcome(self):
        row = self.folder.trials.get(self.episode)
        if not cut_outcome.applies(row):
            return
        self.folder.set_outcome(self.episode, cut_outcome.from_label(self.outcome_select.value))
        self._refresh_episode_list()
        self._show_info()

    def _toggle_discard(self):
        self.folder.set_discarded(self.episode, self.discard_box.value)
        self._show_dataset(reset_fields=False)
        self._refresh_episode_list()
        self._show_info()
        self._draw_background()

    def _ask_delete(self, which: str):
        """Primer paso del borrado: muestra qué se borrará y pide confirmar."""
        if self.folder is None:
            return
        f = self.folder
        names = [self.episode] if which == "This episode" else [n for n in f.names if n in f.discarded]
        names = [n for n in names if n in f.names]
        if not names:
            self.delete_info.content = "No discarded episodes in this folder"
            self.delete_confirm.visible = False
            return
        self._to_delete = names
        shown = ", ".join(names[:12]) + (f" … ({len(names)})" if len(names) > 12 else "")
        self.delete_info.content = (f"**Delete {shown} from `{f.path}`?** The episode folders and "
                                    "their images are removed: this cannot be undone")
        self.delete_confirm.visible = True

    def _confirm_delete(self, confirmed: bool):
        names, self._to_delete = self._to_delete, []
        self.delete_confirm.visible = False
        if not confirmed or not names or self.folder is None:
            self.delete_info.content = ""
            return
        f = self.folder
        # después se abre el siguiente episodio visible que siga existiendo
        visible = self._visible_names()
        i = visible.index(self.episode) if self.episode in visible else 0
        after = [n for n in visible[i:] + visible[:i] if n not in names]
        f.delete(names)
        print(f"[Review] Borrados de {f.path}: {', '.join(names)}")
        self.delete_info.content = f"Deleted {len(names)} episode{'s' * (len(names) > 1)}: {', '.join(names[:12])}"
        if not f.names:
            self._reindex()
            self.episode, self.trail_data = None, None
            self.episode_select.options = ["-"]
            self.episode_info.content = f"`{f.path}` has no episodes left"
            self._show_dataset(reset_fields=False)
            return
        self.open_episode(after[0] if after else f.names[0])
        self._show_dataset(reset_fields=False)
        self._draw_background()

    def _stop_action(self, action: str):
        f, d, name = self.folder, self.trail_data, self.episode
        if d is None:
            return
        if action == "Accept auto":
            err = f.grasp_err(d)
            if err is None:
                self.stop_info.content = "**No automatic label** (no tomato position): set it by hand"
                return
            f.set_stop_label(name, {"valid_from": auto_valid_from(err)})
        elif action == "Valid from this frame":
            f.set_stop_label(name, {"valid_from": int(self.frame_slider.value)})
        elif action == "No valid frames":
            f.set_stop_label(name, {"valid_from": None})
        elif action == "Exclude":
            f.set_stop_label(name, {"exclude": True})
        elif action == "Reset":
            f.set_stop_label(name, None)
        self._refresh_episode_list()
        self._show_stop()
        self._draw_trail()

    def _show_stop(self):
        f, d = self.folder, self.trail_data
        n = len(d["ee"])
        labels, source = f.labels(self.episode, d)
        err = f.grasp_err(d)
        manual = f.stop_labels.get(self.episode)
        if source == "excluded":
            head = "**excluded** from the classifier dataset"
        elif source == "none":
            head = "no label yet (no tomato position): set **Valid from this frame** or **No valid frames**"
        else:
            vf = manual["valid_from"] if source == "manual" else auto_valid_from(err)
            where = f"valid from frame **{vf}**" if vf is not None else "**no valid frames**"
            head = f"{'**manual**' if source == 'manual' else 'auto (not reviewed)'}: {where}"
        counts = f"{(labels == 1).sum()} in position · {(labels == 0).sum()} not · {(labels == -1).sum()} unused"
        lines = [head, counts]
        cut = d.get("cut_err")
        if cut is not None:   # corrida de corte: el filo al punto de corte en vez del error de agarre
            lines.append(self._cut_summary(d))
        elif err is not None:
            lines.append(f"grasp error: last frame {err[-1] * 100:.1f} cm, min {err.min() * 100:.1f} cm")
            if source == "manual" and manual.get("valid_from") is not None and \
                    err[manual["valid_from"]:].max() > 2 * VALID_RADIUS:
                lines.append("⚠ the arm is > 6 cm from the grasp point after valid_from")
        done = sum(1 for n_ in f.names if n_ in f.stop_labels)
        lines.append(f"folder: {done}/{len(f.names)} episodes labeled by hand")
        x = np.arange(n, dtype=float)
        self.stop_plot.visible, self.cut_plot.visible = cut is None, cut is not None
        if cut is not None:
            self.cut_plot.data = (x, np.nan_to_num(cut, nan=0.0) * 100, np.clip(d["gripper"], 0, 1) * 100)
        else:
            y = err * 100 if err is not None else np.zeros(n)
            self.stop_plot.data = (x, y, np.full(n, VALID_RADIUS * 100))
        self.stop_info.content = "  \n".join(lines)

    @staticmethod
    def _cut_summary(d: dict) -> str:
        """Resumen del corte: el filo al punto de corte (mínimo y al cerrar), cuándo se podía cortar y si cortó."""
        cut, frames = d["cut_err"], np.flatnonzero
        closed = frames(d["gripper"] >= CLOSED_FRACTION)
        at_closed = (f", when closed (frame {closed[0]}) {cut[closed[0]] * 100:.1f} cm"
                     if len(closed) and np.isfinite(cut[closed[0]]) else ", never closed")
        ok = frames(d["cuttable"])
        when = f"frames {ok[0]}–{ok[-1]} ({len(ok)})" if len(ok) else "never"
        done = frames(d["peduncle_cut"])
        return (f"blade → cut point: min {np.nanmin(cut) * 100:.1f} cm{at_closed}  \n"
                f"cuttable: {when} · peduncle {'cut at frame ' + str(done[0]) if len(done) else 'not cut'}")

    def _show_info(self):
        d, f = self.trail_data, self.folder
        n = len(d["ee"])
        lines = [f"**{self.episode}** — {n} frames"]
        t = d["sim_time"]
        if np.isfinite(t).all() and n > 1:
            lines[0] += f", {t[-1] - t[0]:.1f} s (dt {np.median(np.diff(t)):.3f})"
        if d["apple"] is not None:
            dist = np.linalg.norm(d["ee"] - d["apple"], axis=1)
            lines.append(f"EE–tomato: final {dist[-1]:.3f} m, min {dist.min():.3f} m (frame {dist.argmin()})")
        g = d["gripper"]
        if g.max() - g.min() > 0.1:
            lines.append(f"gripper {g[0]:.2f} → {g[-1]:.2f}")
        if d.get("unreadable"):
            lines.append(f"**⚠ unreadable files:** {', '.join(d['unreadable'])} (skipped)")
        if self.episode in f.trials:
            lines[1:1] = trial_table.details(f.trials[self.episode])
        kept = len(f.names) - len(f.discarded)
        lines.append(f"folder: {kept} kept, {len(f.discarded)} discarded of {len(f.names)}")
        self.episode_info.content = "  \n".join(lines)

    # ── dibujo ───────────────────────────────────────────────────────────────
    def _draw_trail(self):
        d = self.trail_data
        ee = d["ee"]
        if len(ee) >= 2:
            if self.color_mode.value == "stop label":
                labels, _ = self.folder.labels(self.episode, d)
                c = np.array([LABEL_COLORS[int(v)] for v in labels], np.uint8)
            else:
                c = (colormaps[COLORMAP](np.linspace(0, 1, len(ee)))[:, :3] * 255).astype(np.uint8)
            points = np.stack([ee[:-1], ee[1:]], axis=1)
            colors = np.stack([c[:-1], c[1:]], axis=1)
            self.v.scene.add_line_segments("/trail", points, colors, thickness=3, thickness_units="screen")
            self.v.scene.add_icosphere("/trail_start", radius=0.01, color=tuple(int(x) for x in c[0]), position=ee[0])
            self.v.scene.add_icosphere("/trail_end", radius=0.01, color=tuple(int(x) for x in c[-1]), position=ee[-1])
        if d["apple"] is not None:
            self.v.scene.add_icosphere("/tomato", radius=0.03, color=(220, 40, 30), opacity=0.7,
                                       position=d["apple"])
        self._ee_marker = self.v.scene.add_icosphere("/ee", radius=0.012, color=(255, 255, 255),
                                                     position=ee[0])
        self._draw_grasp()

    def _draw_grasp(self):
        """Zona de éxito, punto de agarre y centro de la pinza (las mueve _show_frame)."""
        if self._gripper_center is None and self.urdf_path and os.path.exists(self.urdf_path):
            try:
                self._gripper_center = gripper_center(self.urdf_path)
            except Exception as e:  # noqa: BLE001  sin el centro igual se ve la zona de éxito
                print(f"[Review] No se pudo calcular el centro de la pinza: {e}")
                self._gripper_center = False
        add = self.v.scene.add_icosphere
        h = {}
        if self.folder.grasp_point is not None:
            h["zone"] = add("/grasp/zone", radius=SUCCESS_RADIUS, color=ZONE_OUT_RGB, opacity=0.25)
            h["point"] = add("/grasp/point", radius=0.006, color=GRASP_RGB)
        if self._gripper_center is not None and self._gripper_center is not False:
            h["center"] = add("/grasp/center", radius=0.006, color=CENTER_RGB)
        self._grasp_handles = h

    # ── edición del punto de agarre ─────────────────────────────────────────
    def _show_point_fields(self, point, source: str):
        point = np.asarray(point, dtype=float) + 0.0     # sin -0.0
        self.gp_xyz.value = tuple(float(v) for v in point)
        saved = load_grasp_point() if os.path.exists(GRASP_POINT_PATH) else None
        state = ("saved" if saved is not None and np.allclose(saved, point, atol=5e-5)
                 else "**not saved**")
        self.gp_info.content = (f"`[{point[0]:.4f}, {point[1]:.4f}, {point[2]:.4f}]` · {source} · {state}")
        if self._gizmo is not None and self._gizmo.visible:
            self._gizmo.position = tuple(float(v) for v in point)

    def _set_point(self, point, source: str):
        """Usa point en la vista (zona, error del frame, etiquetas automáticas) sin guardarlo."""
        point = np.asarray(point, dtype=float)
        self._edit_point, self._edit_source = point, source
        if self.folder is not None:
            self.folder.grasp_point = point
        self._show_point_fields(point, source)
        if self.trail_data is not None:
            self._show_frame(int(self.frame_slider.value))
            self._show_stop()
            if self.color_mode.value == "stop label":
                self._draw_trail()

    def _preset_point(self, which: str):
        if which == "Gripper center":
            if self._gripper_center is None or self._gripper_center is False:
                self.gp_info.content = "**No URDF** to compute the gripper center (--urdf or --robot_name)"
                return
            self._set_point(self._gripper_center, "gripper_center")
        elif which == "Demos' end":
            point = load_demo_point() if os.path.exists(GRASP_POINT_PATH) else None
            if point is None:
                self.gp_info.content = f"**No demo_point** in `{GRASP_POINT_PATH}` (estimate_grasp_point.py)"
                return
            self._set_point(point, "demos")
        else:                    # donde está el tomate en el frame actual
            d = self.trail_data
            if d is None or d["apple"] is None:
                self.gp_info.content = "**This episode has no tomato position**"
                return
            k = min(int(self.frame_slider.value), len(d["ee"]) - 1)
            state = np.concatenate([d["ee"][k], d["rpy"][k]])
            self._set_point(tomato_in_ee(state, d["apple"]), f"manual (tomato at {self.episode}, frame {k})")

    def _toggle_gizmo(self):
        if self._ee_frame is None:
            self._ee_frame = self.v.scene.add_frame("/ee_frame", show_axes=False)
        if self._gizmo is None:
            point = self._edit_point if self._edit_point is not None else self.folder.grasp_point
            self._gizmo = self.v.scene.add_transform_controls(
                "/ee_frame/gizmo", scale=0.08, disable_rotations=True,
                position=tuple(float(v) for v in point))

            @self._gizmo.on_update
            def _(_):
                self._set_point(np.array(self._gizmo.position), "manual")
        self._gizmo.visible = self.gp_gizmo.value
        if self.trail_data is not None:
            self._show_frame(int(self.frame_slider.value))

    def _save_point(self):
        point = self._edit_point if self._edit_point is not None else self.folder.grasp_point
        source = self._edit_source or load_point_source()
        save_grasp_point(point, source.split(" ")[0])
        self._edit_point = None          # ahora el del archivo es este
        self._show_point_fields(point, source)
        print(f"[Review] Punto de agarre {np.round(point, 4).tolist()} ({source}) → {GRASP_POINT_PATH}")

    def _revert_point(self):
        point = load_grasp_point()
        self._edit_point = None
        if self.folder is not None:
            self.folder.grasp_point = point
        self._set_point(point, load_point_source())
        self._edit_point = None

    def _update_grasp(self, k: int):
        """Mueve los marcadores al efector del frame k y escribe los errores del frame."""
        d, h = self.trail_data, self._grasp_handles
        show = self.show_grasp.value
        for handle in h.values():
            handle.visible = show
        lines = []
        rot_k = Rotation.from_euler("xyz", d["rpy"][k])             # como getEulerFromQuaternion
        rot = rot_k.as_matrix()
        if self._ee_frame is not None:   # el gizmo es hijo de este frame: se mueve con el efector
            x, y, z, w = rot_k.as_quat()
            self._ee_frame.position, self._ee_frame.wxyz = d["ee"][k], (w, x, y, z)
        for key, local in (("point", self.folder.grasp_point), ("center", self._gripper_center)):
            if key in h:
                h[key].position = d["ee"][k] + rot @ local
        if "zone" in h:
            h["zone"].position = h["point"].position
        if d["apple"] is not None:
            if "point" in h:
                err = float(np.linalg.norm(rot.T @ (d["apple"] - d["ee"][k]) - self.folder.grasp_point))
                inside = err <= SUCCESS_RADIUS
                h["zone"].color = ZONE_IN_RGB if inside else ZONE_OUT_RGB
                lines.append(f"grasp error {err * 100:.1f} cm ({'success' if inside else 'out'}, "
                             f"≤ {SUCCESS_RADIUS * 100:.0f} cm)")
            if "center" in h:
                dist = np.linalg.norm(d["apple"] - h["center"].position)
                lines.append(f"tomato–gripper center {dist * 100:.1f} cm")
        if d.get("cut_err") is not None and np.isfinite(d["cut_err"][k]):
            state = "cut" if d["peduncle_cut"][k] else "cuttable" if d["cuttable"][k] else "not cuttable"
            lines.append(f"blade → cut point {d['cut_err'][k] * 100:.1f} cm ({state})")
        self.frame_info.content = "  \n".join(lines)

    def _source_trail(self) -> dict | None:
        """Trayectoria original del episodio actual (carpetas renderizadas)."""
        src = self.folder.source if self.folder else None
        if src is None or self.episode not in src.names:
            return None
        return src.trail(self.episode)

    def _draw_source(self):
        """Original (línea y muestras naranjas) y frames remuestreados (puntos azules)."""
        source = self._source_trail() if self.show_source.value else None
        if source is None or len(source["ee"]) < 2:
            for name in ("/source", "/source_samples", "/resampled_samples"):
                self.v.scene.add_point_cloud(name, np.zeros((0, 3)), colors=(0, 0, 0), point_size=0.001)
            return
        ee_s = source["ee"]
        self.v.scene.add_line_segments("/source", np.stack([ee_s[:-1], ee_s[1:]], axis=1), SOURCE_RGB,
                                       thickness=1.5, thickness_units="screen")
        self.v.scene.add_point_cloud("/source_samples", ee_s, colors=SOURCE_RGB, point_size=0.004,
                                     point_shape="circle")
        self.v.scene.add_point_cloud("/resampled_samples", self.trail_data["ee"], colors=RESAMPLED_RGB,
                                     point_size=0.008, point_shape="circle")

    def _show_resampling(self):
        """Carpeta Resampling: cifras y figura original vs remuestreada (solo carpetas renderizadas)."""
        source = self._source_trail()
        d = self.trail_data
        self.resample_folder.visible = source is not None
        if source is None:
            return
        ts, tr = source["sim_time"], d["sim_time"]
        info = self.folder.render_info
        lines = [f"rendered at **{info['fps']} fps** from `{Path(info['source']).name}` "
                 f"({', '.join(info.get('cameras', []))})"]
        if len(ts) > 1 and np.isfinite(ts).all():
            gaps = np.diff(ts)
            lines.append(f"original: {len(ts)} frames, {1 / np.median(gaps):.1f} Hz, "
                         f"largest gap {gaps.max() * 1000:.0f} ms")
        if len(tr) > 1 and np.isfinite(tr).all():
            dt = np.diff(tr)
            lines.append(f"resampled: {len(tr)} frames, dt {dt.mean() * 1000:.1f} ± {dt.std() * 1000:.2f} ms")
            # pose recalculada desde las articulaciones interpoladas vs la trayectoria original
            interp = np.stack([np.interp(tr, ts, source["ee"][:, i]) for i in range(3)], axis=1)
            dev = np.linalg.norm(d["ee"] - interp, axis=1)
            lines.append(f"resampled EE vs original path: max {dev.max() * 1000:.1f} mm, "
                         f"mean {dev.mean() * 1000:.1f} mm")
        self.resample_info.content = "  \n".join(lines)
        self.resample_plot.image = _resampling_figure(source, d)

    def _draw_background(self):
        """Las demás trayectorias cargadas, finas: gris si se usan, rojo si están descartadas."""
        self._need_background = False
        if self.folder is None or not self.show_all.value:
            self.v.scene.add_line_segments("/others", np.zeros((0, 2, 3)), (0, 0, 0))
            return
        segs, cols = [], []
        for name in self._visible_names():
            entry = self.folder.cached(name)
            if name == self.episode or entry is None or len(entry["ee"]) < 2:
                continue
            ee = entry["ee"]
            segs.append(np.stack([ee[:-1], ee[1:]], axis=1))
            row = self.folder.trials.get(name)
            color = ((200, 60, 60) if name in self.folder.discarded
                     else (0, 131, 0) if row and row["success"] else (150, 150, 150))
            cols.append(np.broadcast_to(np.array(color, np.uint8), (len(ee) - 1, 2, 3)))
        if segs:
            self.v.scene.add_line_segments("/others", np.concatenate(segs), np.concatenate(cols),
                                           thickness=1, thickness_units="screen")

    def _build_image_widgets(self):
        for handle in self.images.values():
            handle.remove()
        self.images = {}
        cams = self.folder.images(self.episode)
        with self._cams_tab:                      # pestaña Cameras del panel izquierdo
            for cam in cams:
                self.images[cam] = self.v.gui.add_image(np.zeros((240, 320, 3), np.uint8),
                                                        label=cam, format="jpeg")
        self.image_area.content = "" if cams else "No images in this episode"

    def _show_frame(self, k: int):
        d = self.trail_data
        if d is None or not len(d["ee"]):
            return
        k = min(k, len(d["ee"]) - 1)
        self._ee_marker.position = d["ee"][k]
        self._update_grasp(k)
        if self._robot is not None and self._robot.visible:
            q = self.folder.joints(self.episode)
            if k < len(q) and len(q[k]) >= 6 and np.isfinite(q[k]).all():
                self._robot.update(xarm5_urdf_joints(q[k]))
        for cam, files in self.folder.images(self.episode).items():
            if cam in self.images and k < len(files):
                img = open_frame(files[k]).convert("RGB")
                self.images[cam].image = np.asarray(img.resize((img.width // 2, img.height // 2)))

    def _toggle_robot(self):
        if self._robot is None and self.show_robot.value:
            path = self.urdf_path
            if not path or not os.path.exists(path):
                print(f"[Review] URDF no encontrado: {path} (--urdf o --robot_name)")
                self.show_robot.value = False
                return
            try:
                from splatsim.robots.station.urdf_view import RobotUrdfView
                self._robot = RobotUrdfView(self.v, path, color=ROBOT_COLOR,
                                            opacity=self.robot_opacity.value)
            except ImportError:
                print("[Review] Falta yourdfpy para mostrar el robot: pip install yourdfpy==0.0.60")
                self.show_robot.value = False
                return
        if self._robot is not None:
            self._robot.visible = self.show_robot.value
            if self.show_robot.value:
                self._show_frame(int(self.frame_slider.value))

    def _toggle_play(self):
        self.playing = not self.playing
        self.play_button.label = "Pause" if self.playing else "Play"

    def run(self):
        last_bg = 0.0
        while True:
            if self.playing and self.trail_data is not None:
                k = int(self.frame_slider.value) + 1
                if k > self.frame_slider.max:
                    self._toggle_play()
                else:
                    self.frame_slider.value = k
            if self.folder is not None:
                total = len(self.folder.names)
                self.load_progress.value = 100.0 * self._loaded / max(total, 1)
                self.load_status.content = (f"{self._loaded}/{total} trails loaded" if self._loaded < total
                                            else f"{total} episodes")
                # mientras se cargan, se redibujan las demás trayectorias cada 2 s
                if self._need_background and time.monotonic() - last_bg > 2.0:
                    last_bg = time.monotonic()
                    self._draw_background()
                    self._refresh_episode_list()
            time.sleep(1 / PLAYBACK_FPS)


def _resampling_figure(source: dict, resampled: dict) -> np.ndarray:
    """Posición del efector (x, y, z) y gripper en el tiempo: original (línea con sus muestras)
    y remuestreada (un punto por frame). Small multiples con el eje de tiempo compartido."""
    from matplotlib.figure import Figure
    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    t0 = source["sim_time"][0]
    ts, tr = source["sim_time"] - t0, resampled["sim_time"] - t0
    rows = [("x (m)", source["ee"][:, 0], resampled["ee"][:, 0]),
            ("y (m)", source["ee"][:, 1], resampled["ee"][:, 1]),
            ("z (m)", source["ee"][:, 2], resampled["ee"][:, 2]),
            ("gripper", source["gripper"], resampled["gripper"])]
    fig = Figure(figsize=(3.6, 4.6), dpi=200, facecolor=surface)
    axes = fig.subplots(len(rows), 1, sharex=True)
    for ax, (label, ys, yr) in zip(axes, rows):
        ax.set_facecolor(surface)
        ax.plot(ts, ys, color=SOURCE_HEX, linewidth=1, marker="o", markersize=1.6,
                label=f"original ({len(ts)} frames)")
        ax.plot(tr, yr, linestyle="none", marker="o", markersize=3.2, color=RESAMPLED_HEX,
                markeredgecolor=surface, markeredgewidth=0.6, label=f"resampled ({len(tr)} frames)")
        ax.set_ylabel(label, fontsize=6, color=muted)
        if label == "gripper":   # escala completa: si no, el ruido de un gripper quieto parece movimiento
            ax.set_ylim(min(-0.05, ys.min(), yr.min()), max(1.05, ys.max(), yr.max()))
        ax.tick_params(labelsize=5, colors=muted, length=2)
        ax.grid(True, color="#e6e5e0", linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
    axes[-1].set_xlabel("time (s)", fontsize=6, color=muted)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=5.5, frameon=False,
               labelcolor=ink, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=surface)
    return np.asarray(Image.open(buf).convert("RGB"))


def main(args: Args):
    urdf = args.urdf or (load_yaml(REPO_ROOT / OBJECTS_CONFIG).get(args.robot_name, {})
                         .get("urdf_path") or [None])[0]
    Reviewer(Path(args.root).expanduser(), args.port, urdf and os.path.expanduser(urdf)).run()


if __name__ == "__main__":
    main(tyro.cli(Args))
