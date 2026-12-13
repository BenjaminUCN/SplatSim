"""Cuadros de cámara regenerados con el simulador, para ensayos cuyas imágenes se borraron
(scripts/xarm5/upkeep/prune_trial_images.py deja trial_images.yaml en la corrida).

Cada cuadro se renderiza al pedirlo: el estado del .pkl (articulaciones, tomate, pedúnculo) se restaura en un
servidor xArm5 de la escena anotada (robot_name) y se renderizan todas las cámaras de una vez; quedan en memoria
solo los cuadros del episodio abierto. Se repite lo que el meta.json guarda del ensayo: desplazamiento de cámaras
(--variation), hojas de fondo y hojas de oclusión anotadas como occluders. Diferencias con las imágenes originales:
usa la escena y el splat de hoy, y la hoja de oclusión de --occlusion_targets no se repone (el meta.json guarda su
nombre y ajuste pero no su carpeta). color_shift/sharpen no hace falta: solo cambiaban lo que veía la política, no la
grabación. Necesita la GPU.
"""
import threading
from pathlib import Path

import yaml
from PIL import Image

MARKER = "trial_images.yaml"


def find_marker(path: Path) -> Path | None:
    """trial_images.yaml de la corrida que contiene path (la carpeta con fecha o la corrida misma)."""
    for p in [path, *path.parents][:3]:
        if (p / MARKER).is_file():
            return p / MARKER
    return None


class _Renderer:
    """Un servidor por escena, compartido por todos los episodios; un render a la vez."""
    _servers: dict = {}
    _lock = threading.Lock()

    @classmethod
    def frame(cls, robot_name: str, cameras: tuple[str, ...], episode: Path, frame: dict) -> dict[str, Image.Image]:
        import sys
        repo = Path(__file__).resolve().parents[3]
        sys.path.insert(0, str(repo / "scripts" / "xarm5" / "recordings"))
        from render_recordings import episode_leaves, make_server  # noqa: E402
        from splatsim.robots.station.recorder import to_uint8_image
        with cls._lock:
            key = (robot_name, cameras)
            if key not in cls._servers:
                print(f"[sim_frames] cargando la escena {robot_name} para regenerar {', '.join(cameras)}", flush=True)
                cls._servers[key] = [make_server(robot_name, list(cameras)), None]
            entry = cls._servers[key]
            server = entry[0]
            if entry[1] != episode:
                _setup_episode(server, episode, frame, episode_leaves)
                entry[1] = episode
            server.restore_state(frame)
            images = server.render_cameras(list(cameras))
            return {name: Image.fromarray(to_uint8_image(img)) for name, img in images.items()}


def _setup_episode(server, episode: Path, frame: dict, episode_leaves) -> None:
    """Lo que run_policy_trials.py sorteó para el ensayo y dejó en meta.json: el desplazamiento de las cámaras base
    (--variation) y las hojas de fondo (--background_leaf_dir, mismo dir, semilla y clave). El giro y la inclinación
    del tomate ya vienen en la pose del .pkl."""
    import json
    meta = json.loads((episode / "meta.json").read_text()) if (episode / "meta.json").is_file() else {}
    server.set_camera_jitter((meta.get("variation") or {}).get("camera_jitter"))
    server.set_episode_occluders(episode_leaves(episode))
    if meta.get("background_leaf_dir") and meta.get("apple_position") is not None:
        key = int(meta.get("pos_idx", 0)) * 100 + int(meta.get("trial", 0))
        server.restore_state(frame)
        server.set_background_leaves(leaf_dir=meta["background_leaf_dir"], key=key,
                                     tomato_xyz=[float(v) for v in meta["apple_position"]],
                                     seed=meta.get("background_seed") or 0)


class SimFrames:
    """Lista perezosa de los cuadros de una cámara (misma interfaz que VideoFrames: len e índice → PIL.Image)."""

    _last: dict = {"episode": None, "frames": {}}    # solo el episodio abierto queda en memoria (~300 MB)

    def __init__(self, episode: Path, camera: str, robot_name: str, cameras: tuple[str, ...]):
        self.episode, self.camera, self.robot_name, self.cameras = episode, camera, robot_name, cameras
        self.pkls = sorted(episode.glob("*.pkl"), key=lambda p: (len(p.stem), p.stem))

    def __len__(self):
        return len(self.pkls)

    def __getitem__(self, k: int) -> Image.Image:
        if SimFrames._last["episode"] != self.episode:
            SimFrames._last = {"episode": self.episode, "frames": {}}
        cache = SimFrames._last["frames"]
        if k not in cache:
            import pickle
            with open(self.pkls[k], "rb") as f:
                frame = pickle.load(f)
            cache[k] = _Renderer.frame(self.robot_name, self.cameras, self.episode, frame)
        return cache[k][self.camera]


def sim_cameras(run_dir: Path, episode: str) -> dict[str, SimFrames]:
    """Cámara -> SimFrames del episodio, si la corrida tiene trial_images.yaml con robot_name; si no, {}."""
    marker = find_marker(run_dir)
    if marker is None:
        return {}
    info = yaml.safe_load(marker.read_text()) or {}
    robot, cameras = info.get("robot_name"), tuple(info.get("cameras") or ())
    if not robot or not cameras:
        print(f"[sim_frames] {marker}: sin robot_name o cámaras, no se pueden regenerar las imágenes", flush=True)
        return {}
    return {cam: SimFrames(run_dir / episode, cam, robot, cameras) for cam in cameras}
