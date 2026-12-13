"""Hojas de fondo al azar por episodio, para que las plantas no se vean siempre iguales.

Cada episodio lleva entre n_min y n_max hojas recortadas del splat (scripts/xarm5/scene/auto_leaves.py),
detrás del tomate visto desde las cámaras (todas miran hacia -x): x entre el tomate menos depth_max y
el tomate menos depth_min. En y cubren el ancho de la grilla de evaluación y más. En z hay más abajo,
donde las plantas reales tienen más huecos: z = z_min + (z_max - z_min) * u**low_bias con u uniforme.
Cada hoja va con un giro al azar, un tamaño (scale) y un tono (tint) al azar.

Como las hojas de oclusión (leaf_variation.py), solo existen en las imágenes y no tienen cuerpo en
PyBullet. Quedan al menos depth_min detrás del tomate, lejos del recorrido del brazo, que llega al
tomate desde +x. El sorteo depende solo de la semilla y del número del episodio.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class BackgroundRanges:
    n_min: int = 40
    n_max: int = 60
    depth_min: float = 0.08        # m detrás del tomate
    depth_max: float = 0.30        # más atrás quedan dentro del follaje y casi no se ven
    y: tuple[float, float] = (-0.65, 0.65)
    z: tuple[float, float] = (-0.30, 0.55)
    low_bias: float = 2.2          # > 1: más hojas abajo
    scale: tuple[float, float] = (0.8, 2.0)
    brightness: tuple[float, float] = (0.7, 1.15)
    channel_jitter: float = 0.08   # ± por canal, sobre el brillo

    def as_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}


def random_wxyz(rng: np.random.Generator) -> list[float]:
    """Rotación uniforme (Shoemake)."""
    u1, u2, u3 = rng.random(3)
    a, b = np.sqrt(1 - u1), np.sqrt(u1)
    x, y = a * np.sin(2 * np.pi * u2), a * np.cos(2 * np.pi * u2)
    z, w = b * np.sin(2 * np.pi * u3), b * np.cos(2 * np.pi * u3)
    return [float(w), float(x), float(y), float(z)]


def draw_background(episode: int, leaves: list, tomato_xyz, ranges: BackgroundRanges = BackgroundRanges(),
                    seed: int = 0) -> list[dict]:
    """Entradas de OccluderSet.set_episode: {name, ply, position, wxyz, scale, tint}."""
    if not leaves:
        return []
    rng = np.random.default_rng([seed, 7919, int(episode)])   # distinto del sorteo de leaf_variation
    tx = float(tomato_xyz[0])
    n = int(rng.integers(ranges.n_min, ranges.n_max + 1))
    out = []
    for k in range(n):
        ply = leaves[int(rng.integers(len(leaves)))]
        x = tx - (ranges.depth_min + (ranges.depth_max - ranges.depth_min) * rng.random())
        y = ranges.y[0] + (ranges.y[1] - ranges.y[0]) * rng.random()
        z = ranges.z[0] + (ranges.z[1] - ranges.z[0]) * rng.random() ** ranges.low_bias
        brightness = ranges.brightness[0] + (ranges.brightness[1] - ranges.brightness[0]) * rng.random()
        tint = brightness * (1 + ranges.channel_jitter * (2 * rng.random(3) - 1))
        out.append({"name": f"fondo_{k}", "ply": str(ply),
                    "position": [round(x, 4), round(y, 4), round(z, 4)],
                    "wxyz": [round(v, 5) for v in random_wxyz(rng)],
                    "scale": round(float(ranges.scale[0] + (ranges.scale[1] - ranges.scale[0]) * rng.random()), 3),
                    "tint": [round(float(v), 3) for v in tint]})
    return out


def leaf_files(leaf_dir) -> list[Path]:
    files = sorted(Path(leaf_dir).expanduser().glob("*.ply"))
    if not files:
        raise SystemExit(f"No hay hojas en {leaf_dir}: recórtalas con scripts/xarm5/scene/auto_leaves.py")
    return files
