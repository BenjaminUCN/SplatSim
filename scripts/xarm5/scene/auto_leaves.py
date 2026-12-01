"""Recorta hojas sueltas de un splat sin clics, para usarlas como hojas de fondo (background_leaves.py).

    python scripts/xarm5/scene/auto_leaves.py --robot_name xarm5_realscan_v1w100 [--n 15] [--preview out.png]

Igual que segment_leaf.py, pero las semillas son gaussianas verdes y opacas elegidas al azar dentro de
la caja de las plantas, y el crecimiento es el mismo (grow_region). Se queda con las regiones del tamaño
de una hoja (--min_cm a --max_cm de largo, al menos --min_count gaussianas) que no se solapan con las ya
elegidas. Las escribe como hoja_auto_<k>.ply (+ .yaml) en ~/data/occluders/<escena>/, con el mismo
formato que segment_leaf.py. --preview dibuja cada hoja (sus gaussianas en su plano) para revisarlas.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # raíz del repo
from scripts.xarm5.scene.segment_leaf import latest_ply  # noqa: E402
from splatsim.utils.paths import OBJECTS_CONFIG, load_yaml  # noqa: E402
from splatsim.utils.scene.leaf_segmentation import (  # noqa: E402
    GrowParams,
    SplatCloud,
    crop_cloud,
    grow_region,
    leaf_summary,
    occluder_path,
    save_leaf,
)


@dataclass
class Args:
    robot_name: str = "xarm5_realscan_v1w100"
    n: int = 15
    """cuántas hojas recortar"""
    box_min: tuple[float, float, float] = (-1.6, -1.0, -0.4)
    box_max: tuple[float, float, float] = (-0.55, 1.0, 0.8)
    """caja de mundo (m) de las plantas; deja afuera el brazo y la plataforma"""
    min_cm: float = 6.0
    max_cm: float = 30.0
    min_count: int = 300
    green_a: float = -6.0
    """semillas: a de Lab (OpenCV, centrado en 0) menor que esto = verde"""
    min_opacity: float = 0.8
    max_tries: int = 400
    seed: int = 0
    prefix: str = "hoja_auto"
    preview: str | None = None
    dry_run: bool = False


def leaf_ok(info: dict, args: Args) -> bool:
    length = info["size_cm"][0]
    return args.min_cm <= length <= args.max_cm and info["count"] >= args.min_count


def preview(cloud: SplatCloud, leaves: list[np.ndarray], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = 5
    rows = max(1, int(np.ceil(len(leaves) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, idx in zip(axes.flat, leaves):
        info = leaf_summary(cloud, idx)
        rel = cloud.xyz[idx] - info["center"]
        axes_ = np.linalg.eigh(rel.T @ rel)[1][:, ::-1]      # largo, ancho, normal
        uv = rel @ axes_[:, :2]
        ax.scatter(uv[:, 0] * 100, uv[:, 1] * 100, c=cloud.rgb[idx], s=2, alpha=cloud.opacity[idx])
        ax.set_aspect("equal")
        ax.set_title(f"{info['size_cm'][0]:.0f}x{info['size_cm'][1]:.0f} cm, {info['count']}\n"
                     f"({info['center'][0]:.2f}, {info['center'][1]:.2f}, {info['center'][2]:.2f})", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    print(f"Vista previa: {path}")


def main(args: Args) -> None:
    config = load_yaml(OBJECTS_CONFIG)[args.robot_name]
    whole = SplatCloud.from_ply(latest_ply(config["model_path"]), config["transformation"]["matrix"])
    cloud = crop_cloud(whole, args.box_min, args.box_max)
    print(f"{len(cloud)} de {len(whole)} gaussianas en la caja")
    rng = np.random.default_rng(args.seed)
    # SplatCloud.lab viene de RGB en float: L en 0-100 y a, b centrados en 0
    candidates = np.where((cloud.lab[:, 1] < args.green_a) & (cloud.opacity >= args.min_opacity))[0]
    print(f"{len(candidates)} semillas verdes")
    used = np.zeros(len(cloud), dtype=bool)
    leaves, tries = [], 0
    params = GrowParams()
    for seed in rng.permutation(candidates):
        if len(leaves) >= args.n or tries >= args.max_tries:
            break
        if used[seed]:
            continue
        tries += 1
        idx = grow_region(cloud, int(seed), params)
        if used[idx].mean() > 0.05:
            continue
        info = leaf_summary(cloud, idx)
        if not leaf_ok(info, args):
            continue
        used[idx] = True
        leaves.append(idx)
        print(f"  hoja {len(leaves)}: {info['size_cm'][0]:.0f} x {info['size_cm'][1]:.0f} cm, {info['count']} "
              f"gaussianas, centro {np.round(info['center'], 2)} (intento {tries})")
    print(f"{len(leaves)} hojas en {tries} intentos")
    if args.preview:
        preview(cloud, leaves, args.preview)
    if args.dry_run:
        return
    for k, idx in enumerate(leaves, 1):
        path = save_leaf(cloud, idx, occluder_path(args.robot_name, f"{args.prefix}_{k}"), args.robot_name)
        print(f"  {path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
