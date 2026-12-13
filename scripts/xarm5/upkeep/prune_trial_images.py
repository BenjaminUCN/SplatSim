"""Borra las imágenes (image_1/, PNG o mp4) de corridas de ensayos viejas; quedan .pkl, meta.json y trials.csv.

    python scripts/xarm5/upkeep/prune_trial_images.py ~/data/policy_trials --older-than-days 14            # solo cuenta
    python scripts/xarm5/upkeep/prune_trial_images.py ~/data/policy_trials --older-than-days 14 --delete

Las imágenes ocupan ~98 % de un ensayo (36 MB de 36,6 MB en uno de 150 cuadros con 3 cámaras). En cada corrida
deja trial_images.yaml con la escena (robot_name) y las cámaras, para que el revisor
(scripts/xarm5/recordings/review_recordings.py) vuelva a renderizar los cuadros desde los .pkl al mostrarlos
(splatsim/utils/data/sim_frames.py).

La escena sale, en orden, de: --robot-name; trials/<corrida>/sim_scene.yaml (queue_lib.sh la escribe desde el
10-dic); o la variable ROBOT= de los scripts de cola del experimento cuyo logs/ tiene server_<corrida>.log o
eval_<corrida>.log, si es una sola. Si no se puede saber, la corrida no se toca (con --include-unknown se poda
igual y robot_name queda vacío en trial_images.yaml). Corridas de hace menos de --older-than-days (por la fecha AAMMDD_HHMMSS de sus carpetas) no se tocan.
"""
import json
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import tyro
import yaml

MARKER = "trial_images.yaml"
IMAGE_DIRS = ("image_1", "images")
_PNG = re.compile(r"^(.+_rgb)_\d+\.png$")


@dataclass
class Args:
    roots: tyro.conf.Positional[tuple[Path, ...]]
    """corridas o carpetas que las contienen (~/data/policy_trials)"""
    older_than_days: float = 14.0
    delete: bool = False
    robot_name: str | None = None
    include_unknown: bool = False
    """podar también corridas que no se podrán regenerar: escena desconocida o hoja de oclusión no reponible"""
    experiments: Path = Path("~/data/experiments")


def runs_in(root: Path) -> list[Path]:
    if any(root.glob("*/*/trials.csv")):      # carpeta de corridas (las tandas sueltas de primer nivel se ignoran)
        return sorted(p for p in root.iterdir() if p.is_dir() and any(p.glob("*/trials.csv")))
    if any(root.glob("*/trials.csv")):
        return [root]
    return sorted(p for p in root.iterdir() if p.is_dir() and any(p.glob("*/trials.csv")))


def run_time(run: Path) -> float:
    """Fecha de la última tanda de la corrida, del nombre de su carpeta (AAMMDD_HHMMSS); las fechas de modificación
    no sirven: pack_trial_images.py las renueva al empaquetar."""
    stamps = []
    for d in run.iterdir():
        try:
            stamps.append(datetime.strptime(d.name, "%y%m%d_%H%M%S").timestamp())
        except ValueError:
            pass
    return max(stamps) if stamps else run.stat().st_mtime


def image_dirs(run: Path) -> list[Path]:
    return [d for d in run.glob("*/*/*") if d.is_dir() and d.name in IMAGE_DIRS]


def cameras_of(dirs: list[Path]) -> list[str]:
    for d in dirs:
        if (d / "videos.json").is_file():
            return sorted(json.loads((d / "videos.json").read_text()))
        cams = {m.group(1) for f in d.iterdir() if (m := _PNG.match(f.name))}
        if cams:
            return sorted(cams)
    return []


def robot_from_queues(run: str, experiments: Path) -> tuple[str | None, list[str]]:
    candidates = set()
    for log in [*experiments.glob(f"*/logs/server_{run}.log"), *experiments.glob(f"*/logs/eval_{run}.log")]:
        for q in log.parent.parent.glob("*.sh"):
            candidates |= set(re.findall(r"^\s*ROBOT=([\w.-]+)", q.read_text(errors="ignore"), re.M))
    cands = sorted(candidates)
    return (cands[0] if len(cands) == 1 else None), cands


def has_unrestorable_leaf(run: Path) -> bool:
    """Ensayos con hoja de oclusión de --occlusion_targets: el meta.json guarda su nombre y ajuste pero no su carpeta,
    así que sim_frames.py no la repone."""
    for m in run.glob("*/*/meta.json"):
        meta = json.loads(m.read_text())
        if meta.get("leaf") and not meta.get("occluders"):
            return True
    return False


def du(paths: list[Path]) -> int:
    return sum(f.stat().st_size for d in paths for f in d.rglob("*") if f.is_file())


def main(args: Args) -> None:
    experiments = args.experiments.expanduser()
    limit = time.time() - args.older_than_days * 86400
    total, n_runs, unknown = 0, 0, []
    for root in args.roots:
        for run in runs_in(root.expanduser()):
            dirs = image_dirs(run)
            if not dirs or run_time(run) > limit:
                continue
            scene_file = run / "sim_scene.yaml"
            robot, cands = args.robot_name, []
            if robot is None and scene_file.is_file():
                robot = (yaml.safe_load(scene_file.read_text()) or {}).get("robot_name")
            if robot is None:
                robot, cands = robot_from_queues(run.name, experiments)
            size = du(dirs)
            if robot is None:
                unknown.append(run.name)
                if not args.include_unknown:
                    print(f"{size / 1e9:6.1f} GB  {run.name}  escena ? → se deja"
                          + (f" (candidatas: {', '.join(cands)})" if cands else ""), flush=True)
                    continue
            if not args.include_unknown and has_unrestorable_leaf(run):
                print(f"{size / 1e9:6.1f} GB  {run.name}  hoja de oclusión no reponible → se deja", flush=True)
                continue
            total, n_runs = total + size, n_runs + 1
            print(f"{size / 1e9:6.1f} GB  {run.name}  escena {robot or '?'}"
                  + (f" (candidatas: {', '.join(cands)})" if robot is None and cands else ""), flush=True)
            if not args.delete:
                continue
            info = {"pruned": datetime.now().strftime("%Y-%m-%d %H:%M"), "robot_name": robot,
                    "cameras": cameras_of(dirs), "freed_gb": round(size / 1e9, 2),
                    "note": "imágenes borradas; el revisor las vuelve a renderizar desde los .pkl"}
            if cands and robot is None:
                info["robot_candidates"] = cands
            (run / MARKER).write_text(yaml.safe_dump(info, sort_keys=False, allow_unicode=True))
            for d in dirs:
                shutil.rmtree(d)
    print(f"{'Borradas' if args.delete else 'Se borrarían'}: {total / 1e9:.0f} GB en {n_runs} corridas; "
          f"{len(unknown)} sin escena conocida"
          + ("" if args.include_unknown else " (no se tocan; --include-unknown para podarlas)"), flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
    sys.stdout.flush()
