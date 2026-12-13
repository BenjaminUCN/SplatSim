"""Posiciones del tomate fuera de la grilla de evaluación, más densas cerca de donde la política falla (DAgger).

    python scripts/xarm5/dagger/make_offgrid_grid.py ~/data/policy_trials/<corrida> [<corrida> ...] \
        --out configs/dagger_offgrid_r1.yaml --count 24

Lee los CSV de las corridas (run_policy_trials.py sobre configs/eval_grid_4x4.yaml), calcula el éxito
(peduncle_held) por posición y sortea --count puntos: cada uno elige una posición de la grilla con
probabilidad proporcional a (fracaso + --floor) y se corre a una distancia de --radius al azar en el
plano y-z (x fijo, como la grilla). Se descartan puntos a menos de --min-grid-dist de cualquier
posición de la grilla (para que la evaluación siga limpia), fuera de la caja de la grilla ampliada en
--margin, o a menos de --min-spacing de otro punto ya elegido. El yaml de salida tiene el formato de la
grilla (positions:) y sirve tal cual para run_policy_trials.py --grid_path; además anota de qué
posición de la grilla salió cada punto.
"""
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro
import yaml


@dataclass
class Args:
    runs: tyro.conf.Positional[tuple[Path, ...]]
    out: Path = Path("configs/dagger_offgrid_r1.yaml")
    grid_path: Path = Path("configs/eval_grid_4x4.yaml")
    count: int = 24
    radius: tuple[float, float] = (0.04, 0.08)
    """m: distancia en y-z desde la posición de la grilla elegida"""
    min_grid_dist: float = 0.04
    min_spacing: float = 0.03
    margin: float = 0.03
    """m: cuánto puede salirse un punto de la caja de la grilla"""
    floor: float = 0.1
    """peso mínimo de una posición (para que las que siempre aciertan también aporten algo)"""
    seed: int = 0


def success_by_position(runs) -> tuple[Counter, Counter]:
    ok, n = Counter(), Counter()
    for run in runs:
        for f in Path(run).expanduser().glob("*/*.csv"):
            for r in csv.DictReader(open(f)):
                i = int(r["pos_idx"])
                n[i] += 1
                ok[i] += int(r.get("peduncle_held") or 0)
    return ok, n


def main(args: Args) -> None:
    grid = np.array(yaml.safe_load(args.grid_path.read_text())["positions"], float)
    ok, n = success_by_position(args.runs)
    if not n:
        raise SystemExit("no hay ensayos en esas corridas")
    fail = np.array([1 - ok[i] / n[i] if n[i] else 0.5 for i in range(len(grid))])
    w = fail + args.floor
    w /= w.sum()
    lo, hi = grid.min(0) - args.margin, grid.max(0) + args.margin
    rng = np.random.default_rng(args.seed)
    points, origin = [], []
    for _ in range(100000):
        if len(points) >= args.count:
            break
        i = int(rng.choice(len(grid), p=w))
        ang, r = rng.uniform(0, 2 * np.pi), rng.uniform(*args.radius)
        p = grid[i] + np.array([0.0, r * np.cos(ang), r * np.sin(ang)])
        if np.any(p < lo) or np.any(p > hi):
            continue
        if np.min(np.linalg.norm(grid - p, axis=1)) < args.min_grid_dist:
            continue
        if points and np.min(np.linalg.norm(np.array(points) - p, axis=1)) < args.min_spacing:
            continue
        points.append(p)
        origin.append(i)
    if len(points) < args.count:
        print(f"solo {len(points)} puntos cumplen (pedidos {args.count})")
    rates = {i: f"{ok[i]}/{n[i]}" for i in range(len(grid))}
    doc = {"positions": [[round(float(v), 4) for v in p] for p in points],
           "dagger": {"from_grid": origin, "grid": str(args.grid_path), "grid_success": rates,
                      "runs": [str(r) for r in args.runs], **{k: v for k, v in vars(args).items()
                                                              if k in ("radius", "min_grid_dist", "floor", "seed")}}}
    args.out.write_text("# DAgger: posiciones fuera de la grilla, generadas por scripts/xarm5/dagger/make_offgrid_grid.py\n"
                        + yaml.safe_dump(doc, sort_keys=False))
    print(f"{len(points)} posiciones → {args.out}")
    print("éxito por posición de la grilla:", rates)
    print("puntos por posición de origen:", dict(sorted(Counter(origin).items())))


if __name__ == "__main__":
    main(tyro.cli(Args))
