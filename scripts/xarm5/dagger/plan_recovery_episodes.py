"""Demos de recuperación para DAgger: el planificador corta el pedúnculo partiendo de estados de ensayos fallidos.

    SPLATSIM_HEADLESS=1 python scripts/xarm5/dagger/plan_recovery_episodes.py ~/data/policy_trials/<corrida> \
        --robot-name xarm5_realscan_v1w100_m87_c20 --out ~/data/bc_data/dagger_r1_t0 [--starts-per-trial 3]

Para cada ensayo con peduncle_held = 0 (run_policy_trials.py; idealmente sobre posiciones fuera de la
grilla, make_offgrid_grid.py) se eligen estados de partida entre los frames grabados, desde --min-start-s
y antes de que la política cierre la cortadora o el tallo quede cortado:
  closest  el frame de menor peduncle_error (donde la política estuvo más cerca y se desvió; HG-DAgger),
  random   --starts-per-trial - 1 frames más al azar (DAgger clásico: varios estados del recorrido).
Desde cada uno, el brazo se pone en las articulaciones del frame, la cortadora abierta y el tomate en su
posición del ensayo, y plan_episode (el mismo planificador de las demos de C20, mismos sorteos) va a la
pose previa, avanza, corta y se retira con el tomate. Se guardan solo los episodios que terminan con el
tomate sujeto y bajo --max-final-error, en el formato de plan_perception_episodes.py (un episodio por
carpeta con meta.json, source planner_recovery, y de qué ensayo y frame partió), para renderizar con
render_recordings.py --variation como el resto del dataset. Corre sin cámaras.
"""
import csv
import json
import os
import pickle
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import tyro
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # raíz del repo
from scripts.xarm5.recordings.plan_perception_episodes import Arm, execute_from  # noqa: E402
from scripts.xarm5.recordings.plan_perception_episodes import Args as PerceptionArgs  # noqa: E402
from scripts.xarm5.recordings.plan_trajectories import ARM_JOINTS, Kinematics, plan_episode  # noqa: E402
from scripts.xarm5.recordings.render_recordings import make_server  # noqa: E402
from splatsim.utils.scene.hand_held import real_blade_point_mm  # noqa: E402
from splatsim.utils.trials.grasp_point import grasp_error, gripper_center, link_in_ee  # noqa: E402


@dataclass
class Args:
    runs: tyro.conf.Positional[tuple[Path, ...]]
    robot_name: str
    out: Path = Path("~/data/bc_data/dagger_r1")
    starts_per_trial: int = 3
    min_start_s: float = 1.0
    """s: no partir antes (al principio el brazo aún está en la pose de reset, eso ya lo cubren las demos)"""
    close_threshold: float = 0.5
    """comando de cortadora sobre el que se considera que la política cerró"""
    cut_radius_mm: tuple[float, float] = (44.0, 44.0)
    """punto del filo que va al tallo (C20: 44 44)"""
    max_final_error: float = 0.03
    plan_attempts: int = 5
    seed: int = 0
    control_hz: int = 30
    include_grid: bool = False
    """aceptar ensayos sobre configs/eval_grid_4x4.yaml (solo para pruebas: contamina la evaluación)"""


def load_frames(folder: Path) -> list[dict]:
    return [pickle.load(open(f, "rb")) for f in sorted(folder.glob("*.pkl"))]


def failed_trials(runs, include_grid: bool):
    grid = np.array(yaml.safe_load(open("configs/eval_grid_4x4.yaml"))["positions"], float)
    for run in runs:
        for f in sorted(Path(run).expanduser().glob("*/*.csv")):
            for r in csv.DictReader(open(f)):
                if int(r.get("peduncle_held") or 0):
                    continue
                pos = np.array([float(r[k]) for k in "xyz"])
                if not include_grid and np.min(np.linalg.norm(grid - pos, axis=1)) < 0.02:
                    raise SystemExit(f"{f}: el ensayo {r['folder']} está en la grilla de evaluación; usa posiciones "
                                     "fuera de ella (make_offgrid_grid.py) o --include-grid para pruebas")
                if not Path(r["folder"]).is_dir():   # corrida traída de otra máquina: junto al CSV
                    r["folder"] = str(f.parent / Path(r["folder"]).name)
                yield r


def pick_starts(frames: list[dict], args: Args, rng) -> list[tuple[str, int]]:
    """(tipo, índice de frame) de los estados de partida de un ensayo fallido."""
    hz = len(frames) / max(frames[-1]["sim_time"] - frames[0]["sim_time"], 1e-6)
    first = int(args.min_start_s * hz)
    last = len(frames)
    for k, fr in enumerate(frames):
        if fr.get("peduncle_cut") or float(fr["joint_command"][-1]) > args.close_threshold:
            last = k
            break
    cand = [k for k in range(first, last) if fr_ok(frames[k], args)]
    if not cand:
        return []
    closest = min(cand, key=lambda k: frames[k]["peduncle_error"])
    starts = [("closest", closest)]
    rest = [k for k in cand if abs(k - closest) > hz * 0.5]
    for k in sorted(rng.choice(rest, size=min(len(rest), args.starts_per_trial - 1), replace=False)):
        starts.append(("random", int(k)))
    return starts


def fr_ok(fr: dict, args: Args) -> bool:
    return not fr.get("peduncle_cut") and float(fr["joint_positions"][-1]) < args.close_threshold


def main(args: Args) -> None:
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    server = make_server(args.robot_name, [], control_hz=args.control_hz)
    if server.peduncle is None or server.peduncle.blade_link is None:
        raise SystemExit(f"{args.robot_name}: hace falta una escena con cortadora y tallo")
    server.reset_robot()
    q_reset = np.asarray(server.state_observation()["joint_positions"][:ARM_JOINTS], float)
    aim_offset = np.asarray(server.peduncle.stem["cut"])
    base_pos, base_rot = link_in_ee(server.urdf_path, "hand_held_base")
    z_mm, dtheta = server.peduncle.plane_z_mm(), server.peduncle.target_dtheta()

    def cut_point(r_mm):
        return base_pos + base_rot @ real_blade_point_mm(r_mm, dtheta, z_mm) / 1000

    point = cut_point(float(np.mean(args.cut_radius_mm))) if server.peduncle.cut_range_mm is not None \
        else gripper_center(server.urdf_path)
    kin = Kinematics(server.urdf_path)
    arm = Arm(server, kin, None, point, q_reset, aim_offset, cut_point=cut_point, cut_radius_mm=args.cut_radius_mm)
    plan_args = PerceptionArgs(robot_name=args.robot_name, target="peduncle",
                               cut_radius_mm=args.cut_radius_mm).plan_args()
    plan_args.max_final_error = args.max_final_error

    existing = [int(e.name) for e in out.iterdir() if e.is_dir() and e.name.isdigit()]
    nxt = max(existing, default=-1) + 1
    done = set()
    for e in out.iterdir():
        if (e / "meta.json").exists():
            m = json.loads((e / "meta.json").read_text())
            done.add((m["trial_folder"], m["start_frame"]))
    info = out / "recovery_info.yaml"
    runs = (yaml.safe_load(info.read_text()) or {}).get("runs", []) if info.exists() else []
    runs.append({"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "point": point.tolist(),
                 **json.loads(json.dumps(asdict(args), default=str))})
    info.write_text(yaml.safe_dump({"runs": runs}, sort_keys=False, allow_unicode=True))

    trials = saved = rejected = 0
    for row in failed_trials(args.runs, args.include_grid):
        trials += 1
        folder = Path(row["folder"])
        frames = load_frames(folder)
        if not frames:
            continue
        for kind, k in pick_starts(frames, args, rng):
            if (str(folder), k) in done:
                continue
            fr = frames[k]
            tomato = np.asarray(fr["plastic_apple_position"], float)
            q_start = np.asarray(fr["joint_positions"][:ARM_JOINTS], float)
            point_k, radius = arm.episode_point(rng)
            ok, reason = False, "sin trayectoria"
            for _ in range(args.plan_attempts):
                plan = plan_episode(kin, q_start, arm.aim(tomato), point_k, plan_args, rng)
                if plan is None:
                    continue
                tmp = out / ".recovery.tmp"
                shutil.rmtree(tmp, ignore_errors=True)
                tmp.mkdir()
                states = execute_from(server, arm, q_start, plan, tomato, tmp)
                err = float(grasp_error(states, arm.aim(tomato), point_k)[plan["target_end"] - 1])
                held = bool(server.peduncle.held)
                if err <= args.max_final_error and held:
                    ok = True
                    break
                reason = f"error final {err * 100:.1f} cm, sujeto {held}"
            if not ok:
                rejected += 1
                print(f"  {folder.name} f{k} ({kind}): descartado ({reason})", flush=True)
                continue
            name = f"{nxt:03d}"
            meta = {"source": "planner_recovery", "trial_folder": str(folder), "start_frame": k,
                    "start_kind": kind, "start_time_s": round(float(fr["sim_time"]), 2),
                    "start_peduncle_error": round(float(fr["peduncle_error"]), 4),
                    "pos_idx": int(row["pos_idx"]), "apple_position": tomato.tolist(),
                    "start": {"q": np.round(q_start, 5).tolist()}, "valid": True, "reasons": [],
                    "pitch_deg": round(plan["pitch_deg"], 2), "pregrasp": round(plan["pregrasp"], 4),
                    "phases": plan["phases"], "final_grasp_error": round(err, 4), "seed": args.seed,
                    "target": "peduncle", "cut_radius_mm": round(radius, 2) if radius else None,
                    "peduncle_cut": server.peduncle.cut, "peduncle_held": True}
            (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
            os.rename(tmp, out / name)
            nxt, saved = nxt + 1, saved + 1
            print(f"  {folder.name} f{k} ({kind}, error inicial {fr['peduncle_error'] * 100:.1f} cm) → {name}: "
                  f"{len(states)} frames, error final {err * 100:.1f} cm", flush=True)
    print(f"Listo: {trials} ensayos fallidos, {saved} demos de recuperación en {out}, {rejected} estados descartados. "
          f"Renderiza con render_recordings.py {out} --fps 10 --variation", flush=True)


if __name__ == "__main__":
    try:
        main(tyro.cli(Args))
    except SystemExit as e:
        if e.code not in (None, 0):
            print(e.code if isinstance(e.code, str) else f"código {e.code}", flush=True)
            os._exit(1 if isinstance(e.code, str) else int(e.code))
    sys.stdout.flush()
    os._exit(0)
