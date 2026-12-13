"""¿Siguen cortando las demos grabadas si el pedúnculo está inclinado? (render_recordings.py --tomato_tilt_deg)

Para cada episodio toma el primer frame con el tallo cortado (la cortadora acaba de cerrar), pone la escena en ese
estado con el tomate inclinado alrededor del punto de corte y aplica la misma regla de corte del simulador
(PeduncleCutter.would_cut). Sin cámaras: corre en CPU, sin tocar la GPU.

    SPLATSIM_HEADLESS=1 python scripts/xarm5/scene/check_tomato_tilt.py ~/data/bc_data/cut_r3h_b3_t0 \
        --robot-name xarm5_realscan_v1w100_m87_c20 --tilts-deg 0 10 20 30 --azimuths 8 --episodes 60
"""
import math
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import tyro

from splatsim.utils.scene.peduncle import real_cut_check

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recordings"))
from render_recordings import load_episode, make_server  # noqa: E402


@dataclass
class Args:
    recordings: tyro.conf.Positional[Path]
    robot_name: str
    tilts_deg: tuple[float, ...] = (0.0, 10.0, 20.0, 30.0)
    azimuths: int = 8              # direcciones de inclinación por episodio, repartidas en 360°
    episodes: int = 60             # los primeros N episodios con corte


def cut_frame(frames: list[dict]) -> dict | None:
    for f in frames:
        if f.get("peduncle_cut"):
            return f
    return None


def main(args: Args) -> None:
    server = make_server(args.robot_name, [])
    if server.peduncle is None:
        raise SystemExit(f"{args.robot_name}: el tomate no tiene pedúnculo en objects.yaml")
    episodes = sorted(p for p in args.recordings.iterdir() if p.is_dir() and p.name.isdigit())
    counts = {t: Counter() for t in args.tilts_deg}
    used = 0
    for episode in episodes:
        if used >= args.episodes:
            break
        frame = cut_frame(load_episode(episode))
        if frame is None:
            continue
        used += 1
        for tilt in args.tilts_deg:
            for k in range(args.azimuths if tilt > 0 else 1):
                server.tomato_tilt = [math.radians(tilt), 2 * math.pi * k / args.azimuths] if tilt > 0 else None
                server.restore_state(frame)
                server.peduncle.reset()
                bottom, top, _ = server.peduncle._stem_world()
                b, t = server.peduncle._to_base_mm([bottom, top])

                result = real_cut_check(b, t, server.peduncle.plane_z_mm(), server.peduncle.cut_range_mm,
                                        radius_mm=server.peduncle.stem.get("radius", 0.0025) * 1000,
                                        opening=server.peduncle.opening)
                counts[tilt][result] += 1
    print(f"{used} episodios de {args.recordings} ({args.robot_name}), {args.azimuths} direcciones por inclinación")
    for tilt, c in counts.items():
        n = sum(c.values())
        print(f"  {tilt:4.0f}°: ok {c['ok']}/{n} ({100 * c['ok'] / max(n, 1):.0f} %)  "
              + ", ".join(f"{k} {v}" for k, v in c.most_common() if k != "ok"))


if __name__ == "__main__":
    main(tyro.cli(Args))
    sys.stdout.flush()
    os._exit(0)
