"""Captura para calibrar con AprilTag (robot real): en cada pose guarda las tres cámaras, su profundidad y las
articulaciones del brazo. Corre en el laptop del robot, con el servidor real (launch_nodes.py --robot xarm5) y los
camera nodes andando. No mueve el brazo: se mueve con el panel o GELLO y se captura con Enter.

    python scripts/xarm5/calib/capture_tags.py [--out ~/data/calib_tags/captures/<fecha>] [--robot-port 6001]

Enter = capturar, q + Enter = terminar. En cada captura muestra qué etiquetas ve cada cámara. Qué capturar
(README.md): ~15–20 poses con la etiqueta de la tijera vista por las dos cámaras base, y ~10 con la muñeca mirando
las etiquetas de la plataforma desde distintos ángulos. El brazo tiene que estar quieto al capturar.
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.xarm5.calib.tag_geometry import detect  # noqa: E402
from splatsim.robots.xarm_real.cameras import ZMQCamera  # noqa: E402
from splatsim.robots.xarm_real.config import load_real_config  # noqa: E402

CAMERAS = ("wrist_rgb", "base_left_rgb", "base_right_rgb")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stamp = datetime.datetime.now().strftime("%y%m%d_%H%M%S")
    ap.add_argument("--out", type=Path, default=Path.home() / "data" / "calib_tags" / "captures" / stamp)
    ap.add_argument("--robot-port", type=int, default=6001)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--settle", type=float, default=0.5, help="s de espera antes de leer (imagen sin movimiento)")
    a = ap.parse_args()

    from gello.zmq_core.robot_node import ZMQClientRobot
    cfg = load_real_config()
    cams = {n: ZMQCamera(cfg["cameras"][n]["port"], a.host) for n in CAMERAS if n in cfg["cameras"]}
    missing = [n for n in CAMERAS if n not in cams]
    if missing:
        print(f"ojo: configs/xarm5_real.yaml no tiene {missing}; se captura sin ellas")
    robot = ZMQClientRobot(port=a.robot_port, host=a.host)
    a.out.mkdir(parents=True, exist_ok=True)
    tags = yaml.safe_load(open(REPO / "scripts/xarm5/calib/tags.yaml"))
    meta = {"created": stamp, "cameras": {n: cfg["cameras"][n] for n in cams}, "tags": tags}
    (a.out / "session.json").write_text(json.dumps(meta, indent=1))
    print(f"-> {a.out}\nEnter = capturar, q + Enter = terminar")

    k = len([d for d in a.out.iterdir() if d.is_dir()])
    while input(f"[{k:03d}] ").strip().lower() != "q":
        time.sleep(a.settle)
        q0 = np.asarray(robot.get_joint_state(), float)
        shots = {n: c.read() for n, c in cams.items()}
        q1 = np.asarray(robot.get_joint_state(), float)
        if np.abs(q1[:5] - q0[:5]).max() > 2e-3:
            print("  el brazo se movió durante la captura: descartada, repetir quieto"); continue
        d = a.out / f"{k:03d}"; d.mkdir()
        seen = {}
        for n, (rgb, depth) in shots.items():
            cv2.imwrite(str(d / f"{n}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if depth is not None:
                np.save(d / f"{n}_depth.npy", np.asarray(depth))
            seen[n] = sorted(detect(rgb).keys())
        (d / "joints.json").write_text(json.dumps({"joints": q1.tolist(), "time": time.time()}))
        print("  " + "  ".join(f"{n}: {seen[n] or '-'}" for n in seen))
        k += 1
    print(f"{k} capturas en {a.out}")


if __name__ == "__main__":
    main()
