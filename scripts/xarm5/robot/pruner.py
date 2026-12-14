"""Prueba el pruner (pinza B3: XL330 + OpenRB-150 con usb_to_dynamixel), sin el brazo.

    python scripts/xarm5/robot/pruner.py status
    python scripts/xarm5/robot/pruner.py direction     # toque de 10°: confirma el sentido de cierre y lo guarda
    python scripts/xarm5/robot/pruner.py home          # busca el tope de cierre y abre
    python scripts/xarm5/robot/pruner.py close | open  # home y luego cierra (corta) o abre
    python scripts/xarm5/robot/pruner.py move 0.5      # home y luego 0 = abierto, 1 = cerrado
    python scripts/xarm5/robot/pruner.py cycle         # home, cierra y vuelve a abrir
    python scripts/xarm5/robot/pruner.py torque-off | reboot

En la OpenRB-150 tiene que estar cargado el ejemplo usb_to_dynamixel (Arduino: Archivo > Ejemplos >
OpenRB-150 > usb_to_dynamixel), no el sketch pinza_dynamixel_Maximo_v4. El servo pierde la cuenta de
vueltas al reiniciarse, así que cada orden de movimiento empieza con un home (~30 s). Todas las
órdenes terminan con el servo sin torque. Haz las primeras pruebas sin la hoja de corte.
"""
import argparse
import re
import time

import yaml

from splatsim.robots.pruner_gripper import CAL_CURRENT_START, CAL_VELOCITY, DIRECTION_TOUCH, PrunerGripper
from splatsim.robots.xl330_gripper import ADDR_TORQUE_ENABLE, GripperError

DEFAULT_CONFIG = "configs/xarm5_real.yaml"
MOVE_TIMEOUT = 20.0     # s para llegar (el recorrido completo son ~5 s, más lo que tarde en cortar)


def save_direction(path: str, direction: int) -> None:
    """Cambia solo la línea closing_direction, para no perder los comentarios del archivo."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    text, n = re.subn(r"(?m)^(\s+closing_direction:)[^\S\r\n]*[^\s#]*", rf"\g<1> {direction}", text)
    if n != 1:
        raise SystemExit(f"{path}: expected one 'closing_direction:' line, found {n}")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def ask_yes_no(question: str) -> bool:
    while True:
        answer = input(f"{question} (y/n) ").strip().lower()
        if answer in ("y", "s", "yes", "si", "sí"):
            return True
        if answer in ("n", "no"):
            return False


def direction(p: PrunerGripper, path: str) -> None:
    """Sketch v4, confirmarSentido(): un toque de 10° hacia el lado que debería cerrar (si ya está
    en el tope de cierre, hacia el otro) y pregunta qué hizo la pinza."""
    guess = p.closing_direction if p.closing_direction in (1, -1) else 1
    p.connect()
    p.configure(CAL_VELOCITY, CAL_CURRENT_START)
    try:
        d = guess
        moved = p.touch(d)
        if moved < DIRECTION_TOUCH / 3:
            p.touch(-d, moved)
            d = -guess
            moved = p.touch(d)
        if moved < DIRECTION_TOUCH / 3:
            raise SystemExit("The servo did not turn 10 deg either way: check the gears and the mechanism")
        closed = ask_yes_no(f"Turned {moved * 360 / 4096:.1f} deg. Did the pruner CLOSE a little?")
        p.touch(-d, moved)                          # vuelve a donde estaba
    finally:
        p._torque_off_quietly()
    closing = d if closed else -d
    save_direction(path, closing)
    print(f"closing_direction = {closing}, saved in {path}")


def wait_for(p: PrunerGripper, value: float) -> None:
    start = time.monotonic()
    while time.monotonic() - start < MOVE_TIMEOUT:
        time.sleep(0.2)
        print(f"\r{p.status_text()}    ", end="", flush=True)
        if p.problem or p.stalled or abs(p.get_state() - value) < 0.01:
            break
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("action", choices=["status", "direction", "home", "open", "close", "move", "cycle",
                                           "torque-off", "reboot"])
    parser.add_argument("value", nargs="?", type=float, help="for move: 0 = open, 1 = closed")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--port", help="default: gripper.port in the config")
    args = parser.parse_args()
    if args.action == "move" and args.value is None:
        parser.error("move needs a value between 0 and 1")

    with open(args.config, encoding="utf-8") as f:
        cfg = dict((yaml.safe_load(f) or {}).get("gripper") or {})
    if args.port:
        cfg["port"] = args.port
    p = PrunerGripper.from_config(cfg)

    try:
        if args.action == "direction":
            direction(p, args.config)
        elif args.action in ("home", "open", "close", "move", "cycle"):
            p.start()
            if p.recover():
                raise SystemExit(p.problem)
            wait_for(p, 0.0)
            targets = {"open": [], "home": [], "close": [1.0], "move": [args.value], "cycle": [1.0, 0.0]}
            for value in targets[args.action]:
                p.command(value)
                wait_for(p, value)
            p.close()
        else:
            p.connect()
            if args.action == "torque-off":
                p._write(ADDR_TORQUE_ENABLE, 1, 0)
            elif args.action == "reboot":
                p._reboot()
            print(f"port {p.port}, ID {p.dxl_id}: position {p.read_raw_position()}, mode {p._read(11, 1)}, "
                  f"torque {p._read(ADDR_TORQUE_ENABLE, 1)}, hardware error {p._read(70, 1)}, "
                  f"input {p._read(144, 2) / 10:.1f} V, {p._read(146, 1)} C; "
                  f"closing_direction {p.closing_direction}")
    except GripperError as e:
        raise SystemExit(str(e))
    finally:
        p.close()


if __name__ == "__main__":
    main()
