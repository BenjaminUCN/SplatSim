"""Mide en el xArm5 real dónde están las cámaras base y hasta dónde puede bajar el brazo.

Es un cliente del servidor de launch_nodes.py (el panel sigue arriba para Enable arm), como
run_policy_trials.py: nada más puede estar manejando el brazo.

1. Vistas (--views): lleva el brazo despacio a una pose segura desde donde la cámara de muñeca mira
   cada cámara base desde arriba (la parte más baja del brazo queda a ~0.22 m, sobre la cámara a
   ~0.15). Guarda wrist_rgb tal cual y con la cámara base del sim (configs/xarm5_real.yaml pose)
   proyectada encima: si la cámara real no cae en la cruz, la pose calibrada está corrida.
2. Piso (--floor): en cada punto de una grilla x-y (xyz del URDF = mundo del sim, plantas en -x) baja
   la brida en línea recta con la orientación de un corte de C20, girada con el acimut del punto,
   desde --start_z. Va a --fast_mm_s y a --slow_mm_s cuando la brida baja de --slow_below o el codo de
   --slow_elbow_below. El piso de seguridad del servidor se apaga solo mientras baja (se renueva cada
   paso: si el script muere, vuelve solo en 1 s).
   El operador aprieta la parada de emergencia cuando algo choca o está por chocar: el script lo nota
   (arm_status), guarda esa pose como límite, espera a que habiliten el brazo (Enable arm en el panel),
   pregunta si seguir y sube --retreat_mm antes de ir al siguiente punto. Si llega a --min_z o el IK no
   da más, también termina ese punto (sin choque).

Antes de cada punto pregunta en el panel (Start / Skip / Stop) salvo con --no-confirm. Al terminar, o con
Ctrl+C, vuelve el piso, sube y lleva el brazo a home. Resultados en --out/<fecha>/: probes.json (cada
punto: motivo de término, articulaciones, brida, codo, la parte más baja y cuál), por punto un .npz con la
trayectoria y las imágenes de las cámaras al detenerse, y views/ con las vistas de la muñeca.

    python scripts/xarm5/robot/probe_workspace.py                     # vistas y piso
    python scripts/xarm5/robot/probe_workspace.py --no-views --xs -0.5 -0.6 --ys 0
"""
import datetime
import json
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import tyro
import yaml
from gello.zmq_core.robot_node import ZMQClientRobot

from splatsim.utils.geometry.tool_line import solve_pose
from splatsim.utils.remote_call import ask_operator, call

# pose de corte de referencia: la medoide de las 34 órdenes de cerrar de C20 (2-dic), deg
CUT_REFERENCE_DEG = (-3.2, 46.0, -94.6, -27.0, 0.0)
# poses desde donde la muñeca ve cada cámara base (búsqueda en el URDF con la pose calibrada), deg
VIEW_POSES_DEG = {"base_left_rgb": (60.0, -20.0, -70.0, 105.0, 0.0),
                  "base_right_rgb": (-50.0, -10.0, -70.0, 105.0, 0.0)}
D435_BODY = (0.090, 0.025, 0.025)   # m: ancho, alto, fondo del cuerpo (para dibujar la caja)


@dataclass
class Args:
    config: str = "configs/xarm5_real.yaml"
    robot_port: int = 6001
    hostname: str = "127.0.0.1"
    out: str = "~/data/workspace_probe"
    views: bool = True
    floor: bool = True
    # grilla de la brida (m, mundo del sim: plantas en -x, izquierda mirando las plantas = -y)
    xs: tuple[float, ...] = (-0.40, -0.50, -0.60, -0.70)
    ys: tuple[float, ...] = (-0.25, 0.0, 0.25)
    start_z: float = 0.20          # m: la brida empieza cada bajada aquí
    min_z: float = -0.10           # m: no baja la brida más (lo más bajo de la grabación del 3-dic)
    fast_mm_s: float = 10.0
    slow_mm_s: float = 3.0
    slow_below: float = 0.12       # m de brida: desde aquí va lento (el piso de hoy)
    slow_elbow_below: float = 0.25 # m de codo (origen de link3): también lento (chocó con ~0.18)
    retreat_mm: float = 50.0       # sube esto en línea recta después de un choque o del final
    travel_rad_s: float = 0.25     # velocidad de las articulaciones entre puntos (Reset Robot usa 0.3)
    confirm: bool = True           # pregunta en el panel antes de cada punto
    hz: float = 10.0               # pasos por segundo (el servidor reparte cada paso a 30-50 Hz)


class Kinematics:
    """FK del URDF del panel (brazo + cortadora + cámara de muñeca) en xyz del mundo del sim."""

    def __init__(self, urdf_path: str):
        import yourdfpy
        self.u = yourdfpy.URDF.load(os.path.expanduser(urdf_path), build_collision_scene_graph=False,
                                    load_collision_meshes=False)
        self.names = list(self.u.actuated_joint_names)
        self.idx = [self.names.index(f"joint{i + 1}") for i in range(5)]
        self.limits = np.array([(self.u.joint_map[f"joint{i + 1}"].limit.lower,
                                 self.u.joint_map[f"joint{i + 1}"].limit.upper) for i in range(5)])

    def _set(self, q):
        cfg = np.zeros(len(self.names))
        cfg[self.idx] = np.asarray(q, dtype=float)[:5]
        self.u.update_cfg(cfg)

    def flange(self, q) -> np.ndarray:
        self._set(q)
        return self.u.get_transform("link_eef").copy()

    def joints_dict(self, q) -> dict:
        d = {n: 0.0 for n in self.names}
        d.update({f"joint{i + 1}": float(q[i]) for i in range(5)})
        return d

    def describe(self, q) -> dict:
        """Brida, codo y la parte más baja (sin la base ni link1) con la pose q."""
        self._set(q)
        flange, elbow = self.u.get_transform("link_eef")[:3, 3], self.u.get_transform("link3")[:3, 3]
        low = (np.inf, None, "")
        for node in self.u.scene.graph.nodes_geometry:
            if "link_base" in node or "link1." in node:
                continue
            T, g = self.u.scene.graph[node]
            w = self.u.scene.geometry[g].vertices @ T[:3, :3].T + T[:3, 3]
            i = int(w[:, 2].argmin())
            if w[i, 2] < low[0]:
                low = (float(w[i, 2]), w[i], node.split("/")[-1])
        r = lambda v: [round(float(x), 4) for x in v]   # noqa: E731
        return {"joints": r(q[:5]), "flange": r(flange), "elbow": r(elbow), "lowest": r(low[1]),
                "lowest_part": low[2]}

    def ik(self, q0, T) -> np.ndarray | None:
        """IK de la brida, J1 en (-pi, pi] cerca de q0 y dentro de los límites del URDF."""
        q = solve_pose(self.flange, q0, T, iters=100)
        if q is None:
            return None
        q[0] = (q[0] + np.pi) % (2 * np.pi) - np.pi
        if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            return None
        return q


def rz(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


class ArmStopped(Exception):
    """La parada de emergencia (u otro problema) detuvo el brazo."""

    def __init__(self, problem: str, obs: dict):
        super().__init__(problem)
        self.problem, self.obs = problem, obs


class Prober:
    def __init__(self, args: Args):
        self.a = args
        with open(args.config) as f:
            self.cfg = yaml.safe_load(f)
        self.kin = Kinematics(self.cfg["urdf"])
        self.robot = ZMQClientRobot(port=args.robot_port, host=args.hostname)
        self.period = 1.0 / args.hz
        self.floor_off = False
        stamp = datetime.datetime.now().strftime("%y%m%d_%H%M%S")
        self.out = os.path.join(os.path.expanduser(args.out), stamp)
        os.makedirs(self.out, exist_ok=True)
        self.results = []

    # ── E/S del brazo ────────────────────────────────────────────────────────
    def obs(self) -> dict:
        return self.robot.get_observations()

    def joints(self, obs=None) -> np.ndarray:
        return np.asarray((obs or self.obs())["joint_positions"][:5], dtype=float)

    def step(self, q) -> dict:
        """Un paso: renueva el piso apagado si toca, manda q (cortadora abierta), revisa el brazo."""
        t0 = time.monotonic()
        if self.floor_off:
            call(self.robot, "safety_floor_lease", seconds=1.0)
        self.robot.command_joint_state(np.r_[np.asarray(q, dtype=float)[:5], 0.0])
        obs = self.obs()
        problem = call(self.robot, "arm_status")
        if problem is not None:
            raise ArmStopped(problem, obs)
        time.sleep(max(0.0, self.period - (time.monotonic() - t0)))
        return obs

    def set_floor_off(self, off: bool) -> None:
        self.floor_off = off
        call(self.robot, "safety_floor_lease", seconds=1.0 if off else 0.0)

    def wait_enabled(self, where: str) -> bool:
        """Tras la parada: espera Enable arm en el panel y pregunta si seguir. False = terminar."""
        self.set_floor_off(False)
        print(f"[Probe] Brazo detenido en {where}. Suelta la parada de emergencia y aprieta Enable arm "
              "en el panel (carpeta Robot)")
        while call(self.robot, "arm_status") is not None:
            time.sleep(0.3)
        answer = ask_operator(self.robot, f"Arm enabled after stopping at {where}. Retreat "
                              f"{self.a.retreat_mm:.0f} mm up and continue?", ["Continue", "Stop probing"])
        return answer == "Continue"

    # ── movimientos ──────────────────────────────────────────────────────────
    def move_joints(self, target) -> None:
        """Interpolación articular desde donde está, a travel_rad_s del que más se mueve."""
        q0 = self.joints()
        target = np.asarray(target, dtype=float)
        n = max(1, int(np.ceil(np.abs(target - q0).max() / (self.a.travel_rad_s * self.period))))
        for k in range(1, n + 1):
            tau = k / n
            s = tau ** 3 * (10 - 15 * tau + 6 * tau ** 2)   # mínimo jerk
            self.step(q0 + (target - q0) * s)
        for _ in range(int(self.a.hz)):                    # 1 s para asentarse
            self.step(target)

    def line(self, q0, dz_total: float, speed_of, stop_at=None, log=None):
        """Recta vertical de la brida desde fk(q0) con su orientación, dz_total m (negativo = baja).
        speed_of(q) -> m/s. stop_at(q) -> motivo para terminar o None. Devuelve (q final, motivo)."""
        T = self.kin.flange(q0)
        z0, q, done = T[2, 3], np.asarray(q0, dtype=float), 0.0
        while abs(done) < abs(dz_total) - 1e-6:
            dz = np.sign(dz_total) * min(speed_of(q) * self.period, abs(dz_total) - abs(done))
            T[2, 3] = z0 + done + dz
            nxt = self.kin.ik(q, T)
            if nxt is None:
                return q, "ik_limit"
            done += dz
            q = nxt
            obs = self.step(q)
            if log is not None:
                log.append((time.monotonic(), *q, *self.joints(obs)))
            if stop_at is not None and (why := stop_at(q)) is not None:
                return q, why
        return q, "done"

    def up(self, mm: float) -> None:
        q, _ = self.line(self.joints(), mm / 1000.0, lambda q: self.a.fast_mm_s / 1000.0)

    # ── 1. vistas de las cámaras base ────────────────────────────────────────
    def views(self) -> None:
        from splatsim.robots.station.target_overlay import WristProjector
        intr = self.cfg["cameras"]["wrist_rgb"]["intrinsics"]
        proj = WristProjector(self.cfg["urdf"], intr)
        os.makedirs(os.path.join(self.out, "views"), exist_ok=True)
        for name, deg in VIEW_POSES_DEG.items():
            pose = (self.cfg["cameras"].get(name) or {}).get("pose")
            if pose is None:
                print(f"[Probe] {name} sin pose en {self.a.config}: no hay vista")
                continue
            if not self.confirm(f"view of {name} from above (wrist camera)"):
                continue
            self.move_joints(np.radians(deg))
            time.sleep(1.0)
            obs = self.obs()
            q = self.joints(obs)
            img = np.asarray(obs["wrist_rgb"])
            drawn = draw_base_camera(img, proj, self.kin.joints_dict(q), pose, name)
            base = os.path.join(self.out, "views", name)
            cv2.imwrite(base + "_wrist.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(base + "_wrist_sim_overlay.png", cv2.cvtColor(drawn, cv2.COLOR_RGB2BGR))
            for cam in ("base_left_rgb", "base_right_rgb"):
                if obs.get(cam) is not None:
                    cv2.imwrite(f"{base}_{cam}.png", cv2.cvtColor(np.asarray(obs[cam]), cv2.COLOR_RGB2BGR))
            self.results.append({"kind": "view", "camera": name, "joints": q.round(5).tolist(),
                                 "image": base + "_wrist_sim_overlay.png"})
            self.save()
            print(f"[Probe] Vista de {name} guardada en {base}_wrist_sim_overlay.png")
        self.move_joints(np.asarray(self.cfg["home_joints"], dtype=float))

    # ── 2. piso ──────────────────────────────────────────────────────────────
    def floor(self) -> None:
        q_ref = np.radians(CUT_REFERENCE_DEG)
        T_ref = self.kin.flange(q_ref)
        az_ref = np.arctan2(T_ref[1, 3], T_ref[0, 3])
        a = self.a
        for x in a.xs:
            for y in a.ys:
                where = f"floor x {x:+.2f} y {y:+.2f}"
                d = np.arctan2(y, x) - az_ref
                T = np.eye(4)
                T[:3, :3] = rz(d) @ T_ref[:3, :3]
                T[:3, 3] = (x, y, a.start_z)
                q0 = q_ref.copy()
                q0[0] += d
                hover = self.kin.ik(q0, T)
                if hover is None:
                    print(f"[Probe] {where}: sin IK a z {a.start_z}; se salta")
                    self.results.append({"kind": "floor", "x": x, "y": y, "end": "no_ik_at_start"})
                    continue
                if not self.confirm(where):
                    continue
                if not self.floor_point(where, x, y, hover):
                    return

    def floor_point(self, where: str, x: float, y: float, hover) -> bool:
        a, log = self.a, []

        def speed(q):
            T = self.kin.flange(q)          # deja el URDF en q: link3 sale de la misma pose
            elbow_z = self.kin.u.get_transform("link3")[2, 3]
            slow = T[2, 3] < a.slow_below or elbow_z < a.slow_elbow_below
            return (a.slow_mm_s if slow else a.fast_mm_s) / 1000.0

        try:
            self.move_joints(hover)
            print(f"[Probe] {where}: bajando (parada de emergencia si algo choca o está por chocar)")
            self.set_floor_off(True)
            q, end = self.line(hover, a.min_z - a.start_z, speed, log=log)
            self.set_floor_off(False)
            obs = self.obs()
            stopped = None
        except ArmStopped as e:
            stopped, obs, end = e.problem, e.obs, "emergency_stop"
        q_actual = self.joints(obs)
        info = {"kind": "floor", "x": x, "y": y, "end": end, "arm_problem": stopped,
                **self.kin.describe(q_actual)}
        self.results.append(info)
        tag = f"floor_{x:+.2f}_{y:+.2f}".replace("+", "p").replace("-", "m")
        if log:
            np.savez(os.path.join(self.out, tag + ".npz"), log=np.array(log),
                     columns=np.array(["t", *(f"cmd{i}" for i in range(1, 6)), *(f"q{i}" for i in range(1, 6))]))
        for cam in ("wrist_rgb", "base_left_rgb", "base_right_rgb"):
            if obs.get(cam) is not None:
                cv2.imwrite(os.path.join(self.out, f"{tag}_{cam}.png"),
                            cv2.cvtColor(np.asarray(obs[cam]), cv2.COLOR_RGB2BGR))
        self.save()
        f, el, lo = info["flange"], info["elbow"], info["lowest"]
        print(f"[Probe] {where}: {end}; brida z {f[2]:.3f}, codo {el}, lo más bajo {lo} ({info['lowest_part']})")
        if stopped is not None and not self.wait_enabled(where):
            return False
        self.up(a.retreat_mm)
        self.move_joints(hover)
        return True

    # ── varios ───────────────────────────────────────────────────────────────
    def confirm(self, what: str) -> bool:
        if not self.a.confirm:
            return True
        answer = ask_operator(self.robot, f"Next probe: {what}. Hand on the emergency stop.",
                              ["Start", "Skip", "Stop probing"])
        if answer == "Stop probing":
            raise KeyboardInterrupt
        return answer == "Start"

    def save(self) -> None:
        with open(os.path.join(self.out, "probes.json"), "w") as f:
            json.dump({"args": vars(self.a), "results": self.results}, f, indent=2)

    def finish(self) -> None:
        """Piso de vuelta, sube y a home (si el brazo está listo)."""
        try:
            self.set_floor_off(False)
            if call(self.robot, "arm_status") is None:
                if self.kin.flange(self.joints())[2, 3] < self.a.start_z:
                    self.up(self.a.retreat_mm)
                call(self.robot, "reset_robot")
        except Exception as e:   # noqa: BLE001  al salir: que quede dicho, no que se caiga
            print(f"[Probe] Al terminar: {e}. Revisa el brazo en el panel")
        print(f"[Probe] Resultados en {self.out}/probes.json")


def draw_base_camera(img, proj, joints: dict, pose: dict, name: str) -> np.ndarray:
    """wrist_rgb con la cámara base del sim proyectada: cruz en el lente y la caja del cuerpo."""
    from splatsim.robots.xarm.cameras import rpy_matrix
    out = np.ascontiguousarray(img).copy()
    R, c = rpy_matrix(pose["rpy"]), np.asarray(pose["xyz"], dtype=float)
    w, h, d = D435_BODY
    corners = [c + R @ np.array([sx * w / 2, sy * h / 2, sz]) for sx in (-1, 1) for sy in (-1, 1)
               for sz in (0.0, -d)]
    uv, z = proj.project(joints, [c, *corners])
    color = (255, 40, 200)
    pts = [tuple(int(round(v)) for v in p) for p in uv]
    if z[0] > 0:
        cv2.drawMarker(out, pts[0], color, cv2.MARKER_CROSS, 30, 2, cv2.LINE_AA)
        cv2.putText(out, f"{name} (sim) {z[0]:.2f} m", (pts[0][0] + 12, pts[0][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
    for i, j in edges:
        if z[1 + i] > 0 and z[1 + j] > 0:
            cv2.line(out, pts[1 + i], pts[1 + j], color, 1, cv2.LINE_AA)
    return out


def main(args: Args) -> None:
    prober = Prober(args)
    problem = call(prober.robot, "arm_status")
    if problem is not None:
        raise SystemExit(f"El brazo no está listo ({problem}): Enable arm en el panel")
    print(f"[Probe] Resultados en {prober.out}. Mano en la parada de emergencia.")
    try:
        call(prober.robot, "reset_robot")
        if args.views:
            prober.views()
        if args.floor:
            prober.floor()
    except KeyboardInterrupt:
        print("[Probe] Detenido")
    except ArmStopped as e:
        print(f"[Probe] Brazo detenido fuera de una bajada ({e.problem})")
        prober.wait_enabled("a move between probes")
    finally:
        prober.finish()
    for r in prober.results:
        if r["kind"] == "floor" and "flange" in r:
            print(f"  x {r['x']:+.2f} y {r['y']:+.2f}: {r['end']:15s} brida z {r['flange'][2]:+.3f}  "
                  f"codo z {r['elbow'][2]:.3f}  lo más bajo z {r['lowest'][2]:+.3f} ({r['lowest_part']})")


if __name__ == "__main__":
    main(tyro.cli(Args))
