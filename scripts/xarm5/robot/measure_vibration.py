"""Vibración del xArm5 real medida con el IMU de la D435i (accel y gyro a 400 Hz).

La base es una plancha de latón de 2.39 mm sobre ruedas: el brazo vibra al moverse y la base se mece
adelante/atrás. Esto mide frecuencia, amplitud y amortiguamiento para el temblor de cámara del sim
(hoy ±1 cm / ±1° a ojo) y para decidir si basta un arreglo mecánico.

record  Graba el IMU (timestamps del dispositivo en el reloj del host, global_time_enabled) y, con
        --arm, repite --reps veces una trayectoria articular fija en modo velocidad (el de las
        políticas) por el servidor de launch_nodes.py: acercamiento a la pose de corte de C20, subida,
        giro de muñeca y dos paradas bruscas (J1 y J2 a velocidad constante que se cortan de golpe: la
        oscilación libre). Antes de la trayectoria graba --static_seconds con el brazo quieto en home
        (línea base de ruido). Sin --arm solo graba el IMU --seconds (prueba con la cámara en la mano,
        o la línea base con el brazo apagado). --color guarda además el color a 30 fps (desenfoque).
        --mount dice dónde está la cámara: wrist (temporal), base_left o base_right.
        El nodo de cámara de la D435i (base_right_rgb) tiene que estar detenido: tiene el dispositivo.
analyze Espectro (Welch) por eje, frecuencia dominante, RMS y pico de aceleración (sin gravedad,
        pasa-altos), desplazamiento integrado (mm), tasa angular (°/s), tiempo de asentamiento y
        amortiguamiento después de cada parada, y variación entre repeticiones. Figuras + summary.md.

Ejes: los del IMU de la D435i (x derecha, y abajo, z hacia adelante de la cámara, como su color).
Nada mueve el brazo sin --arm, y con --arm pregunta en el panel antes de empezar. Mano en la parada de
emergencia: si se detiene, el script lo nota (arm_status), guarda lo grabado y termina.

    python scripts/xarm5/robot/measure_vibration.py record --mount base_right --seconds 20       # solo IMU
    python scripts/xarm5/robot/measure_vibration.py record --mount wrist --arm --reps 5
    python scripts/xarm5/robot/measure_vibration.py analyze ~/data/vibration/<carpeta> [...]
"""
import datetime
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Union

import numpy as np
import tyro

D435I_SERIAL = "347622074027"
HOME = np.array([0.0, -0.4886, -0.5235, -0.2858, 0.0])          # home_joints de configs/xarm5_real.yaml
CUT = np.radians([-3.2, 46.0, -94.6, -27.0, 0.0])                # medoide de las órdenes de cortar de C20
LIFT = CUT + np.array([0.0, -0.35, 0.15, 0.0, 0.0])              # brida ~15 cm más arriba, mismo acimut


# ── trayectoria ─────────────────────────────────────────────────────────────────────────────────────
def segments(a) -> list[tuple[str, np.ndarray, str, float]]:
    """(nombre, objetivo, perfil, segundos quieto al final). smooth = mínimo jerk a travel_rad_s del que
    más se mueve; stop = velocidad constante stop_rad_s cortada de golpe (el controlador frena a a_max)."""
    w = a.wrist_rad
    return [
        ("approach", CUT, "smooth", a.hold_s),
        ("lift", LIFT, "smooth", a.hold_s),
        ("wrist_pos", LIFT + [0, 0, 0, 0, w], "smooth", a.hold_s),
        ("wrist_neg", LIFT + [0, 0, 0, 0, -w], "smooth", a.hold_s),
        ("wrist_back", LIFT, "smooth", a.hold_s),
        ("stop_j1_pos", LIFT + [a.stop_j1_rad, 0, 0, 0, 0], "stop", a.stop_hold_s),
        ("stop_j1_neg", LIFT, "stop", a.stop_hold_s),
        ("stop_j2_fwd", LIFT + [0, a.stop_j2_rad, 0, 0, 0], "stop", a.stop_hold_s),
        ("stop_j2_back", LIFT, "stop", a.stop_hold_s),
        ("home", HOME, "smooth", a.hold_s),
    ]


def check_trajectory(a) -> None:
    """Todos los puntos de la trayectoria contra los volúmenes prohibidos del servidor (keepout)."""
    import yaml

    from splatsim.robots.xarm_real.keepout import Keepout
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    ko = Keepout(cfg["urdf"], cfg["keepout"])
    q = HOME
    for name, target, kind, _ in segments(a):
        for s in np.linspace(0, 1, 15):
            if (v := ko.violation(q + (target - q) * s)) is not None:
                raise SystemExit(f"La trayectoria entra en un volumen prohibido en {name}: {v}")
        q = target
    lowest = min(ko.points(t)[:, 2].min() for _, t, _, _ in segments(a))
    print(f"[Vib] Trayectoria fuera de los volúmenes prohibidos (lo más bajo del brazo: z {lowest:+.3f} m)")


# ── IMU ─────────────────────────────────────────────────────────────────────────────────────────────
class Imu:
    """Pipeline de la D435i con accel y gyro (y color opcional); guarda cada muestra en memoria."""

    def __init__(self, serial: str, accel_hz: int, gyro_hz: int, color: bool):
        import pyrealsense2 as rs
        self.rs = rs
        self.accel, self.gyro, self.color_t, self.color = [], [], [], []
        self.domains = set()
        self.lock = threading.Lock()
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, accel_hz)
        cfg.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, gyro_hz)
        if color:
            cfg.enable_stream(rs.stream.color, 640, 360, rs.format.bgr8, 30)
        # reloj del host en los timestamps (antes de arrancar: si no, las primeras llegan en el del dispositivo)
        for dev in rs.context().query_devices():
            if dev.get_info(rs.camera_info.serial_number) == serial:
                for s in dev.query_sensors():
                    if s.supports(rs.option.global_time_enabled):
                        s.set_option(rs.option.global_time_enabled, 1)
        self.profile = self.pipe.start(cfg, self._on_frame)
        self.dropped = 0

    def _on_frame(self, frame) -> None:
        rs = self.rs
        host = time.time()
        frames = frame.as_frameset() if frame.is_frameset() else [frame]
        for f in frames:
            st = f.get_profile().stream_type()
            t = f.get_timestamp() / 1000.0          # s; global time: reloj del host (epoch)
            with self.lock:
                self.domains.add(str(f.get_frame_timestamp_domain()))
                if f.get_frame_timestamp_domain() != rs.timestamp_domain.global_time:
                    self.dropped += 1               # no se puede alinear con las articulaciones
                    continue
                if st == rs.stream.accel or st == rs.stream.gyro:
                    d = f.as_motion_frame().get_motion_data()
                    (self.accel if st == rs.stream.accel else self.gyro).append((t, host, d.x, d.y, d.z))
                elif st == rs.stream.color:
                    self.color_t.append((t, host))
                    self.color.append(np.asanyarray(f.get_data()).copy())

    def intrinsics(self) -> dict:
        out = {}
        for sp in self.profile.get_streams():
            if sp.is_motion_stream_profile():
                m = sp.as_motion_stream_profile().get_motion_intrinsics()
                out[str(sp.stream_type())] = {"fps": sp.fps(), "data": np.asarray(m.data).tolist(),
                                              "noise_variances": list(m.noise_variances),
                                              "bias_variances": list(m.bias_variances)}
        return out

    def stop(self) -> None:
        self.pipe.stop()

    def save(self, out: Path) -> None:
        with self.lock:
            acc, gyr = np.asarray(self.accel), np.asarray(self.gyro)
            np.savez(out / "imu.npz", accel=acc, gyro=gyr, columns=np.array(["t", "host_t", "x", "y", "z"]))
            if self.color:
                import cv2
                vw = cv2.VideoWriter(str(out / "color.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
                for img in self.color:
                    vw.write(img)
                vw.release()
                np.save(out / "color_t.npy", np.asarray(self.color_t))
        for name, a in (("accel", acc), ("gyro", gyr)):
            if len(a) > 1:
                print(f"[Vib] {name}: {len(a)} muestras, {1 / np.median(np.diff(a[:, 0])):.0f} Hz")


# ── brazo ───────────────────────────────────────────────────────────────────────────────────────────
class ArmStopped(Exception):
    pass


class Arm:
    def __init__(self, a):
        from gello.zmq_core.robot_node import ZMQClientRobot

        from splatsim.utils.remote_call import ask_operator, call
        self.call, self.ask = call, ask_operator
        self.a = a
        self.robot = ZMQClientRobot(port=a.robot_port, host=a.hostname)
        self.period = 1.0 / a.hz
        self.log = []          # (time.time(), q medido (5), objetivo (5))
        self.events = []

    def joints(self) -> np.ndarray:
        # get_joint_state y no get_observations: esa lee las cámaras, y sus nodos están apagados (la D435i
        # la tiene este script)
        return np.asarray(self.robot.get_joint_state()[:5], dtype=float)

    def step(self, q) -> None:
        t0 = time.monotonic()
        self.robot.command_joint_state(np.r_[np.asarray(q, dtype=float)[:5], 0.0])
        self.log.append((time.time(), *self.joints(), *np.asarray(q, dtype=float)[:5]))
        if (problem := self.call(self.robot, "arm_status")) is not None:
            raise ArmStopped(problem)
        time.sleep(max(0.0, self.period - (time.monotonic() - t0)))

    def hold(self, q, seconds: float) -> None:
        for _ in range(int(round(seconds * self.a.hz))):
            self.step(q)

    def move(self, target, kind: str) -> None:
        q0 = self.joints()
        target = np.asarray(target, dtype=float)
        dist = np.abs(target - q0).max()
        if kind == "stop":       # velocidad constante y corte: el último objetivo es el destino
            n = max(1, int(np.ceil(dist / (self.a.stop_rad_s * self.period))))
            for k in range(1, n + 1):
                self.step(q0 + (target - q0) * k / n)
        else:
            n = max(1, int(np.ceil(1.875 * dist / (self.a.travel_rad_s * self.period))))  # pico de mín. jerk
            for k in range(1, n + 1):
                tau = k / n
                self.step(q0 + (target - q0) * tau ** 3 * (10 - 15 * tau + 6 * tau ** 2))

    def run(self, imu_note) -> None:
        # el modo actual no se puede leer sin get_observations (cámaras): se pone velocity siempre
        self.call(self.robot, "set_control_mode", mode="velocity")
        print("[Vib] Modo velocity (el de las políticas)")
        if self.call(self.robot, "arm_status") is not None:
            raise SystemExit("El brazo no está listo: Enable arm en el panel")
        if self.a.confirm and self.ask(self.robot, f"Vibration: {self.a.reps} reps of the fixed trajectory "
                                       f"(mount {self.a.mount}). Hand on the e-stop. Start?",
                                       ["Start", "Cancel"]) != "Start":
            raise SystemExit("Cancelado en el panel")
        self.call(self.robot, "reset_robot")
        self.events.append({"label": "static", "rep": -1, "start": time.time()})
        self.hold(HOME, self.a.static_seconds)
        self.events[-1]["end"] = time.time()
        for rep in range(self.a.reps):
            for name, target, kind, hold in segments(self.a):
                ev = {"label": name, "rep": rep, "kind": kind, "start": time.time()}
                self.move(target, kind)
                ev["motion_end"] = time.time()          # en stop: el instante del corte
                self.hold(target, hold)
                ev["end"] = time.time()
                self.events.append(ev)
            print(f"[Vib] repetición {rep + 1}/{self.a.reps} lista ({imu_note()})")

    def finish(self) -> None:
        try:
            if self.a.restore_mode is not None:
                self.call(self.robot, "set_control_mode", mode=self.a.restore_mode)
                print(f"[Vib] Modo {self.a.restore_mode} de vuelta")
        except Exception as e:                                   # noqa: BLE001
            print(f"[Vib] No pude volver al modo {self.a.restore_mode}: {e}")


# ── record ──────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Record:
    mount: Literal["wrist", "base_left", "base_right", "hand"] = "base_right"
    arm: bool = False                  # mover el brazo (si no, solo IMU durante --seconds)
    seconds: float = 20.0              # sin --arm
    reps: int = 5
    static_seconds: float = 20.0       # brazo quieto en home antes de la trayectoria
    color: bool = False
    serial: str = D435I_SERIAL
    accel_hz: int = 400               # esta D435i (fw 5.17.3, librealsense 2.59) ofrece 100/200/400
    gyro_hz: int = 400
    travel_rad_s: float = 0.4          # pico de las articulaciones en los tramos suaves
    stop_rad_s: float = 0.4            # velocidad constante antes de las paradas bruscas
    stop_j1_rad: float = 0.5
    stop_j2_rad: float = 0.25
    wrist_rad: float = 0.6
    hold_s: float = 3.0
    stop_hold_s: float = 5.0           # quieto después de cada parada (oscilación libre)
    confirm: bool = True
    restore_mode: Literal["position", "interp", "velocity"] | None = None   # modo al terminar (None: queda velocity)
    hz: float = 10.0                   # como las políticas
    config: str = "configs/xarm5_real.yaml"
    robot_port: int = 6001
    hostname: str = "127.0.0.1"
    out: str = "~/data/vibration"
    note: str = ""


def record(a: Record) -> Path:
    stamp = datetime.datetime.now().strftime("%y%m%d_%H%M%S")
    out = Path(os.path.expanduser(a.out)) / f"{stamp}_{a.mount}{'_arm' if a.arm else ''}"
    out.mkdir(parents=True, exist_ok=True)
    if a.arm:
        check_trajectory(a)
    imu = Imu(a.serial, a.accel_hz, a.gyro_hz, a.color)
    note = lambda: f"accel {len(imu.accel)}, gyro {len(imu.gyro)}"          # noqa: E731
    meta = {"mount": a.mount, "args": {k: v for k, v in vars(a).items()}, "start": time.time(),
            "imu_intrinsics": imu.intrinsics(), "axes": "D435i IMU: x right, y down, z forward"}
    arm = Arm(a) if a.arm else None
    ended = "completed"
    print(f"[Vib] Grabando en {out}")
    try:
        if arm:
            arm.run(note)
        else:
            t_end = time.time() + a.seconds
            while time.time() < t_end:
                time.sleep(1.0)
                print(f"[Vib] {note()}", end="\r")
            print()
    except KeyboardInterrupt:
        ended = "interrupted"
    except ArmStopped as e:
        ended = f"arm stopped: {e}"
        print(f"[Vib] Brazo detenido ({e}); guardo lo grabado")
    finally:
        imu.stop()
        if arm:
            arm.finish()
        meta.update(end=time.time(), ended=ended, timestamp_domains=sorted(imu.domains))
        imu.save(out)
        if arm:
            log = np.asarray(arm.log)
            np.savez(out / "joints.npz", t=log[:, 0], q=log[:, 1:6], target=log[:, 6:11]) if len(log) else None
            meta["events"] = arm.events
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[Vib] {ended}. Dominio de timestamps: {sorted(imu.domains)}. Analiza con:\n"
          f"  python {__file__} analyze {out}")
    return out


# ── analyze ─────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Analyze:
    folders: tyro.conf.Positional[tuple[Path, ...]]
    hp_hz: float = 0.5        # pasa-altos (quita gravedad y movimiento lento del brazo)
    disp_hp_hz: float = 1.0   # pasa-altos de cada integración (deriva)
    fmin: float = 1.0         # banda de la frecuencia dominante
    fmax: float = 100.0
    env_s: float = 0.1        # ventana del RMS móvil para el asentamiento
    baseline: Path | None = None   # carpeta quieta del mismo montaje (si no, la parte static)


def _uniform(raw: np.ndarray, fs: float):
    t = raw[:, 0]
    tu = np.arange(t[0], t[-1], 1 / fs)
    return tu, np.stack([np.interp(tu, t, raw[:, i]) for i in (2, 3, 4)], axis=1)


def _hp(x, fs, fc, order=4):
    from scipy.signal import butter, sosfiltfilt
    if len(x) < 30:
        return x - x.mean(axis=0)
    return sosfiltfilt(butter(order, fc, "highpass", fs=fs, output="sos"), x, axis=0)


def _cumint(x, fs):
    return np.cumsum(x, axis=0) / fs


class Signals:
    def __init__(self, folder: Path, a: Analyze):
        self.folder = folder
        self.meta = json.loads((folder / "meta.json").read_text())
        d = np.load(folder / "imu.npz")
        self.fa = float(np.round(1 / np.median(np.diff(d["accel"][:, 0]))))
        self.fg = float(np.round(1 / np.median(np.diff(d["gyro"][:, 0]))))
        self.ta, acc = _uniform(d["accel"], self.fa)
        self.tg, gyr = _uniform(d["gyro"], self.fg)
        self.acc = _hp(acc, self.fa, a.hp_hz)                     # m/s², sin gravedad
        v = _hp(_cumint(self.acc, self.fa), self.fa, a.disp_hp_hz)
        self.disp = _hp(_cumint(v, self.fa), self.fa, a.disp_hp_hz) * 1000   # mm
        self.gyr = np.degrees(gyr - np.median(gyr, axis=0))      # °/s, sin sesgo
        self.events = self.meta.get("events", [])

    def window(self, t0, t1):
        ia = (self.ta >= t0) & (self.ta < t1)
        ig = (self.tg >= t0) & (self.tg < t1)
        return self.acc[ia], self.disp[ia], self.gyr[ig]


def _dominant(x: np.ndarray, fs: float, fmin: float, fmax: float):
    """Frecuencia del pico de la PSD (suma de los ejes) en [fmin, fmax], y PSD."""
    from scipy.signal import welch
    if len(x) < 64:
        return float("nan"), None, None
    f, p = welch(x, fs=fs, nperseg=min(len(x), int(4 * fs)), axis=0)
    band = (f >= fmin) & (f <= fmax)
    tot = p.sum(axis=1)
    return float(f[band][np.argmax(tot[band])]), f, p


def _metrics(acc, disp, gyr, fa, a: Analyze) -> dict:
    n = lambda x: np.linalg.norm(x, axis=1)                         # noqa: E731
    f0, _, _ = _dominant(acc, fa, a.fmin, a.fmax)
    out = {"f_dom_hz": f0}
    for name, x, unit in (("acc", acc, "ms2"), ("disp", disp, "mm"), ("gyro", gyr, "dps")):
        if len(x) == 0:
            continue
        for i, ax in enumerate("xyz"):
            out[f"{name}_rms_{ax}_{unit}"] = float(np.sqrt(np.mean(x[:, i] ** 2)))
        out[f"{name}_rms_{unit}"] = float(np.sqrt(np.mean(n(x) ** 2)))
        out[f"{name}_peak_{unit}"] = float(n(x).max())
    return out


def _stop_response(sig: Signals, ev: dict, noise_rms: float | None, a: Analyze) -> dict:
    """Desde el corte (motion_end) hasta el final de la espera: asentamiento y amortiguamiento."""
    from scipy.signal import butter, hilbert, sosfiltfilt
    t0, t1 = ev["motion_end"], ev["end"]
    i = (sig.ta >= t0) & (sig.ta < t1)
    acc, t = sig.acc[i], sig.ta[i] - t0
    if len(acc) < sig.fa:
        return {}
    w = max(1, int(a.env_s * sig.fa))
    env = np.sqrt(np.convolve(np.linalg.norm(acc, axis=1) ** 2, np.ones(w) / w, mode="same"))
    thr = 2 * noise_rms if noise_rms else 1.5 * np.median(env[-int(sig.fa):])
    above = np.nonzero(env > thr)[0]
    settle = float(t[above[-1]]) if len(above) else 0.0
    f0, _, _ = _dominant(acc, sig.fa, a.fmin, a.fmax)
    out = {"settle_s": settle, "settle_thr_ms2": float(thr), "f_free_hz": f0,
           "peak_after_stop_ms2": float(np.linalg.norm(acc, axis=1).max())}
    # amortiguamiento: eje con más energía, pasabanda en f0, envolvente de Hilbert, log lineal
    if np.isfinite(f0) and f0 * 1.3 < sig.fa / 2:
        ax = int(np.argmax((acc ** 2).sum(axis=0)))
        bp = sosfiltfilt(butter(2, [f0 * 0.7, f0 * 1.3], "bandpass", fs=sig.fa, output="sos"), acc[:, ax])
        e = np.abs(hilbert(bp))
        k0 = int(np.argmax(e[: max(2, int(0.5 * sig.fa))]))
        k1 = k0 + max(int(settle * sig.fa) - k0, int(3 * sig.fa / f0))
        k1 = min(k1, len(e))
        seg = e[k0:k1]
        if len(seg) > 5 and seg.min() > 0:
            slope = np.polyfit(t[k0:k1], np.log(seg), 1)[0]
            sigma = -slope
            out.update(decay_1_s=float(sigma), zeta=float(sigma / np.hypot(2 * np.pi * f0, sigma)),
                       damping_axis="xyz"[ax])
    return out


def analyze(a: Analyze) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base_noise = None
    if a.baseline is not None:
        b = Signals(Path(os.path.expanduser(a.baseline)), a)
        base_noise = _metrics(b.acc, b.disp, b.gyr, b.fa, a)["acc_rms_ms2"]
    for folder in a.folders:
        folder = Path(os.path.expanduser(folder))
        sig = Signals(folder, a)
        rows, stops = [], []
        static = [e for e in sig.events if e["label"] == "static"]
        noise = base_noise
        if static:
            acc, disp, gyr = sig.window(static[0]["start"] + 1, static[0]["end"])
            m = _metrics(acc, disp, gyr, sig.fa, a)
            rows.append({"label": "static", "rep": -1, **m})
            noise = noise or m["acc_rms_ms2"]
        if not sig.events:              # solo IMU: todo es una ventana
            rows.append({"label": "all", "rep": -1, **_metrics(sig.acc, sig.disp, sig.gyr, sig.fa, a)})
        for ev in sig.events:
            if ev["label"] == "static":
                continue
            acc, disp, gyr = sig.window(ev["start"], ev["end"])
            rows.append({"label": ev["label"], "rep": ev["rep"], **_metrics(acc, disp, gyr, sig.fa, a)})
            if ev.get("kind") == "stop":
                r = _stop_response(sig, ev, noise, a)
                if r:
                    stops.append({"label": ev["label"], "rep": ev["rep"], **r})
        (folder / "metrics.json").write_text(json.dumps({"windows": rows, "stops": stops}, indent=1))
        _figures(sig, stops, a, folder, plt)
        _summary(sig, rows, stops, noise, folder)
        print(f"[Vib] {folder}: metrics.json, summary.md, figuras")


def _agg(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return "—"
    return f"{v.mean():.3g} ± {v.std():.2g}" if len(v) > 1 else f"{v[0]:.3g}"


def _summary(sig, rows, stops, noise, folder: Path) -> None:
    m = sig.meta
    L = [f"# Vibración — montaje {m['mount']} ({folder.name})", "",
         f"- Terminó: {m.get('ended')}; accel {sig.fa:.0f} Hz, gyro {sig.fg:.0f} Hz; dominio de tiempo "
         f"{', '.join(m.get('timestamp_domains', []))}",
         f"- Ejes del IMU de la D435i (x derecha, y abajo, z adelante). Aceleración sin gravedad "
         f"(pasa-altos); desplazamiento = doble integral con pasa-altos (mm); tasa angular sin sesgo.",
         f"- Ruido de referencia (RMS de |a| quieto): {noise:.4f} m/s²" if noise else "- Sin ventana quieta",
         "", "## Ventanas (media ± desv. entre repeticiones)", "",
         "| tramo | n | f dom (Hz) | a RMS (m/s²) | a pico | despl RMS (mm) | despl pico | ω RMS (°/s) | ω pico |",
         "|---|---|---|---|---|---|---|---|---|"]
    labels = list(dict.fromkeys(r["label"] for r in rows))
    for lab in labels:
        rs = [r for r in rows if r["label"] == lab]
        g = lambda k: _agg([r.get(k) for r in rs])               # noqa: E731
        L.append(f"| {lab} | {len(rs)} | {g('f_dom_hz')} | {g('acc_rms_ms2')} | {g('acc_peak_ms2')} | "
                 f"{g('disp_rms_mm')} | {g('disp_peak_mm')} | {g('gyro_rms_dps')} | {g('gyro_peak_dps')} |")
    if stops:
        L += ["", "## Después de las paradas bruscas", "",
              "| parada | n | f libre (Hz) | pico (m/s²) | asentamiento (s) | ζ | decaimiento (1/s) |",
              "|---|---|---|---|---|---|---|"]
        for lab in dict.fromkeys(s["label"] for s in stops):
            ss = [s for s in stops if s["label"] == lab]
            g = lambda k: _agg([s.get(k) for s in ss])           # noqa: E731
            L.append(f"| {lab} | {len(ss)} | {g('f_free_hz')} | {g('peak_after_stop_ms2')} | {g('settle_s')} | "
                     f"{g('zeta')} | {g('decay_1_s')} |")
        L += ["", "Asentamiento: hasta que el RMS móvil de |a| queda bajo 2× el ruido quieto. ζ: envolvente de "
              "Hilbert del eje con más energía, pasabanda en la frecuencia libre."]
    L += ["", "Figuras: psd.png, timeline.png" + (", stops.png" if stops else "")]
    (folder / "summary.md").write_text("\n".join(L) + "\n")


def _figures(sig: Signals, stops, a: Analyze, folder: Path, plt) -> None:
    from scipy.signal import welch
    fig, axs = plt.subplots(2, 1, figsize=(9, 7))
    for ax, x, fs, unit in ((axs[0], sig.acc, sig.fa, "(m/s²)²/Hz"), (axs[1], sig.gyr, sig.fg, "(°/s)²/Hz")):
        f, p = welch(x, fs=fs, nperseg=min(len(x), int(4 * fs)), axis=0)
        for i, lab in enumerate("xyz"):
            ax.semilogy(f, p[:, i], label=lab, lw=1)
        ax.set_xlim(0, fs / 2)
        ax.set_ylabel(unit)
        ax.legend()
        ax.grid(alpha=0.3)
    axs[0].set_title(f"PSD aceleración — {sig.meta['mount']}")
    axs[1].set_title("PSD tasa angular")
    axs[1].set_xlabel("Hz")
    fig.tight_layout()
    fig.savefig(folder / "psd.png", dpi=110)
    plt.close(fig)

    t0 = sig.ta[0]
    fig, axs = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for i, lab in enumerate("xyz"):
        axs[0].plot(sig.ta - t0, sig.acc[:, i], lw=0.5, label=lab)
        axs[1].plot(sig.ta - t0, sig.disp[:, i], lw=0.5, label=lab)
        axs[2].plot(sig.tg - t0, sig.gyr[:, i], lw=0.5, label=lab)
    for ev in sig.events:
        c = "tab:red" if ev.get("kind") == "stop" else "0.85"
        for ax in axs:
            ax.axvspan(ev["start"] - t0, ev.get("motion_end", ev["end"]) - t0, color=c, alpha=0.25, lw=0)
    for ax, lab in zip(axs, ("a (m/s²)", "despl (mm)", "ω (°/s)")):
        ax.set_ylabel(lab)
        ax.legend(loc="upper right")
    axs[2].set_xlabel("s (gris: movimiento suave, rojo: tramo que termina en parada brusca)")
    fig.tight_layout()
    fig.savefig(folder / "timeline.png", dpi=110)
    plt.close(fig)

    stop_evs = [e for e in sig.events if e.get("kind") == "stop"]
    if stop_evs:
        labels = list(dict.fromkeys(e["label"] for e in stop_evs))
        fig, axs = plt.subplots(len(labels), 1, figsize=(9, 2.4 * len(labels)), squeeze=False)
        for ax, lab in zip(axs[:, 0], labels):
            for ev in [e for e in stop_evs if e["label"] == lab]:
                i = (sig.ta >= ev["motion_end"] - 0.5) & (sig.ta < ev["end"])
                ax.plot(sig.ta[i] - ev["motion_end"], np.linalg.norm(sig.acc[i], axis=1), lw=0.6,
                        label=f"rep {ev['rep']}")
            ax.axvline(0, color="k", lw=0.8)
            ax.set_title(lab)
            ax.set_ylabel("|a| (m/s²)")
            ax.legend(fontsize=7, ncol=5)
        axs[-1, 0].set_xlabel("s desde el corte")
        fig.tight_layout()
        fig.savefig(folder / "stops.png", dpi=110)
        plt.close(fig)


def main(cmd: Union[Record, Analyze]) -> None:
    if isinstance(cmd, Record):
        record(cmd)
    else:
        analyze(cmd)


if __name__ == "__main__":
    main(tyro.cli(Union[Record, Analyze]))
