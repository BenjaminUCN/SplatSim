"""Panel de control web (viser) compartido por el sim y el xArm5 real: robot, política (Run),
ensayos (pestaña Trials, splatsim/robots/station/trials_tab.py), GELLO, grabación, reproducción de grabaciones y vistas de cámara.

Abre http://localhost:<puerto> en el navegador. Los callbacks de viser corren en sus propios
hilos, así que solo encolan acciones; update() las ejecuta desde el lazo del servidor con su lock
tomado (mismo patrón que las peticiones del recorder).

El servidor (backend) expone:
  recorder, control_hz, zmq_port, camera_names (las que ve la política)
  reset_robot(), control_mode, set_control_mode(mode), get_current_ee_pose() -> (pos, xyzw) | None
  preview_cameras, preview_images(names, max_age) -> {nombre: uint8 HxWx3}
  opcional: urdf_path, urdf_joint_positions(), robot_base_pose() (el robot en la escena 3D,
  splatsim/robots/station/urdf_view.py); arm_status() -> str | None y enable_arm() (robot real:
  el brazo detenido por la parada de emergencia y el botón para habilitarlo)
Las subclases agregan lo suyo con _build_robot_extra, _build_tabs y _update_status_extra
(SimPanel en splatsim/robots/xarm/panel.py: escena, tomate, cámaras base, sim clock).
"""
import atexit
import glob
import os
import queue
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import viser
import yaml

from splatsim.robots.joint_controller import MODES
from splatsim.utils.scene.apple_grid import (APPLE_GRID_PATH, EVAL_GRID_PATH, load_grid,
                                             load_random_range, load_random_shape, sample_hemisphere)
from splatsim.utils.render.camera_setup import load_camera_setup
from splatsim.utils.data.registry import (
    dataset_source_for_checkpoint,
    describe_dataset,
    describe_model,
    load_local_models,
    load_registry,
    loadable_models,
    model_label,
    save_local_model,
)

from splatsim.robots.station.trials_tab import TrialsTabMixin
from splatsim.utils.viser_page import link_html, set_page_title

LOCAL_SUFFIX = " · local"   # modelos cargados con "Load model" (configs/local_models.yaml)

STATUS_PERIOD = 0.2    # s entre refrescos de estado y pose del efector
MODEL_DEFAULT = "model default"
SAMPLER_CHOICES = (MODEL_DEFAULT, "DDIM", "DDPM", "flow")   # Policy → Inference → Sampler
PREVIEW_PERIOD = 0.5   # s entre vistas previas (en el sim cuesta un render del splat)
URDF_PERIOD = 0.05     # s entre actualizaciones del URDF en la escena 3D
PREVIEW_DEFAULT = ("base_left_rgb", "wrist_rgb", "base_right_rgb")  # vistas activas al abrir el panel
PREVIEW_BASE_FALLBACK = "base_left_rgb"     # si no hay base_rgb (real con 3 cámaras), se muestra esta
TARGET_GRIDS = (APPLE_GRID_PATH, EVAL_GRID_PATH)  # grillas que el panel real puede proyectar
TARGET_CAMERA = "wrist_rgb"                 # cámara que se activa con la grilla del tomate (robot real)
PREVIEW_H, PREVIEW_W = 240, 320              # tamaño de las vistas (la mitad de la imagen)
PREVIEW_PANEL_WIDTH = 360
# mientras el operador pone el tomate en la grilla: vistas a resolución completa y el panel más ancho
PLACING_PANEL_WIDTH = 960
MAIN_PANEL_WIDTH = 380
STOP_TIMEOUT = 5.0     # s que se espera a que la política termine tras Ctrl+C antes de matarla
TOOLS_PERIOD = 1.0     # s entre revisiones del estado de las herramientas
GELLO_CONFIG_PATH = "configs/gello.yaml"
# WSL: dispositivos USB que hay que pasar de Windows a WSL con usbipd (como el .bat de Windows)
USB_DEVICES = (("GELLO", "CH343"), ("RealSense cameras", "RealSense"), ("Gripper", "OpenRB"))
IS_WSL = "microsoft" in open("/proc/version").read().lower() if os.path.exists("/proc/version") else False
REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS_LOG_DIR = Path("~/.cache/splatsim/tools").expanduser()
# herramientas con su propio panel viser que se pueden lanzar desde la pestaña Tools
TOOLS = (
    ("Recordings review", "scripts/xarm5/recordings/review_recordings.py", 8081,
     "GELLO recordings: trails, episode selection and stop labels"),
    ("Training queue", "scripts/xarm5/training/train_server.py", 8082,
     "Queue trainings; stopping this panel does not stop a training in progress"),
)


def preview_mosaic(views: list, tile_w: int = 640) -> np.ndarray:
    """[(nombre, imagen RGB)] en 2 columnas de tile_w de ancho, con su nombre; con un número impar la
    última va centrada. Una sola vista: tal cual (escalada a tile_w)."""
    import cv2
    if not views:
        return np.zeros((PREVIEW_H, PREVIEW_W, 3), np.uint8)
    h0, w0 = views[0][1].shape[:2]
    tile_h = int(round(tile_w * h0 / w0))
    tiles = []
    for name, img in views:
        tile = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA) if img.shape[:2] != (tile_h, tile_w) \
            else img.copy()
        for color, width in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(tile, name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, width, cv2.LINE_AA)
        tiles.append(tile)
    if len(tiles) == 1:
        return tiles[0]
    rows = (len(tiles) + 1) // 2
    out = np.zeros((rows * tile_h, 2 * tile_w, 3), np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, 2)
        x = tile_w // 2 if (i == len(tiles) - 1 and len(tiles) % 2) else c * tile_w
        out[r * tile_h:(r + 1) * tile_h, x:x + tile_w] = tile
    return out


def parse_indices(text: str, n: int) -> list[int] | None:
    """'0,2,5-7' -> [0, 2, 5, 6, 7]; vacío -> None (todas). Valida contra n posiciones."""
    text = text.strip()
    if not text:
        return None
    out = []
    for part in text.split(","):
        a, _, b = part.strip().partition("-")
        lo, hi = int(a), int(b or a)
        out += range(lo, hi + 1)
    bad = [i for i in out if not 0 <= i < n]
    if bad:
        raise ValueError(f"{bad} out of range (grid has {n} positions)")
    return out


def xyzw_to_wxyz(q):
    return (q[3], q[0], q[1], q[2])


def wxyz_to_xyzw(q):
    return (q[1], q[2], q[3], q[0])


class StationPanel(TrialsTabMixin):
    _local_suffix = LOCAL_SUFFIX

    def __init__(self, server, port: int = 8080, label: str = "SplatSim xArm5"):
        self.s = server
        self._actions = queue.SimpleQueue()
        self._last_status = 0.0
        self._last_preview = 0.0
        self._last_urdf = 0.0

        self.v = viser.ViserServer(port=port, label=label, verbose=False)
        self.v.scene.add_frame("/world", axes_length=0.15, axes_radius=0.005)
        self.v.scene.add_grid("/ground", width=2.0, height=2.0, cell_size=0.1, section_size=0.5)
        self._ee = self.v.scene.add_frame("/ee", axes_length=0.06, axes_radius=0.004)
        self._urdf = self._load_urdf()
        self._base_cams = self._load_base_cameras()
        self._projectors = {}    # cámara -> proyector de la grilla del tomate (False: no hay)

        # panel principal a la derecha, en pestañas por tarea; vistas de cámara en
        # una ventana aparte a la izquierda (se puede mover, acoplar o minimizar)
        tabs = self.v.gui.add_tab_group()
        with tabs.add_tab("Run", viser.Icon.PLAYER_PLAY):
            self._build_robot_gui()
            self._build_gripper_gui()
            self._build_policy_gui()
            self._build_gello_gui()
            self._build_target_gui()
            self._build_recording_gui()
            self._build_replay_gui()
        with tabs.add_tab("Trials", viser.Icon.LIST_CHECK):
            self._build_trials_gui()
        self._build_tabs(tabs)
        with tabs.add_tab("Tools", viser.Icon.TOOL):
            self._build_tools_gui()
            if IS_WSL and shutil.which("usbipd.exe"):
                self._build_usb_gui()
        set_page_title(self.v, label)
        self.v.gui.main_panel.dock_right()
        self.v.gui.main_panel.set_width(MAIN_PANEL_WIDTH)
        self._build_preview_gui()
        print(f"[Panel] Panel de control en http://localhost:{port}")

    def _build_tabs(self, tabs):
        """Pestañas propias de cada backend, después de Run."""

    def _load_urdf(self):
        """El robot en la escena 3D (si el backend tiene urdf_path y está yourdfpy)."""
        path = getattr(self.s, "urdf_path", None)
        if not path:
            return None
        path = os.path.expanduser(path)
        if not os.path.exists(path):
            print(f"[Panel] URDF no encontrado: {path} (el robot no se muestra en la escena)")
            return None
        try:
            from splatsim.robots.station.urdf_view import RobotUrdfView
            return RobotUrdfView(self.v, path)
        except ImportError:
            print("[Panel] Falta yourdfpy para mostrar el robot: pip install yourdfpy==0.0.60")
            return None

    def _load_base_cameras(self):
        """Robot real: las cámaras base con pose en el yaml, en la escena 3D (base_cameras_view.py)."""
        poses = getattr(self.s, "camera_poses", None) or {}
        if not poses:
            return None
        flips = {}
        path = getattr(self.s, "camera_config_path", None)
        if path and os.path.exists(path):
            with open(path) as f:
                flips = {n: bool((c or {}).get("flip")) for n, c in ((yaml.safe_load(f) or {}).get("cameras") or {}).items()}
        intrinsics = getattr(self.s, "camera_intrinsics", None) or {}
        cameras = {n: {"pose": p, "intrinsics": intrinsics.get(n), "flip": flips.get(n, False)}
                   for n, p in poses.items()}
        try:
            from splatsim.robots.station.base_cameras_view import BaseCamerasView
            view = BaseCamerasView(self.v, cameras, getattr(self.s, "urdf_path", None))
        except Exception as e:           # solo es una ayuda visual: el panel sigue sin ella
            print(f"[Panel] No se pudieron dibujar las cámaras base: {e}")
            return None
        return view if view.names else None

    def _update_urdf(self):
        if self._urdf is not None and self._urdf.visible:
            self._urdf.update(self.s.urdf_joint_positions(), self.s.robot_base_pose())

    # ── GELLO ────────────────────────────────────────────────────────────────
    def _build_gello_gui(self):
        """Lanza run_env_sim.py --agent gello como cliente (comparte el lugar con la política)."""
        try:
            with open(GELLO_CONFIG_PATH) as f:
                self._gello_cfg = yaml.safe_load(f) or {}
        except FileNotFoundError:
            self._gello_cfg = {}
        joints = self._gello_cfg.get("start_joints") or []
        with self.v.gui.add_folder("GELLO"):
            self._gello_port = self.v.gui.add_dropdown("Port", ["-"])
            self._gello_joints = self.v.gui.add_text(
                "Start joints", " ".join(str(j) for j in joints),
                hint="GELLO joints at the start pose, rad (configs/gello.yaml)")
            self._gello_windows = self.v.gui.add_checkbox(
                "Camera windows", bool(self._gello_cfg.get("camera_windows", True)),
                hint="cv2 windows with base_rgb / wrist_rgb on the client's screen; the Cameras "
                     "window of this panel shows them anyway")
            self._gello_floor = None
            if getattr(self.s, "has_safety_limits", False):   # robot real con piso de seguridad
                self._gello_floor = self.v.gui.add_checkbox(
                    "Safety floor", True,
                    hint="Unchecked: while GELLO drives the arm, the safety limits are off: min_flange_z "
                         "and keepout (platform, base cameras, Kinect; configs/xarm5_real.yaml). "
                         "Policies and trials always have it")
            start = self.v.gui.add_button("Start GELLO", color="green")
            stop = self.v.gui.add_button("Stop")
            refresh = self.v.gui.add_button("Refresh ports")
            self._gello_status = self.v.gui.add_markdown("")
        self._gello_note = ""        # avisos de puerto / joints, bajo la línea de estado
        self._gello_run = None       # puerto y Hz del GELLO en curso
        self._on_click(start, self._start_gello)
        self._on_click(stop, self._stop_policy)
        self._on_click(refresh, self._refresh_gello_ports)
        self._refresh_gello_ports()

    def _refresh_gello_ports(self):
        """Puertos con calibración en PORT_CONFIG_MAP que existen (GelloAgent exige ese nombre)."""
        from splatsim.agents.gello_agent import PORT_CONFIG_MAP
        gripper = getattr(self.s, "external_gripper", None)   # la OpenRB-150 también es ttyACM*
        taken = set()
        if gripper is not None and gripper._port_handler is not None:
            taken.add(os.path.realpath(gripper._port_handler.getPortName()))
        ports = [p for p in PORT_CONFIG_MAP if os.path.exists(p) and os.path.realpath(p) not in taken]
        self._gello_port.options = ports or ["-"]
        if ports:
            self._gello_port.value = ports[0]
            denied = [p for p in ports if not os.access(p, os.R_OK | os.W_OK)]
            self._gello_note = (
                f"**No permission on {', '.join(denied)}**: `sudo usermod -aG dialout $USER` "
                "and log in again" if denied else "")
            return
        found = sorted(set(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")))
        if found:
            self._gello_note = (f"Serial devices {', '.join(found)} have no GELLO calibration: "
                                          "add the port to PORT_CONFIG_MAP (`splatsim/agents/gello_agent.py`)")
        else:
            self._gello_note = "No GELLO connected" + (
                ": attach its USB to WSL (Tools → USB)" if IS_WSL else "")

    def _start_gello(self):
        if self._policy_proc is not None:
            return                        # el estado ya dice quién maneja el robot
        port = self._gello_port.value
        if port == "-" or not os.path.exists(port):
            self._refresh_gello_ports()
            return
        try:
            joints = [float(v) for v in self._gello_joints.value.replace(",", " ").split()]
        except ValueError:
            self._gello_note = "**Start joints**: numbers separated by spaces"
            self._update_gello_status()
            return
        # sim realtime: la física sigue al reloj y un lazo rápido es más suave; si no, el --hz del servidor
        realtime = getattr(self.s, "sim_clock", None) == "realtime"
        hz = int(self._gello_cfg.get("realtime_hz", 30)) if realtime else self.s.control_hz
        cmd = ["scripts/run_env_sim.py", "--agent", "gello", "--gello_port", port,
               "--hz", str(hz), "--robot_port", str(self.s.zmq_port)]
        if joints:
            cmd += ["--start_joints", *map(str, joints)]
        if not self._gello_windows.value:
            cmd.append("--no_camera_windows")
        self._gello_note = ""
        self._gello_run = {"port": port, "hz": hz}
        self._start_client(cmd, "GELLO", trials=False)
        self._update_gello_status()

    def _update_floor(self):
        """Piso de seguridad del robot real: apagado solo mientras GELLO corre con la casilla
        desmarcada; se vuelve a encender al detener GELLO o al marcarla."""
        if self._gello_floor is None:
            return
        gello = self._policy_proc is not None and self._policy_label == "GELLO"
        enabled = not (gello and not self._gello_floor.value)
        if enabled != self.s.floor_enabled:
            self.s.floor_enabled = enabled
            print(f"[Panel] Piso de seguridad {'activo' if enabled else 'DESACTIVADO mientras maneja GELLO'}")

    def _update_gello_status(self):
        """Estado del GELLO (corriendo / detenido / terminó con error) más los avisos de puerto."""
        proc, label = self._policy_proc, self._policy_label
        if proc is not None and label == "GELLO":
            run = self._gello_run or {}
            state = (f"● **Running** on `{run.get('port')}` at {run.get('hz')} Hz (pid {proc.pid})"
                     + (" — stopping..." if self._stop_deadline is not None else ""))
        elif proc is not None:
            state = f"{label} is driving the robot: press Stop first"
        elif self._last_client and self._last_client["label"] == "GELLO":
            code = self._last_client["code"]
            state = ("Stopped" if self._last_client["stopped"] else "Finished" if code == 0 else
                     f"**Exited with code {code}**: see the server terminal (is GELLO powered?)")
        else:
            state = "Not running"
        floor = ("⚠ **Safety floor off**: the arm can hit the base cameras or go too low"
                 if self._gello_floor is not None and not self.s.floor_enabled else "")
        self._gello_status.content = "  \n".join(t for t in (state, floor, self._gello_note) if t)

    # ── USB en WSL (usbipd) ──────────────────────────────────────────────────
    def _build_usb_gui(self):
        with self.v.gui.add_folder("USB (WSL)"):
            self.v.gui.add_markdown("*Pass the GELLO and the RealSense cameras from Windows to WSL "
                                    "(`usbipd attach --wsl`)*")
            self._usb_status = self.v.gui.add_markdown("")
            buttons = self.v.gui.add_button_group("Attach", [name for name, _ in USB_DEVICES])
            refresh = self.v.gui.add_button("Refresh")
        buttons.on_click(lambda e: threading.Thread(
            target=self._attach_usb, args=(e.target.value,), daemon=True).start())
        refresh.on_click(lambda _: threading.Thread(target=self._show_usb, daemon=True).start())
        threading.Thread(target=self._show_usb, daemon=True).start()

    @staticmethod
    def _usbipd_devices() -> list[dict]:
        """Dispositivos conectados según `usbipd list` (bus, descripción, estado)."""
        out = subprocess.run(["usbipd.exe", "list"], capture_output=True, text=True, timeout=20).stdout
        devices, connected = [], False
        for line in out.splitlines():
            if line.startswith("Connected:"):
                connected = True
                continue
            if line.startswith("Persisted:"):
                break
            cols = re.split(r"\s{2,}", line.strip())
            if connected and len(cols) >= 4 and re.match(r"^\d+-\d+$", cols[0]):
                devices.append({"busid": cols[0], "name": cols[2], "state": cols[-1]})
        return devices

    def _show_usb(self, note: str = ""):
        try:
            devices = self._usbipd_devices()
        except (OSError, subprocess.TimeoutExpired) as e:
            self._usb_status.content = f"**usbipd failed**: {e}"
            return
        lines = []
        for label, key in USB_DEVICES:
            found = [d for d in devices if key.lower() in d["name"].lower()]
            states = ", ".join(f"{d['busid']} {d['state']}" for d in found) or "not connected"
            lines.append(f"{label}: {states}")
        self._usb_status.content = "  \n".join(([note] if note else []) + lines)

    def _attach_usb(self, label: str):
        key = dict(USB_DEVICES)[label]
        notes = []
        for d in self._usbipd_devices():
            if key.lower() not in d["name"].lower() or d["state"] == "Attached":
                continue
            if d["state"] == "Not shared":
                # bind necesita administrador; se hace una vez por dispositivo
                notes.append(f"**{d['busid']} is not shared**: run once in an admin terminal "
                             f"`usbipd bind --busid {d['busid']}`")
                continue
            r = subprocess.run(["usbipd.exe", "attach", "--wsl", "--busid", d["busid"]],
                               capture_output=True, text=True, timeout=30)
            if r.returncode != 0:
                notes.append(f"**attach {d['busid']} failed**: {(r.stderr or r.stdout).strip()[:200]}")
        time.sleep(1.0)                       # el dispositivo tarda en aparecer en WSL
        self._show_usb("  \n".join(notes))
        if label == "GELLO":
            self._do(self._refresh_gello_ports)

    # ── herramientas (revisor de grabaciones, cola de entrenamiento) ─────────
    def _build_tools_gui(self):
        self._tools = {}
        self._last_tools = 0.0
        for name, script, port, about in TOOLS:
            with self.v.gui.add_folder(name):
                self.v.gui.add_markdown(f"*{about}*")
                status = self.v.gui.add_html("")
                start = self.v.gui.add_button("Start", color="green")
                stop = self.v.gui.add_button("Stop")
            self._tools[name] = {"script": script, "port": port, "proc": None, "status": status,
                                 "pidfile": TOOLS_LOG_DIR / f"{Path(script).stem}.pid"}
            self._on_click(start, lambda n=name: self._start_tool(n))
            self._on_click(stop, lambda n=name: self._stop_tool(n))
        self._update_tools()

    @staticmethod
    def _port_open(port: int) -> bool:
        """Si algo escucha en el puerto. Se pregunta a ss en vez de conectarse: una conexión vacía
        hace que el servidor viser de la herramienta registre un 'opening handshake failed'."""
        try:
            out = subprocess.run(["ss", "-ltnH", f"sport = :{port}"], capture_output=True,
                                 text=True, timeout=2).stdout
        except (OSError, subprocess.TimeoutExpired):
            with socket.socket() as sock:
                sock.settimeout(0.05)
                return sock.connect_ex(("127.0.0.1", port)) == 0
        return bool(out.strip())

    @staticmethod
    def _cmdline(pid: int) -> list[str]:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                return [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        except OSError:
            return []

    @staticmethod
    def _listening_pids(port: int) -> list[int]:
        """PIDs que escuchan en el puerto (solo se ven los procesos de este usuario)."""
        try:
            out = subprocess.run(["ss", "-ltnpH", f"sport = :{port}"], capture_output=True,
                                 text=True, timeout=2).stdout
        except (OSError, subprocess.TimeoutExpired):
            return []
        return [int(p) for p in re.findall(r"pid=(\d+)", out)]

    def _tool_pid(self, tool) -> int | None:
        """Proceso de la herramienta aunque no lo haya lanzado este panel: el propio, el de su
        pidfile (lo dejó un panel anterior) o el que escucha en su puerto. Solo si su línea de
        comandos es la de la herramienta, así nunca se toca otro programa en ese puerto."""
        proc = tool["proc"]
        if proc is not None and proc.poll() is None:
            return proc.pid
        candidates = self._listening_pids(tool["port"])
        try:
            candidates.insert(0, int(tool["pidfile"].read_text()))
        except (OSError, ValueError):
            pass
        name = Path(tool["script"]).name
        for pid in candidates:
            if any(Path(arg).name == name for arg in self._cmdline(pid)):
                return pid
        return None

    def _outdated(self, pid: int, tool) -> str | None:
        """Por qué el proceso corre una versión vieja de la herramienta, o None."""
        args = self._cmdline(pid)
        script = next((a for a in args if Path(a).name == Path(tool["script"]).name), None)
        try:
            cwd = Path(os.readlink(f"/proc/{pid}/cwd"))
            path = (cwd / script).resolve()
            if path != (REPO_ROOT / tool["script"]).resolve():
                return f"it runs <code>{script}</code>, not <code>{tool['script']}</code>"
            with open("/proc/stat") as f:
                btime = next(int(line.split()[1]) for line in f if line.startswith("btime"))
            with open(f"/proc/{pid}/stat") as f:
                start_ticks = int(f.read().rsplit(")", 1)[1].split()[19])
            started = btime + start_ticks / os.sysconf("SC_CLK_TCK")
            if path.stat().st_mtime > started:
                return "the script changed after it started"
        except (OSError, StopIteration, ValueError, IndexError):
            return None
        return None

    def _start_tool(self, name: str):
        tool = self._tools[name]
        if self._tool_pid(tool) is not None or self._port_open(tool["port"]):
            self._update_tools()            # ya corre (de aquí, de otro panel o de una terminal)
            return
        TOOLS_LOG_DIR.mkdir(parents=True, exist_ok=True)
        log = open(TOOLS_LOG_DIR / f"{Path(tool['script']).stem}.log", "w")
        cmd = [sys.executable, "-u", tool["script"], "--port", str(tool["port"])]
        print(f"[Panel] {' '.join(cmd)} (salida en {log.name})")
        # sesión propia: sigue corriendo si se detiene el servidor del robot (Ctrl+C)
        tool["proc"] = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        tool["pidfile"].write_text(str(tool["proc"].pid))   # para encontrarlo tras reiniciar el panel
        tool["log"] = log.name
        self._update_tools()

    def _stop_tool(self, name: str):
        tool = self._tools[name]
        pid = self._tool_pid(tool)
        if pid is None or tool.get("stopping"):
            return
        tool["stopping"] = True

        def stop():
            # a todo su grupo si tiene sesión propia (lanzado por un panel), si no solo a él
            try:
                group = os.getpgid(pid) == pid
            except ProcessLookupError:
                group = False
            send = (lambda sig: os.killpg(pid, sig)) if group else (lambda sig: os.kill(pid, sig))
            try:
                send(signal.SIGINT)        # como Ctrl+C
                deadline = time.monotonic() + STOP_TIMEOUT
                while os.path.exists(f"/proc/{pid}") and time.monotonic() < deadline:
                    if tool["proc"] is not None and tool["proc"].poll() is not None:
                        break              # hijo de este panel: ya terminó (poll recoge al zombi)
                    time.sleep(0.2)
                else:
                    if os.path.exists(f"/proc/{pid}"):
                        send(signal.SIGKILL)
            except ProcessLookupError:
                pass
            if tool["proc"] is not None:
                tool["proc"].poll()
            tool["pidfile"].unlink(missing_ok=True)
            tool["stopping"] = False
            self._do(self._update_tools)

        threading.Thread(target=stop, daemon=True).start()
        self._update_tools()

    def _update_tools(self):
        for name, tool in self._tools.items():
            proc, port = tool["proc"], tool["port"]
            pid = self._tool_pid(tool)
            if tool.get("stopping"):
                text = "Stopping..."
            elif pid is not None and self._port_open(port):
                who = "started from this panel" if proc is not None and proc.pid == pid else "started earlier"
                text = f"● Running (pid {pid}, {who}) — {link_html(port, f'open :{port}')}"
                if reason := self._outdated(pid, tool):
                    text += f"<br>⚠ <b>Older version</b> ({reason}): Stop and Start to update"
            elif pid is not None:
                text = "Starting..."
            elif self._port_open(port):
                text = f"Port {port} is used by another program"
            elif proc is not None and proc.poll() is not None:
                text = f"Exited (code {proc.returncode}); see <code>{tool.get('log')}</code>"
            else:
                text = "Not running"
            tool["status"].content = text

    # ── utilidades ───────────────────────────────────────────────────────────
    def _do(self, fn, *args):
        """Encola fn(*args) para ejecutarla en el lazo del servidor."""
        self._actions.put((fn, args))

    def _on_user(self, handle, fn):
        """Registra fn(handle) para cambios hechos por el usuario (no por código)."""
        @handle.on_update
        def _(event):
            if event.client is not None:
                self._do(fn, handle)

    def _on_click(self, button, fn):
        button.on_click(lambda _: self._do(fn))

    # ── robot ────────────────────────────────────────────────────────────────
    def _build_robot_gui(self):
        with self.v.gui.add_folder("Robot"):
            self._arm_status = None
            if hasattr(self.s, "enable_arm"):
                self._arm_status = self.v.gui.add_markdown("")
                self._on_click(self.v.gui.add_button(
                    "Enable arm", color="yellow",
                    hint="After an emergency stop, a collision or a stop from the app: clears errors, "
                         "enables the motors and holds the arm where it is. Release the emergency "
                         "stop first, and stop a running policy if it should not resume"),
                    self.s.enable_arm)
            self._on_click(self.v.gui.add_button("Reset Robot Joints"), self.s.reset_robot)
            # cómo se siguen los objetivos articulares (ver splatsim/robots/joint_controller.py);
            # se puede cambiar con una política corriendo: retoma desde la posición actual
            mode = self.v.gui.add_dropdown("Control mode", list(MODES),
                                           initial_value=self.s.control_mode)
            self._mode = mode
            # frecuencia de comandos (el --hz del servidor): la usan Run y los ensayos
            hz = self.v.gui.add_number(
                "Control Hz", self.s.control_hz, min=1, max=60, step=1,
                hint="Commands per second (the server's --hz): Run and the trials use it. Match the "
                     "fps of the model's dataset. Not while a policy runs or a recording is active")
            self._hz_info = self.v.gui.add_markdown("")
            if self._urdf is not None:
                show = self.v.gui.add_checkbox("Show robot (URDF)", True,
                                               hint="The robot's URDF in the 3D view, following its joints")
                show.on_update(lambda _: setattr(self._urdf, "visible", show.value))
            if self._base_cams is not None:
                show_cams = self.v.gui.add_checkbox(
                    "Show base cameras", True,
                    hint=f"{', '.join(self._base_cams.names)}: field of view, body and name at their pose "
                         "in the real config (the same the tomato grid is projected with)")
                show_cams.on_update(lambda _: setattr(self._base_cams, "visible", show_cams.value))
            self._build_robot_extra()
        self._on_user(mode, lambda h: self.s.set_control_mode(h.value))
        self._on_user(hz, self._set_control_hz)

    def _set_control_hz(self, handle):
        hz = int(round(handle.value))
        if self._policy_proc is not None:
            error = f"stop {self._policy_label} first: it was started at {self.s.control_hz} Hz"
        else:
            error = self.s.set_control_hz(hz)
        if error:
            handle.value = self.s.control_hz      # vuelve al valor vigente
        self._hz_info.content = f"**Not changed**: {error}" if error else ""
        self._show_model_info()                   # el aviso de fps depende de la frecuencia

    def _build_robot_extra(self):
        """Controles del robot propios de cada backend (dentro de la carpeta Robot)."""

    def _build_gripper_gui(self):
        """Gripper que no va por el brazo (XL330 o pruner + OpenRB-150), si el backend tiene uno."""
        self._gripper_status = None
        gripper = getattr(self.s, "external_gripper", None)
        if gripper is None:
            return
        with self.v.gui.add_folder("Gripper"):
            self._gripper_status = self.v.gui.add_markdown("")
            buttons = self.v.gui.add_button_group("Move", ["Open", "Close"])
            torque_off = self.v.gui.add_button(
                "Torque off", hint="Releases the servo, e.g. to free it by hand. Recover enables it again")
            recover = self.v.gui.add_button(
                "Recover", color="yellow",
                hint=getattr(gripper, "RECOVER_HINT",
                             "Reconnects, reboots the servo if it has an error, and holds where it is"))
        buttons.on_click(lambda e: gripper.command(0.0 if e.target.value == "Open" else 1.0))
        self._on_click(torque_off, gripper.torque_off)
        self._on_click(recover, gripper.recover)

    # ── política ─────────────────────────────────────────────────────────────
    def _build_policy_gui(self):
        """Corre un modelo de configs/registry.yaml con run_env_sim.py en otro proceso."""
        self._models = {}            # etiqueta del dropdown -> (carpeta, entrada del registro)
        self._policy_proc = None
        self._policy_label = None
        self._last_client = None     # cómo terminó el último cliente (etiqueta, código, si se detuvo)
        self._policy_trials = False
        self._trial_info = {}
        self._stop_deadline = None
        with self.v.gui.add_folder("Policy"):
            self._model_select = self.v.gui.add_dropdown("Model", ["-"])
            self._model_info = self.v.gui.add_markdown("")
            self._reset_first = self.v.gui.add_checkbox("Reset robot first", True)
            self._build_inference_gui()
            run = self.v.gui.add_button("Run", color="green")
            stop = self.v.gui.add_button("Stop")
            reload = self.v.gui.add_button("Reload Registry")
            self._policy_status = self.v.gui.add_markdown("No policy running")
            # un modelo y su dataset por ruta o repo del Hub, p.ej. en otra máquina donde el
            # registro no tiene las carpetas
            with self.v.gui.add_folder("Load model", expand_by_default=False):
                self._load_model_path = self.v.gui.add_text(
                    "Model", "", hint="Final folder of a trained model (config.json + model.safetensors), "
                                      "or its Hugging Face repo: user/repo or huggingface.co URL")
                self._load_dataset_path = self.v.gui.add_text(
                    "Dataset", "", hint="LeRobot dataset it was trained on: folder (meta/info.json) or "
                                        "Hugging Face repo; empty = the one in configs/registry.yaml "
                                        "(its Hub repo if the folder is not on this machine)")
                load_model = self.v.gui.add_button("Load")
                self._load_status = self.v.gui.add_markdown(
                    "Loaded models are kept in `configs/local_models.yaml` (this machine only)")
        self._model_select.on_update(lambda _: self._on_model_selected())
        self._on_click(run, self._run_policy)
        self._on_click(stop, self._stop_policy)
        self._on_click(load_model, self._load_model_from_paths)
        reload.on_click(lambda _: self._load_models())
        self._load_models()
        atexit.register(self._kill_policy)

    def _build_inference_gui(self):
        """Opciones de inferencia que Run (run_env_sim.py) y la pestaña Trials
        (run_policy_trials.py) pasan al agente. Valores iniciales: policy_options del servidor
        (configs/xarm5_real.yaml en el real); al elegir un modelo con trial_args se toman de ahí."""
        opts = getattr(self.s, "policy_options", None) or {}
        with self.v.gui.add_folder("Inference"):
            sampler = str(opts.get("noise_scheduler") or MODEL_DEFAULT)
            self._inf_sampler = self.v.gui.add_dropdown(
                "Sampler", list(SAMPLER_CHOICES),
                initial_value=sampler if sampler in SAMPLER_CHOICES else MODEL_DEFAULT,
                hint="Diffusion sampler (--noise_scheduler); DDIM samples DDPM-trained models without "
                     "retraining; flow = flow-matching policies (Euler)")
            self._inf_steps = self.v.gui.add_number(
                "Inference steps", int(opts.get("num_inference_steps") or 0), min=0, step=1,
                hint="--num_inference_steps; 0 = the model's (100 for DDPM)")
            self._inf_hold = self.v.gui.add_checkbox(
                "Hold while closing", bool(opts.get("hold_while_closing", False)),
                hint="--hold_while_closing: the arm stays still until the pruner has closed")
            self._inf_latch = self.v.gui.add_checkbox(
                "Latch closed", bool(opts.get("latch_closed", False)),
                hint="--latch_closed: once closed, the pruner stays closed until the end")
            self._inf_detector = self.v.gui.add_text(
                "Close detector", str(opts.get("close_detector") or ""),
                hint="--close_detector: folder of a close detector (scripts/xarm5/training/close_detector.py); "
                     "empty = none")
        for handle in (self._inf_sampler, self._inf_steps, self._inf_hold, self._inf_latch, self._inf_detector):
            handle.on_update(lambda _: getattr(self, "_trial_inference", None) and self._show_trial_inference())

    def _inference_args(self) -> list:
        """Las opciones de Policy → Inference como argumentos de run_env_sim.py / run_policy_trials.py
        (van después de los trial_args del modelo: mandan las del panel)."""
        args = []
        if self._inf_sampler.value != MODEL_DEFAULT:
            args += ["--noise_scheduler", self._inf_sampler.value]
        if int(self._inf_steps.value) > 0:
            args += ["--num_inference_steps", str(int(self._inf_steps.value))]
        args.append("--hold_while_closing" if self._inf_hold.value else "--no-hold_while_closing")
        args.append("--latch_closed" if self._inf_latch.value else "--no-latch_closed")
        detector = self._inf_detector.value.strip()
        if detector:
            args += ["--close_detector", os.path.expanduser(detector)]
        return args

    def _inference_problem(self) -> str | None:
        detector = self._inf_detector.value.strip()
        if detector and not os.path.isdir(os.path.expanduser(detector)):
            return f"the close detector `{detector}` does not exist"
        return None

    def _apply_trial_args(self, model):
        """Pone en Inference las opciones de trial_args del modelo (las que trae)."""
        args = self._trial_args(model)
        if not args:
            return
        def value(flag):
            for name in (flag, flag.replace("_", "-")):
                if name in args and args.index(name) + 1 < len(args):
                    return args[args.index(name) + 1]
            return None
        has = lambda flag: flag in args or flag.replace("_", "-") in args
        if (v := value("--noise_scheduler")) in SAMPLER_CHOICES:
            self._inf_sampler.value = v
        if (v := value("--num_inference_steps")) is not None and v.isdigit():
            self._inf_steps.value = int(v)
        if (v := value("--close_detector")) is not None:
            self._inf_detector.value = v
        for flag, box in (("--hold_while_closing", self._inf_hold), ("--latch_closed", self._inf_latch)):
            if has(flag):
                box.value = True
            elif has("--no-" + flag[2:]):
                box.value = False

    def _load_models(self):
        registry = load_registry()
        self._datasets = registry.get("datasets") or {}
        models = sorted(loadable_models(registry).items(),
                        key=lambda kv: kv[1].get("started") or "", reverse=True)  # recientes primero
        self._models = {}
        for label, model in load_local_models().items():   # primero: en otra máquina son los que sirven
            self._models[label + LOCAL_SUFFIX] = (model["path"], model)
        for key, model in models:
            label = model_label(key, model)
            if label in self._models:      # nombres repetidos: se agrega la carpeta
                label = f"{label} ({key.split('/')[-1]})"
            self._models[label] = (key, model)
        self._model_select.options = list(self._models) or ["-"]
        self._show_model_info()
        self._refresh_trial_models()

    def _load_model_from_paths(self):
        """Valida el modelo y su dataset, los agrega a la lista (y a configs/local_models.yaml)."""
        try:
            model = describe_model(self._load_model_path.value)
            ds_path = self._load_dataset_path.value.strip()
            if not ds_path:
                ds_path = dataset_source_for_checkpoint(model["path"])
                if ds_path is None:
                    raise ValueError("this model's dataset is not in configs/registry.yaml on this "
                                     "machine: set Dataset")
            ds = describe_dataset(ds_path)
            missing = [c for c in model["cameras"] if c not in ds["cameras"]]
            if missing:
                raise ValueError(f"the dataset has no {', '.join(missing)}, which the model uses "
                                 f"(dataset cameras: {', '.join(ds['cameras'])})")
        except ValueError as e:
            self._load_status.content = f"**Cannot load**: {e}"
            return
        label = os.path.basename(model["path"])
        save_local_model(label, {**model, "dataset_root": ds["path"],
                                 "dataset_episodes": ds["episodes"], "dataset_fps": ds["fps"]})
        self._load_models()
        self._model_select.value = label + LOCAL_SUFFIX
        self._show_model_info()
        self._load_status.content = (f"Loaded **{label}** ({', '.join(model['cameras'])}) with dataset "
                                     f"`{os.path.basename(ds['path'])}` ({ds['episodes']} ep, {ds['fps']} fps)")

    def _on_model_selected(self):
        if self._model_select.value in self._models:
            self._apply_trial_args(self._models[self._model_select.value][1])
        self._show_model_info()

    def _missing_cameras(self, model) -> list:
        return [c for c in model.get("cameras", []) if c not in self.s.camera_names]

    def _show_model_info(self):
        if self._model_select.value not in self._models:
            self._model_info.content = "No models: run `python scripts/xarm5/dataset/build_registry.py`"
            return
        key, m = self._models[self._model_select.value]
        ds = self._datasets.get(m.get("dataset")) or {}
        lines = [
            f"*{m['description']}*" if m.get("description") else "",
            f"`{key}`",
            f"cameras: {', '.join(m.get('cameras', []))}",
            (f"dataset: `{os.path.basename(m['dataset_root'])}` ({m.get('dataset_episodes', '?')} ep)"
             if m.get("dataset_root") else f"dataset: `{m.get('dataset')}` ({ds.get('episodes', '?')} ep)"),
            f"horizon {m.get('horizon')}, n_action_steps {m.get('n_action_steps')}, "
            f"n_obs_steps {m.get('n_obs_steps')}",
            m.get("notes") or "",
            f"trial args: `{' '.join(self._trial_args(m))}`" if m.get("trial_args") else "",
        ]
        missing = self._missing_cameras(m)
        if missing:
            lines.append(f"**⚠ the server does not render {', '.join(missing)}** (launch_nodes --cameras)")
        fps = m.get("dataset_fps") or ds.get("fps")
        if fps and fps != self.s.control_hz:
            lines.append(f"**⚠ its dataset is {fps} fps; the server runs at {self.s.control_hz} Hz** "
                         "(Robot → Control Hz)")
        self._model_info.content = "  \n".join(line for line in lines if line)

    def _model_problem(self, model) -> str | None:
        """Por qué no se puede correr el modelo en este servidor (o None)."""
        missing = self._missing_cameras(model)
        if missing:
            return f"the server does not render {', '.join(missing)}"
        problem = self._inference_problem()
        return f"{problem} (Run → Policy → Inference)" if problem else None

    def _selected_model(self):
        """(etiqueta, modelo) elegido, o None si no se puede correr (avisa en el estado)."""
        if self._policy_proc is not None:
            self._policy_status.content = f"**Already running** {self._policy_label}: press Stop first"
            return None
        if self._model_select.value not in self._models:
            return None
        label = self._model_select.value
        _, model = self._models[label]
        problem = self._model_problem(model)
        if problem:
            self._policy_status.content = f"**Cannot run**: {problem}"
            return None
        return label, model

    def _run_policy(self):
        selected = self._selected_model()
        if selected is None:
            return
        label, model = selected
        if self._reset_first.value:
            self.s.reset_robot()
        self._start_client(
            ["scripts/run_env_sim.py", "--agent", "lerobot_diffusion",
             "--hz", str(self.s.control_hz), "--robot_port", str(self.s.zmq_port),
             "--checkpoint", model["path"], *self._dataset_args(model), *self._inference_args()],
            label, trials=False)

    @staticmethod
    def _trial_args(model) -> list:
        """Opciones de run_policy_trials.py con que se evaluó el modelo (trial_args de su entrada en
        configs/local_models.yaml, p. ej. "--noise_scheduler DDIM --num_inference_steps 16
        --hold_while_closing --latch_closed"): Trials lo corre igual que en el sim."""
        args = model.get("trial_args") or []
        return shlex.split(args) if isinstance(args, str) else [str(a) for a in args]

    @staticmethod
    def _dataset_args(model) -> list:
        """--dataset_root para los modelos cargados a mano (los del registro lo buscan solos)."""
        return ["--dataset_root", model["dataset_root"]] if model.get("dataset_root") else []

    def _start_client(self, args, label, trials: bool, reader=None):
        """Lanza un cliente (política, ensayos, GELLO o replay) en otro proceso; su salida va a
        esta terminal. reader(proc): hilo que la lee para mostrar el avance (los ensayos tienen uno)."""
        cmd = [sys.executable, *args]
        print(f"[Panel] {' '.join(cmd)}")
        reader = reader or (self._read_trials_output if trials else None)
        if reader is not None:
            # sin buffer para que la salida llegue al momento
            self._policy_proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"})
            threading.Thread(target=reader, args=(self._policy_proc,), daemon=True).start()
        else:
            self._policy_proc = subprocess.Popen(cmd)
        self._policy_label = label
        self._policy_trials = trials
        self._stop_deadline = None
        what = "trials of " if trials else ""
        self._policy_status.content = (f"**▶ Running** {what}{label} (pid {self._policy_proc.pid}); "
                                       "loading takes ~10 s, plus ~2 min to download a Hub model "
                                       "the first time")

    def _read_trials_output(self, proc):
        """Hilo: reenvía la salida de run_policy_trials.py y extrae el avance."""
        info = self._trial_info
        in_bar = False
        for line in proc.stdout:          # en modo texto, los \r de las barras de tqdm cortan líneas
            progress = re.search(r"(\d+)%\|", line)
            # las barras se reescriben en la misma línea de la terminal en vez de una por avance
            sys.stdout.write("\r" + line.rstrip("\n") if progress else ("\n" if in_bar else "") + line)
            in_bar = bool(progress)
            if progress and info.get("downloading"):
                info["loading"] = f"downloading the model from the Hub: {progress.group(1)}%"
            elif "[LeRobotDiffusionAgent] Downloading" in line:
                info["downloading"] = True
                info["loading"] = "downloading the model from the Hub (~1 GB, only the first time)..."
            elif "[LeRobotDiffusionAgent] Loading:" in line:
                info["downloading"] = False
                info["loading"] = "loading the weights..."
            elif "[LeRobotDiffusionAgent] Loading dataset metadata" in line:
                info["loading"] = "loading the dataset metadata..."
            elif "[LeRobotDiffusionAgent] Making pre-post processors" in line:
                info["loading"] = "preparing the normalization..."
            elif m := re.search(r"\[Trials\] (\d+)/(\d+)", line):
                info["loading"] = None
                info["done"] = int(m.group(1)) - 1     # el ensayo m.group(1) recién empieza
                info["total"] = int(m.group(2))
                info["last"] = line.split("— ", 1)[-1].strip()
            elif m := re.search(r"\[Trials\] (\d+) frames, error de agarre final ([\d.]+) m, mín ([\d.]+) m", line):
                info["done"] += 1
                info["result"] = (f"last: grasp error final {float(m.group(2)):.3f} m, "
                                  f"min {float(m.group(3)):.3f} m")
            elif m := re.search(r"\[Trials\] (\d+) frames, resultado: (\w+)", line):
                info["done"] += 1
                info["result"] = f"last: {m.group(2)} (marked by the operator)"
            elif m := re.search(r"\[Trials\] Resultados (?:de \S+ )?en (.+)", line):
                info.setdefault("roots", []).append(m.group(1).strip())

    def _stop_policy(self):
        if self._policy_proc is None or self._stop_deadline is not None:
            return
        self._policy_proc.send_signal(signal.SIGINT)   # como Ctrl+C: los scripts cierran limpio
        self._stop_deadline = time.monotonic() + STOP_TIMEOUT
        self._policy_status.content = f"Stopping {self._policy_label}..."

    def _poll_policy(self):
        proc = self._policy_proc
        if proc is None:
            return
        if self._policy_trials:
            self._show_trials_progress()
        code = proc.poll()
        if code is None:
            if self._stop_deadline is not None and time.monotonic() > self._stop_deadline:
                proc.kill()
            return
        self._last_client = {"label": self._policy_label, "code": code,
                             "stopped": self._stop_deadline is not None}
        if self._stop_deadline is not None:
            self._policy_status.content = f"Stopped {self._policy_label}"
        elif code == 0:
            self._policy_status.content = f"Finished {self._policy_label}"
        else:
            self._policy_status.content = f"**{self._policy_label} failed** (code {code}); see the terminal"
        if self._policy_trials:
            self._trial_info["end"] = self._policy_status.content
            self._show_trials_progress()
        self._policy_proc = None

    def _kill_policy(self):
        if self._policy_proc is not None and self._policy_proc.poll() is None:
            self._policy_proc.kill()

    # ── grabación ────────────────────────────────────────────────────────────
    def _build_recording_gui(self):
        rec = self.s.recorder
        # las carpetas de grabación son hermanas de la por defecto (p.ej. ~/data/bc_data/*)
        default = Path(os.path.expanduser(self.s.path))
        self._rec_base = default.parent
        with self.v.gui.add_folder("Recording"):
            self._rec_status = self.v.gui.add_markdown("")
            start = self.v.gui.add_button("Start", color="red")
            stop = self.v.gui.add_button("Stop")
            self._rec_folder = self.v.gui.add_dropdown(
                "Folder", [default.name], initial_value=default.name,
                hint=f"Where new recordings go (folders of {self._rec_base})")
            self._rec_new = self.v.gui.add_text("New folder", "", hint="Name of a folder to create")
            create = self.v.gui.add_button("Create Folder")
            self._rec_folder_info = self.v.gui.add_markdown("")
        # mismo camino que el teclado: tick() atiende la petición
        start.on_click(lambda _: setattr(rec, "_request", "start"))
        stop.on_click(lambda _: setattr(rec, "_request", "stop"))
        self._on_user(self._rec_folder, lambda h: self._set_rec_folder(h.value))
        self._on_click(create, self._create_rec_folder)
        self._refresh_rec_folders(default.name)

    def _refresh_rec_folders(self, select: str):
        names = sorted(d.name for d in self._rec_base.iterdir() if d.is_dir()) if self._rec_base.is_dir() else []
        self._rec_folder.options = sorted(set(names) | {select})
        self._rec_folder.value = select
        if hasattr(self, "_replay_source"):
            self._replay_source.options = self._rec_folder.options
        self._set_rec_folder(select)

    def _set_rec_folder(self, name: str):
        rec = self.s.recorder
        current = Path(os.path.expanduser(rec.default_root or self.s.path)).name
        if rec.active and name != current:
            self._rec_folder.value = current
            self._rec_folder_info.content = "**Stop the recording first**"
            return
        folder = self._rec_base / name
        rec.default_root = str(folder)
        episodes = sorted((d for d in folder.iterdir() if d.is_dir() and d.name.isdigit()),
                          key=lambda d: int(d.name)) if folder.is_dir() else []
        lines = [f"`{folder}`: {len(episodes)} episodes"]
        if episodes:
            # grabaciones con imágenes o solo estado (sim_clock=realtime): no conviene mezclarlas
            with_images = (episodes[-1] / "image_1").is_dir()
            lines[0] += f", last one {'with images' if with_images else 'state only'}"
            if getattr(self.s, "record_state_only", False) == with_images:
                now = "state only (realtime)" if self.s.record_state_only else "with images"
                lines.append(f"⚠ the server now records {now}: better another folder")
        self._rec_folder_info.content = "  \n".join(lines)

    def _create_rec_folder(self):
        name = self._rec_new.value.strip()
        if not re.fullmatch(r"[\w.-]+", name):
            self._rec_folder_info.content = "**New folder**: letters, digits, `_`, `-` or `.`"
            return
        if self.s.recorder.active:
            self._rec_folder_info.content = "**Stop the recording first**"
            return
        (self._rec_base / name).mkdir(parents=True, exist_ok=True)
        self._rec_new.value = ""
        self._refresh_rec_folders(name)

    # ── reproducción de grabaciones ──────────────────────────────────────────
    def _build_replay_gui(self):
        """Reproduce episodios grabados en uno o varios modos de control
        (scripts/xarm5/recordings/replay_recordings.py), para comparar los modos con la misma trayectoria."""
        real = not hasattr(self.s, "sim_clock")
        with self.v.gui.add_folder("Replay", expand_by_default=False):
            self._replay_source = self.v.gui.add_dropdown(
                "Source", list(self._rec_folder.options), initial_value=self._rec_folder.value,
                hint=f"Recording folder to replay (folders of {self._rec_base})")
            self._replay_episodes = self.v.gui.add_text(
                "Episodes", "", hint="Episode numbers, e.g. 0,2,5-7; empty = all")
            self._replay_modes = {m: self.v.gui.add_checkbox(m, True) for m in MODES}
            self._replay_record = self.v.gui.add_checkbox(
                "Record replays", True, hint="Save each replay as an episode in <source>_replay/<date>/<mode>/")
            self._replay_ask = self.v.gui.add_checkbox(
                "Ask before each", real,
                hint="Wait for Start in the Operator box (Policy folder) before each replay, "
                     "to set the scene again")
            start = self.v.gui.add_button("Replay", color="green")
            stop = self.v.gui.add_button("Stop")
            self._replay_status = self.v.gui.add_markdown("")
        self._replay_info = {}
        self._on_click(start, self._start_replay)
        self._on_click(stop, self._stop_policy)

    def _start_replay(self):
        if self._policy_proc is not None:
            return                        # el estado ya dice quién maneja el robot
        folder = self._rec_base / self._replay_source.value
        numbers = sorted(int(d.name) for d in folder.iterdir()
                         if d.is_dir() and d.name.isdigit()) if folder.is_dir() else []
        if not numbers:
            self._replay_info = {"note": f"**`{folder}` has no episodes**"}
            return
        try:
            episodes = parse_indices(self._replay_episodes.value, numbers[-1] + 1)
        except ValueError:
            self._replay_info = {"note": f"**Episodes**: numbers between {numbers[0]} and "
                                         f"{numbers[-1]}, e.g. 0,2,5-7"}
            return
        missing = sorted(set(episodes or []) - set(numbers))
        modes = [m for m, check in self._replay_modes.items() if check.value]
        if missing or not modes:
            self._replay_info = {"note": f"**Episodes {missing} do not exist**" if missing
                                 else "**Pick at least one mode**"}
            return
        cmd = ["scripts/xarm5/recordings/replay_recordings.py", str(folder), "--hz", str(self.s.control_hz),
               "--robot_port", str(self.s.zmq_port), "--modes", *modes,
               "--record" if self._replay_record.value else "--no-record",
               "--ask", str(bool(self._replay_ask.value))]
        if episodes is not None:
            cmd += ["--episodes", *map(str, episodes)]
        total = len(episodes if episodes is not None else numbers) * len(modes)
        self._replay_info = {"done": 0, "total": total, "now": "starting...", "results": []}
        self._start_client(cmd, "Replay", trials=False, reader=self._read_replay_output)

    def _read_replay_output(self, proc):
        """Hilo: reenvía la salida de replay_recordings.py y extrae el avance y los errores."""
        info = self._replay_info
        for line in proc.stdout:
            sys.stdout.write(line)
            if m := re.search(r"\[Replay\] (\d+)/(\d+) — (.+)", line):
                info["done"], info["now"] = int(m.group(1)) - 1, m.group(3).strip()
            elif m := re.search(r"\[Replay\] (\w+): error RMS ([\d.]+) rad, máx ([\d.]+) rad, "
                                r"final ([\d.]+) rad, retraso ([\d.]+) s", line):
                info["done"] += 1
                info["results"].append(f"{info['now']}: error RMS {m.group(2)} rad, "
                                       f"max {m.group(3)} rad, lag {m.group(5)} s")
            elif "[Replay]" in line and "se salta" in line:
                info["results"].append(f"{info['now']}: **skipped**, first pose too far (Reset Robot?)")
            elif m := re.search(r"\[Replay\] Resultados en (.+)", line):
                info["root"] = m.group(1).strip()

    def _update_replay_status(self):
        info = self._replay_info
        lines = []
        if "total" in info:
            running = self._policy_proc is not None and self._policy_label == "Replay"
            head = f"{info['done']}/{info['total']} replays"
            lines.append(f"● {head} — now {info['now']}" if running else head)
            lines += info["results"][-len(MODES):]          # los últimos, en rad
            if info.get("root"):
                lines.append(f"summary in `{info['root']}/summary.csv`")
        elif self._policy_proc is not None and self._policy_label != "Replay":
            lines.append(f"{self._policy_label} is driving the robot: press Stop first")
        if info.get("note"):
            lines.append(info["note"])
        self._replay_status.content = "  \n".join(lines)

    # ── vista previa ─────────────────────────────────────────────────────────
    def _build_preview_gui(self):
        # una casilla y una imagen por cámara; en el sim cada vista activa cuesta un render
        # (salvo que un cliente las esté pidiendo: entonces se reusan sus observaciones)
        self._previews = {}
        self._placing = False            # hay una pregunta con la grilla del tomate: vistas grandes
        panel = self.v.gui.add_panel()
        self._preview_panel = panel
        arrangements = load_camera_setup()["arrangements"]
        with panel.add_tab("Cameras", viser.Icon.CAMERA):
            # un arreglo (configs/camera_poses.yaml) marca de una vez sus cámaras
            arrangement = self.v.gui.add_dropdown(
                "Arrangement", ["custom", *arrangements], initial_value="3cam")
            # mientras se pone el tomate: las vistas en una sola imagen de 2 columnas (2 arriba, la tercera
            # centrada abajo), para ver las 3 sin scroll; las casillas y vistas sueltas se ocultan
            self._mosaic = self.v.gui.add_image(np.zeros((PREVIEW_H, PREVIEW_W, 3), np.uint8),
                                                label="Placing the tomato", format="jpeg", visible=False)
            self._arrangement = arrangement
            shown = set(PREVIEW_DEFAULT)
            if "base_rgb" not in self.s.preview_cameras:
                shown.add(PREVIEW_BASE_FALLBACK)
            checks = {name: self.v.gui.add_checkbox(name, name in shown)
                      for name in self.s.preview_cameras}
            for name, show in checks.items():
                image = self.v.gui.add_image(
                    np.zeros((PREVIEW_H, PREVIEW_W, 3), np.uint8), label=name,
                    format="jpeg", visible=show.value)
                show.on_update(lambda _, s=show, i=image: setattr(i, "visible", s.value))
                self._previews[name] = (show, image)
            if getattr(self.s, "camera_config_path", None):
                self._build_camera_setup_gui()
        panel.dock_left()
        panel.set_width(PREVIEW_PANEL_WIDTH)

        @arrangement.on_update
        def _(event):
            if event.client is None or arrangement.value == "custom":
                return
            selected = arrangements[arrangement.value]
            for name, check in checks.items():
                check.value = name in selected

    # ── qué RealSense va con cada nombre (robot real) ────────────────────────
    def _build_camera_setup_gui(self):
        """Por nombre de cámara: cuál RealSense conectada (serial, modelo, USB, puerto físico) y si se
        gira; Save escribe configs/xarm5_real.yaml y Save & restart nodes relanza los camera nodes, así
        las vistas de arriba muestran enseguida la nueva asignación (splatsim/robots/xarm_real/camera_setup.py)."""
        from splatsim.robots.xarm_real import camera_setup as cs
        self._cs = cs
        path = self.s.camera_config_path
        assigned = cs.read_assignments(path)
        with self.v.gui.add_folder("Camera setup", expand_by_default=False):
            self.v.gui.add_markdown(f"*Which RealSense goes with each name, saved in `{path}`. Cameras "
                                    "are matched by serial: moving one to another USB port changes nothing.*")
            self._cs_devices = self.v.gui.add_markdown("")
            self._cs_rows = {}
            for name, a in assigned.items():
                dd = self.v.gui.add_dropdown(f"{name} ({a['port']})", [self._cs_label(a["serial"], [])],
                                             hint="RealSense serial · model · USB · physical port")
                flip = self.v.gui.add_checkbox(f"{name} upside down", a["flip"],
                                               hint="Mounted upside down: the node rotates the image 180°")
                self._cs_rows[name] = (dd, flip)
            detect = self.v.gui.add_button("Detect cameras", icon=viser.Icon.REFRESH)
            save = self.v.gui.add_button_group("Apply", ["Save", "Save & restart nodes"])
            self._cs_status = self.v.gui.add_markdown("")
        self._cs_list = []
        detect.on_click(lambda _: threading.Thread(target=self._cs_detect, daemon=True).start())
        save.on_click(lambda e: threading.Thread(target=self._cs_save, args=(e.target.value != "Save",),
                                                 daemon=True).start())
        threading.Thread(target=self._cs_detect, daemon=True).start()

    @staticmethod
    def _cs_label(serial, devices) -> str:
        if serial is None:
            return "auto (detection order)"
        d = next((d for d in devices if d["serial"] == serial), None)
        if d is None:
            return f"{serial} · not connected"
        return f"{serial} · {d['model']} · USB {d['usb']} · port {d['port']}"

    def _cs_detect(self):
        cs = self._cs
        self._cs_devices.content = "*Detecting…*"
        try:
            devices = cs.list_realsense()
        except Exception as e:                                         # noqa: BLE001
            self._cs_devices.content = f"**Detection failed**: {e}"
            return
        self._cs_list = devices
        assigned = cs.read_assignments(self.s.camera_config_path)
        owner = {a["serial"]: n for n, a in assigned.items()}
        lines = []
        for d in devices:
            warn = " ⚠ **USB 2**: check the cable/port" if not d["usb"].startswith("3") else ""
            lines.append(f"- `{d['port']}` {d['model']} {d['serial']} USB {d['usb']} → "
                         f"{owner.get(d['serial'], '*unassigned*')}{warn}")
        missing = [f"{n} ({a['serial']})" for n, a in assigned.items()
                   if a["serial"] and a["serial"] not in {d["serial"] for d in devices}]
        if missing:
            lines.append(f"- ⚠ **not connected**: {', '.join(missing)}")
        nodes = cs.node_pids()
        lines.append(f"- camera nodes: {'running' if nodes else '**not running**'}")
        self._cs_devices.content = "  \n".join(lines) or "No RealSense connected"
        for name, (dd, flip) in self._cs_rows.items():
            current = assigned[name]["serial"]
            options = [self._cs_label(d["serial"], devices) for d in devices]
            label = self._cs_label(current, devices)
            if label not in options:
                options.append(label)
            options.append(self._cs_label(None, devices))
            dd.options = options
            dd.value = label
            flip.value = assigned[name]["flip"]

    def _cs_save(self, restart: bool):
        cs, path = self._cs, self.s.camera_config_path
        before = cs.read_assignments(path)
        changes = {}
        for name, (dd, flip) in self._cs_rows.items():
            serial = None if dd.value.startswith("auto") else dd.value.split(" · ")[0]
            changes[name] = {"serial": serial, "flip": bool(flip.value)}
        try:
            done = cs.save_assignments(path, changes)
        except (ValueError, OSError) as e:
            self._cs_status.content = f"**Not saved**: {e}"
            return
        moved = [n for n in changes if changes[n]["serial"] != before[n]["serial"]]
        notes = ["Saved: " + "; ".join(done) if done else "Nothing changed in the file"]
        if moved:
            notes.append(f"⚠ intrinsics and pose of {', '.join(moved)} in the yaml were measured with the "
                         "camera it had before: recalibrate if the camera itself changed")
        if restart:
            self._cs_status.content = "  \n".join(notes + ["*Restarting camera nodes…*"])
            try:
                notes.append(cs.restart_nodes(path))
            except Exception as e:                                     # noqa: BLE001
                notes.append(f"**Restart failed**: {e}")
            time.sleep(4.0)
            tail = cs.log_tail()
            if tail:
                notes.append("```\n" + tail + "\n```")
        elif done:
            notes.append("Restart the camera nodes to apply it")
        self._cs_status.content = "  \n".join(notes)
        self._cs_detect()

    # ── tomate a mano (robot real) ───────────────────────────────────────────
    def _build_target_gui(self):
        """Robot real: dónde poner el tomate para demostraciones con GELLO. Proyecta una grilla en las
        vistas de cámara y marca una posición, de la grilla o aleatoria en el rango de "Random
        Position" del sim (configs/apple_grid.yaml); las grabaciones que empiezan después la guardan
        en su meta.json. Durante los ensayos manda la grilla de run_policy_trials.py."""
        self._target_show = None
        if not getattr(self.s, "camera_intrinsics", None) or not hasattr(self.s, "recorder"):
            return                       # el sim pone el tomate él mismo (pestaña Scene)
        self._target_grid, self._target_index, self._target, self._target_source = [], None, None, None
        self._target_was_recording = False
        with self.v.gui.add_folder("Tomato target", expand_by_default=False):
            self._target_show = self.v.gui.add_checkbox(
                "Show on cameras", False,
                hint="Draws the grid (white dots) and the target (magenta circle) on the camera views")
            self._target_grid_file = self.v.gui.add_dropdown("Grid", list(TARGET_GRIDS),
                                                             initial_value=EVAL_GRID_PATH)
            self._target_pick = self.v.gui.add_dropdown("Position", ["none"])
            rand = self.v.gui.add_button("Random Position",
                                         hint="A point in the random range of configs/apple_grid.yaml, "
                                              "as Random Position in the sim")
            self._target_auto = self.v.gui.add_checkbox(
                "New random after recording", True,
                hint="When a recording stops with a random target, draws the next one")
            self._target_info = self.v.gui.add_markdown("")
        self._on_user(self._target_show, lambda h: self._show_target_views(h.value))
        self._on_user(self._target_grid_file, lambda h: self._load_target_grid(h.value))
        self._on_user(self._target_pick, lambda h: self._pick_target(h.value))
        self._on_click(rand, self._random_target)
        self._load_target_grid(self._target_grid_file.value)

    def _show_target_views(self, show: bool):
        """Activa las vistas donde se puede dibujar la grilla (cámaras con intrínsecos)."""
        if not show:
            return
        for name in self.s.camera_intrinsics:
            if name in self._previews:
                self._previews[name][0].value = True
                self._previews[name][1].visible = True

    def _load_target_grid(self, path: str):
        self._target_grid = [tuple(float(v) for v in p) for p in load_grid(path)]
        self._target_pick.options = ["none", *(f"#{i}" for i in range(len(self._target_grid)))]
        if self._target_source == "grid":
            self._set_target(None, None, None)
        self._target_pick.value = "none"
        self._show_target_info()

    def _pick_target(self, value: str):
        if value == "none":
            if self._target_source == "grid":
                self._set_target(None, None, None)
            return
        i = int(value[1:])
        self._set_target(self._target_grid[i], i, "grid")

    def _random_target(self):
        """Como AppleController.random_position del sim, con el rango guardado al momento."""
        from splatsim.robots.xarm.config import APPLE_HEMISPHERE, APPLE_RANGE

        try:
            shape, hemisphere = load_random_shape(APPLE_HEMISPHERE)
            if shape == "hemisphere":
                p = sample_hemisphere(hemisphere)
            else:
                rng = load_random_range(APPLE_RANGE)
                p = [float(np.random.uniform(*rng[a])) for a in "xyz"]
        except ValueError as e:
            self._target_info.content = f"**Random Position**: {e}"
            return
        self._target_pick.value = "none"
        self._set_target(tuple(round(v, 4) for v in p), None, "random")
        if not self._target_show.value:
            self._target_show.value = True
            self._show_target_views(True)

    def _set_target(self, target, index, source):
        self._target, self._target_index, self._target_source = target, index, source
        rec = self.s.recorder
        if target is None:
            rec.default_metadata = None
        else:
            meta = {"tomato_target": list(target), "tomato_target_source": source}
            if source == "grid":
                meta.update(grid_path=self._target_grid_file.value, pos_idx=index)
            rec.default_metadata = meta
        self._show_target_info()

    def _show_target_info(self):
        if self._target is None:
            text = f"{len(self._target_grid)} positions in the grid, no target"
        else:
            where = f"#{self._target_index}" if self._target_source == "grid" else "random"
            text = (f"Target ({where}): x {self._target[0]:.3f}, y {self._target[1]:.3f}, "
                    f"z {self._target[2]:.3f} m  \nsaved in meta.json of the next recordings")
        self._target_info.content = text

    def _update_target(self):
        """Tras una grabación con objetivo aleatorio, sortea el siguiente (si está marcado)."""
        if self._target_show is None:
            return
        recording = self.s.recorder.active
        if (self._target_was_recording and not recording and self._target_source == "random"
                and self._target_auto.value):
            self._random_target()
        self._target_was_recording = recording

    def _update_preview(self):
        names = [name for name, (show, _) in self._previews.items() if show.value]
        if not names:
            return
        try:
            images = self.s.preview_images(names, max_age=2 * PREVIEW_PERIOD)
        except TimeoutError as e:
            # camera node caído o reiniciándose (Camera setup): no tumba el lazo del servidor
            print(f"[Panel] {e}")
            self._last_preview = time.monotonic() + 3.0
            return
        drawn = {name: self._draw_target(name, img) for name, img in images.items()}
        if self._placing:
            # bases arriba (izquierda | derecha), muñeca abajo al centro
            order = sorted((n for n in names if n in drawn), key=lambda n: (n.startswith("wrist"), n))
            self._mosaic.image = preview_mosaic([(name, drawn[name]) for name in order])
            return
        for name, img in drawn.items():
            self._previews[name][1].image = img[::2, ::2]

    def _set_placing_view(self, placing: bool):
        """Mosaico grande mientras se pone el tomate; al responder, las vistas sueltas de siempre."""
        self._placing = placing
        self._preview_panel.set_width(PLACING_PANEL_WIDTH if placing else PREVIEW_PANEL_WIDTH)
        self._mosaic.visible = placing
        self._arrangement.visible = not placing
        for show, image in self._previews.values():
            show.visible = not placing
            image.visible = show.value and not placing
        self._last_preview = 0.0         # redibuja ya

    def _draw_target(self, name, img):
        """La imagen con la grilla del tomate y la posición pedida, mientras el operador la pone."""
        op = getattr(self.s, "operator", None)
        if op is not None and op.text is not None and (op.grid is not None or op.target is not None):
            grid, target_index, target = op.grid, op.target_index, op.target
        elif getattr(self, "_target_show", None) is not None and self._target_show.value:
            grid, target_index, target = self._target_grid, self._target_index, self._target
        else:
            return img
        if name not in self._projectors:
            self._projectors[name] = self._make_projector(name)
        projector = self._projectors[name]
        if not projector:
            return img
        try:
            from splatsim.robots.station.target_overlay import draw_grid

            joints = self.s.urdf_joint_positions()
            out = draw_grid(img, projector, joints, grid, target_index, target)
            cover = getattr(op, "leaf_cover", None) if op is not None and op.text is not None else None
            if cover:                    # todas las cámaras: la de la hoja con su objetivo, las demás despejadas
                out = self._draw_leaf_cover(name, op, cover, img, out, projector, joints, grid, target_index, target)
            return out
        except Exception as e:   # la vista sigue aunque falle el dibujo
            print(f"[Panel] No se pudo dibujar la grilla en {name}: {e}")
            self._projectors[name] = False
            return img

    def _draw_leaf_cover(self, name, op, cover, img, out, projector, joints, grid, target_index, target):
        """Mide cuánto del tomate tapa la hoja en esta cámara (en la imagen sin dibujos) y lo dibuja sobre out;
        deja la medición en op.leaf_cover_measured[name] para run_policy_trials.py. En la cámara de la hoja
        el objetivo es su %; en las demás, 0 (deben quedar despejadas). camera None: sin hoja en ninguna."""
        from splatsim.robots.station.occlusion_overlay import OcclusionMeter, draw_occlusion
        from splatsim.robots.station.target_overlay import TOMATO_RADIUS

        if getattr(self, "_leaf_meter", None) is None:
            self._leaf_meter = OcclusionMeter()
            self._leaf_meter_prompt = {}
        key = (cover.get("key"), name)         # referencia del tomate entero por cámara
        if self._leaf_meter_prompt.get(name) != op.id:   # pregunta nueva: "Re-measure" pide borrar la referencia
            self._leaf_meter_prompt[name] = op.id
            if cover.get("reset"):
                self._leaf_meter.reset(key)
        point = target if target is not None else (grid[target_index] if grid and target_index is not None else None)
        if point is None:
            return out
        (u, v), z = (a[0] for a in projector.project(joints, [point]))
        if z <= 0:
            return out
        m = self._leaf_meter.measure(img, (u, v), projector.fx * TOMATO_RADIUS / z, key)
        measured = op.leaf_cover_measured if isinstance(op.leaf_cover_measured, dict) else {}
        measured[name] = m
        op.leaf_cover_measured = measured
        leaf_here = cover.get("camera") == name
        return draw_occlusion(out, m, float(cover.get("target", 0)) if leaf_here else 0.0,
                              float(cover.get("tolerance", 10)), clear=not leaf_here)

    def _make_projector(self, name):
        """Proyector de la cámara: intrínsecos de configs/xarm5_real.yaml y la pose del URDF (wrist_rgb)
        o una fija del archivo (bases); False si falta algo."""
        intrinsics = (getattr(self.s, "camera_intrinsics", None) or {}).get(name)
        pose = (getattr(self.s, "camera_poses", None) or {}).get(name)
        path = getattr(self.s, "urdf_path", None)
        if not intrinsics or (pose is None and (name != TARGET_CAMERA or not path)):
            return False
        try:
            from splatsim.robots.station.target_overlay import FixedProjector, WristProjector

            if pose is not None:
                return FixedProjector(pose["xyz"], pose["rpy"], intrinsics)
            return WristProjector(path, intrinsics)
        except Exception as e:
            print(f"[Panel] Sin grilla en {name}: {e}")
            return False

    # ── loop ─────────────────────────────────────────────────────────────────
    def update(self) -> None:
        """Llamar cada tick del serve_loop, con el lock tomado."""
        while not self._actions.empty():
            fn, args = self._actions.get()
            fn(*args)

        now = time.monotonic()
        if now - self._last_status > STATUS_PERIOD:
            self._last_status = now
            self._update_status()
        if now - self._last_preview > PREVIEW_PERIOD:
            self._last_preview = now
            self._update_preview()
        if now - self._last_tools > TOOLS_PERIOD:
            self._last_tools = now
            self._update_tools()
        if now - self._last_urdf > URDF_PERIOD:
            self._last_urdf = now
            self._update_urdf()

    def _update_operator(self):
        """Muestra la pregunta pendiente al operador con un botón por opción (o la oculta)."""
        op = getattr(self.s, "operator", None)
        if op is None:
            return
        state = (op.id, op.text is None)
        if state == self._op_shown:
            return
        self._op_shown = state
        if self._op_buttons is not None:
            self._op_buttons.remove()
            self._op_buttons = None
        placing = op.text is not None and (op.grid is not None or op.target is not None)
        if not placing and getattr(self, "_placing", False):
            self._set_placing_view(False)
        if op.text is None:
            self._op_folder.visible = False
            return
        self._op_text.content = f"**{op.text}**"
        if op.grid is not None or op.target is not None:
            # las vistas donde se puede dibujar la grilla (cámaras con intrínsecos en el archivo)
            for name in getattr(self.s, "camera_intrinsics", None) or {}:
                if name in self._previews:
                    self._previews[name][0].value = True
            if getattr(self, "_preview_panel", None) is not None:
                # vistas grandes para alinear el tomate con la grilla; al responder vuelven a su tamaño
                self._set_placing_view(True)
            self._op_text.content += ("\n\nIn the camera views: magenta circle = where the tomato "
                                      "goes, white dots = the other grid positions.")
            cover = getattr(op, "leaf_cover", None)
            if cover:
                self._op_text.content += (
                    (f"\n\nIn {cover.get('camera')}: the bar shows how much of the tomato the leaf covers "
                     f"(target {cover.get('target'):g}%); the other views must stay clear (0%)."
                     if cover.get("camera") else "\n\nNo leaf this time: every view must stay clear (0%).")
                    + " The blue circle is the whole tomato it measured: "
                    "if the leaf was already in front when this question opened, press Re-measure with the "
                    "leaf out of view first.")
        with self._op_folder:
            self._op_buttons = self.v.gui.add_button_group("Answer", op.options)
        prompt_id = op.id
        self._op_buttons.on_click(lambda e: op.reply(prompt_id, e.target.value))
        self._op_folder.visible = True

    def _update_status(self):
        if self._arm_status is not None:
            problem = self.s.arm_status()
            self._arm_status.content = (
                f"**⚠ Arm stopped** ({problem}): commands are paused. Release the emergency stop, "
                "then Enable arm" if problem else "Arm ready")
        if self._gripper_status is not None:
            self._gripper_status.content = self.s.external_gripper.status_text()
        self._poll_policy()
        self._update_gello_status()
        self._update_floor()
        self._update_replay_status()
        if self._mode.value != self.s.control_mode:   # cambiado por un cliente (p.ej. el replay)
            self._mode.value = self.s.control_mode
        self._update_operator()
        self._update_target()
        rec = self.s.recorder
        self._rec_status.content = (
            f"**● Recording** — {rec._length} frames in `{rec._folder}`" if rec.active
            else "Idle (also `r`/`s` + Enter in the terminal)")

        pose = self.s.get_current_ee_pose()
        if pose is not None:
            pos, quat = pose
            self._ee.position, self._ee.wxyz = pos, xyzw_to_wxyz(quat)
        self._update_status_extra()

    def _update_status_extra(self):
        """Estado propio de cada backend (se llama cada STATUS_PERIOD)."""
