"""
Servidor PyBullet + Gaussian Splat para el xArm5 Lite.
Clase delgada: orquesta componentes que viven en sus propios archivos. La escena (robot, objetos,
splats) la carga XArm5SimBase (sim_base.py).
"""
import threading  # noqa: I001
import time

import numpy as np

from splatsim.utils.render.camera_setup import base_camera_poses
from splatsim.utils.render.occlusion import fruit_indices, measure_camera
from splatsim.utils.scene.scene_variation import tilt_about_point, turn_about_own_z
from splatsim.utils.robot_splat_render_utils import get_curr_link_states

# antes que gaussian_renderer: importar gaussian_splatting agrega su carpeta al path
from .sim_base import XArm5SimBase  # noqa: I001
from gaussian_renderer import render  # noqa: E402

from .apple import AppleController
from .flex_base import FlexibleBase
from .peduncle import PeduncleCutter
from .cameras import AppleCamera, BaseCamera, WristCamera
from splatsim.robots.joint_controller import ControllerGains, JointController

from .config import (
    APPLE_NAME,
    IDLE_STEP_AFTER,
    MAX_REALTIME_STEP,
    LOW_LEVEL_HZ,
    LOOP_HZ,
    MAX_RECORD_SECONDS,
    NUM_DOFS,
    RECORD_EVERY,
    CONTROL_HZ,
    SIM_CLOCKS,
    SIM_DT,
    SIM_MAX_DELTA,
    TELEOP_MAX_RECORD_SECONDS,
)
from .debug_ui import (
    AppleWindow,
    BaseCameraTuner,
    ResetJointsButton,
    SaveCameraPosesButton,
)
from .gripper import GRIPPERS
from .occluders import OccluderSet
from .preview import PreviewStream
from splatsim.robots.station.operator import OperatorMixin, OperatorPrompt
from splatsim.robots.station.recorder import TrajectoryRecorder, to_uint8_image
from .trail import EETrail


class XArm5PybulletRobotServerCamera(OperatorMixin, XArm5SimBase):
    # métodos que el cliente puede llamar por ZMQ además de los de ZMQRobotServer
    REMOTE_METHODS = ("reset_robot", "set_tomato_tilt", "start_recording", "stop_recording", "get_preview",
                      "set_control_mode", "operator_prompt", "operator_answer", "operator_leaf_cover", "measure_occlusion",
                      "place_trial_leaf", "robot_urdf", "set_camera_jitter", "set_background_leaves")

    def __init__(self, traj_save_path: str | None = None, move_apple: bool = False,
                 show_apple_window: bool = True, control_hz: int = CONTROL_HZ,
                 gui: str = "viser", panel_port: int = 8080, control_mode: str = "position",
                 sim_clock: str = "fixed", occluders: str | None = None, trail: bool = False,
                 flex_base_hz: float = 0.0, flex_base_zeta: float = 0.03, flex_base_gain: float = 1.0,
                 shaper_hz: float = 0.0, shaper_zeta: float = 0.03,
                 **kwargs):
        """gui: "viser" (panel web en http://localhost:<panel_port>), "pybullet"
        (sliders y botones de PyBullet; --move_apple agrega los de la manzana) o "none" (sin
        controles: solo lo que pidan los clientes por ZMQ, p.ej. ensayos automáticos).
        control_mode: position / interp / velocity (ver splatsim/robots/joint_controller.py),
        la misma ley que usa el driver real del xArm5.
        sim_clock: quién avanza la física. "fixed": cada comando avanza exactamente 1/control_hz
        simulado (dt fijo por frame aunque el cliente vaya más lento; políticas y ensayos).
        "realtime": el serve_loop la avanza continuamente al ritmo del reloj y los comandos solo
        cambian el objetivo (teleoperación con GELLO); las grabaciones guardan solo el estado,
        un frame por comando, y las imágenes se renderizan después con
        scripts/xarm5/recordings/render_recordings.py.
        occluders: archivo con hojas recortadas del splat que se agregan a la escena (ver
        splatsim/robots/xarm/occluders.py); None = ninguna.
        trail: dibuja el recorrido del efector durante cada grabación (líneas de PyBullet).
        flex_base_hz: > 0 simula la base flexible del robot real (splatsim/robots/xarm/flex_base.py) con
        ese modo, amortiguamiento flex_base_zeta y ganancia flex_base_gain; 0 = base rígida.
        shaper_hz / shaper_zeta: input shaper ZV del modo vtrack (joint_controller.py); 0 = sin shaper."""
        if sim_clock not in SIM_CLOCKS:
            raise ValueError(f"sim_clock debe ser uno de {SIM_CLOCKS}, no {sim_clock!r}")
        self.sim_clock = sim_clock
        # traj_save_path se acepta por compatibilidad pero no se usa (igual que antes)
        self._num_dofs = NUM_DOFS
        self.control_hz = control_hz
        self.zmq_port = kwargs.get("port", 5556)  # para lanzar clientes desde el panel
        # cada comando avanza exactamente 1/control_hz s simulados
        self.steps_per_command = round((1 / control_hz) / SIM_DT)
        # lazo articular a LOW_LEVEL_HZ dentro de cada comando, como el hilo del driver real
        self.steps_per_tick = round((1 / LOW_LEVEL_HZ) / SIM_DT)
        # en sim el tope por tick es más holgado que en el xArm real (ver SIM_MAX_DELTA)
        self.joint_ctrl = JointController(control_mode, 1 / control_hz,
                                          ControllerGains(max_delta=SIM_MAX_DELTA, shaper_hz=shaper_hz,
                                                          shaper_zeta=shaper_zeta))
        self._holding = True             # en reposo el brazo se sostiene en su posición
        print(f"[xArm5] control_mode={control_mode}")
        print(f"[xArm5] control_hz={control_hz} → {self.steps_per_command} pasos por comando"
              + (" (sim_clock=realtime: la física sigue al reloj)" if sim_clock == "realtime" else ""))
        # el hilo ZMQ, el serve_loop y el recorder comparten PyBullet y el renderer
        self.lock = threading.RLock()
        # el splat deformado (prep_image_rendering) es uno solo: un render a la vez. Se toma
        # después de self.lock (nunca al revés), así la vista previa renderiza sin frenar la física
        self.render_lock = threading.Lock()
        self.sim_steps = 0               # pasos de simulación dados vía _step()
        self._tick_left = 0              # pasos que faltan para el próximo tick del lazo articular
        self._rt_last = time.monotonic() # realtime: última vuelta del serve_loop
        self._rt_acc = 0.0               # realtime: pasos pendientes (fracción incluida)
        self._preview = None             # PreviewStream, se crea con el primer get_preview
        self.operator = OperatorPrompt()  # preguntas de un cliente que el panel muestra
        self._last_images = {}           # cámaras de la última observación (vista previa del panel)
        self._last_images_time = 0.0
        self._last_command_time = 0.0    # time.monotonic() del último comando
        self._last_command = None        # último objetivo recibido (se graba como joint_command)
        # el recorder no toca la escena en su constructor, así que es seguro crearlo antes
        self.recorder = TrajectoryRecorder(
            self, MAX_RECORD_SECONDS, RECORD_EVERY, state_only_max_seconds=TELEOP_MAX_RECORD_SECONDS)
        self.gripper = None  # se crea en setup_gripper(), que XArm5SimBase llama en su __init__
        self.occluders = None
        self.flex_base = None            # base flexible (flex_base_hz > 0), se crea tras cargar el URDF
        self.tomato_yaw = 0.0            # restore_state gira los objetos esto alrededor de su z (rad)
        # [inclinación, azimut] (rad): el tomate gira alrededor del punto de corte del pedúnculo; lo usan
        # restore_state (render_recordings.py) y set_object_pose del tomate (set_tomato_tilt, ensayos)
        self.tomato_tilt = None
        super().__init__(**kwargs)
        if flex_base_hz > 0:
            self.flex_base = FlexibleBase(self.pybullet_client, self.dummy_robot, flex_base_hz,
                                          flex_base_zeta, flex_base_gain)
            print(f"[xArm5] base flexible: {flex_base_hz} Hz, ζ={flex_base_zeta}, ganancia {flex_base_gain}")
        if occluders:
            self.occluders = OccluderSet(self, occluders)

        self.peduncle = None
        self.apple = AppleController(self, movable=move_apple and gui == "pybullet")
        self.peduncle = PeduncleCutter.for_server(self)
        base_cams = [BaseCamera(self, name, xyz, rpy)
                     for name, (xyz, rpy) in base_camera_poses(
                         overrides=self.object_config[self.robot_name].get("base_camera_poses")).items()]
        self.cameras = {cam.name: cam for cam in base_cams}
        wrist_cam = WristCamera(self)
        self.cameras[wrist_cam.name] = wrist_cam
        apple_cam = AppleCamera(self, self.apple)
        self.cameras[apple_cam.name] = apple_cam
        unknown = set(self.camera_names) - set(self.cameras)
        if unknown:
            raise ValueError(f"Cámaras desconocidas {sorted(unknown)}; disponibles: {sorted(self.cameras)}")

        # controles: cada uno tiene update(), que el serve_loop llama con el lock tomado
        if gui == "viser":
            from .panel import SimPanel  # viser solo hace falta con este modo
            c = self.pybullet_client
            c.configureDebugVisualizer(c.COV_ENABLE_GUI, 0)  # oculta el panel lateral de PyBullet
            self.controls = [SimPanel(self, base_cams, port=panel_port)]
        elif gui == "pybullet":
            self.controls = [*(BaseCameraTuner(self, cam) for cam in base_cams),
                             SaveCameraPosesButton(self, base_cams),
                             ResetJointsButton(self)]
        elif gui == "none":
            self.controls = []
        else:
            raise ValueError(f"gui debe ser 'viser', 'pybullet' o 'none', no {gui!r}")
        self.apple_window = AppleWindow(show_apple_window)
        self.trail = EETrail(self) if trail else None
        self.recorder.start_keyboard_listener()

    # ── métodos que llama XArm5SimBase: delegadores de una línea ─────────────
    def setup_gripper(self):
        # gripper de la escena en objects.yaml: xarm (por defecto) o hand_held_xl330
        kind = self.object_config[self.robot_name].get("gripper", "xarm")
        self.gripper = GRIPPERS[kind](self)
        self.gripper.setup()

    def move_gripper(self, open_length, velocity=2):
        self.gripper.move(open_length, velocity)

    def get_current_gripper_state(self):
        return self.gripper.base_state()

    def num_dofs(self) -> int:
        return NUM_DOFS

    def get_joint_state(self) -> np.ndarray:
        """6 DOF: 5 joints del brazo + gripper normalizado."""
        with self.lock:
            arm = [self.pybullet_client.getJointState(self.dummy_robot, i)[0]
                   for i in range(1, 6)]
            return np.array([*arm, self.gripper.get_state()])

    def _step(self, n: int = 1) -> None:
        for _ in range(n):
            self.pybullet_client.stepSimulation()
            if self.flex_base is not None:  # antes del gripper: la cortadora sigue a los links movidos
                self.flex_base.update(SIM_DT)
            if self.gripper is not None:    # sin use_gripper no se crea
                self.gripper.follow()       # gripper v4: mandíbula y bastón siguen al horn
        self.sim_steps += n

    def _advance(self, n: int) -> None:
        """Avanza n pasos con el lazo articular: un tick del controlador cada steps_per_tick."""
        while n > 0:
            if self._tick_left == 0:
                kind, values = self.joint_ctrl.step(
                    self._arm_positions(), self.sim_steps * SIM_DT, self.steps_per_tick * SIM_DT)
                self._apply_arm_command(kind, values)
                self._tick_left = self.steps_per_tick
            k = min(n, self._tick_left)
            self._step(k)
            self._tick_left -= k
            n -= k
        if self.peduncle is not None:
            self.peduncle.update()

    def _arm_positions(self) -> np.ndarray:
        return np.array([self.pybullet_client.getJointState(self.dummy_robot, i)[0]
                         for i in range(1, 6)])

    def _apply_arm_command(self, kind: str, values) -> None:
        c = self.pybullet_client
        for i in range(1, 6):
            if kind == "position":
                c.setJointMotorControl2(self.dummy_robot, i, c.POSITION_CONTROL,
                                        targetPosition=values[i - 1], force=500)
            else:
                c.setJointMotorControl2(self.dummy_robot, i, c.VELOCITY_CONTROL,
                                        targetVelocity=values[i - 1], force=500)

    def set_control_mode(self, mode: str) -> None:
        """Cambia el modo de control; el próximo comando parte de la posición actual."""
        with self.lock:
            self.joint_ctrl = JointController(mode, self.joint_ctrl.nominal_period, self.joint_ctrl.g)
            self._hold()
        print(f"[xArm5] control_mode={mode}")

    def _hold(self) -> None:
        """Sostiene el brazo donde está (p.ej. al quedar sin comandos en modo velocidad)."""
        q = self._arm_positions()
        self._apply_arm_command("position", q)
        self.joint_ctrl.reset(q, self.sim_steps * SIM_DT)
        self._holding = True

    def command_joint_state(self, joint_state: np.ndarray) -> None:
        assert len(joint_state) == self.num_dofs()
        with self.lock:
            now = self.sim_steps * SIM_DT
            if self._holding:            # retoma desde la posición actual, sin saltos
                self.joint_ctrl.reset(self._arm_positions(), now)
                self._holding = False
            elif self.sim_clock == "realtime":
                # periodo real entre objetivos para interp/velocity (el cliente puede ir bajo
                # control_hz, p.ej. si pide imágenes en cada vuelta)
                period = min(time.monotonic() - self._last_command_time, MAX_REALTIME_STEP)
                self.joint_ctrl.nominal_period = 0.8 * self.joint_ctrl.nominal_period + 0.2 * period
            self.joint_ctrl.set_target(joint_state[:5], now)
            if self.use_gripper:
                self.gripper.command(joint_state[-1])
            if self.sim_clock == "fixed":
                # cada comando avanza exactamente 1/control_hz s simulados (frames con dt fijo),
                # empezando un tick del lazo articular
                self._tick_left = 0
                self._advance(self.steps_per_command)
            # con realtime la física la avanza el serve_loop
            self._last_command_time = time.monotonic()
            self._last_command = np.array(joint_state, dtype=float)
            self.recorder.on_command()

    def _idle(self) -> bool:
        """Sin comandos recientes: el cliente se detuvo (o no hay)."""
        after = IDLE_STEP_AFTER
        if self.sim_clock == "realtime":   # un cliente lento no cuenta como detenido
            after = max(after, 3 * self.joint_ctrl.nominal_period)
        return time.monotonic() - self._last_command_time > after

    def set_control_hz(self, hz: int) -> str | None:
        """Cambia la frecuencia de comandos (el --hz con que se lanzó); devuelve el motivo si no se
        puede. Debe dividir la frecuencia de la física para que cada comando sea un número entero
        de pasos (dt exacto por frame)."""
        steps = (1 / hz) / SIM_DT if hz > 0 else 0
        if hz <= 0 or abs(steps - round(steps)) > 1e-6:
            divisors = [d for d in range(1, 61) if round(1 / SIM_DT) % d == 0]
            return (f"{hz} Hz does not divide the physics rate ({round(1 / SIM_DT)} Hz); "
                    f"use one of {', '.join(map(str, divisors))}")
        with self.lock:
            if self.recorder.active:
                return "stop the recording first (its frames would mix two time steps)"
            self.control_hz = hz
            self.steps_per_command = round(steps)
            self.joint_ctrl.nominal_period = 1 / hz
        print(f"[xArm5] control_hz={hz} → {self.steps_per_command} pasos por comando")
        return None

    def set_sim_clock(self, clock: str) -> None:
        if clock not in SIM_CLOCKS:
            raise ValueError(f"sim_clock debe ser uno de {SIM_CLOCKS}, no {clock!r}")
        with self.lock:
            if self.recorder.active:
                self.recorder.stop()     # una grabación no mezcla frames con y sin imágenes
            self.sim_clock = clock
            self.joint_ctrl.nominal_period = 1 / self.control_hz
            self._rt_last, self._rt_acc = time.monotonic(), 0.0
        print(f"[xArm5] sim_clock={clock}")

    def set_tomato_tilt(self, tilt=None) -> None:
        """[inclinación, azimut] (rad) para los próximos set_object_pose del tomate; None la quita."""
        self.tomato_tilt = list(tilt) if tilt else None

    def set_object_pose(self, object_name, position, orientation, *args, **kwargs) -> None:
        # mismos nombres que sim_base: el servidor ZMQ la llama con **kwargs (object_name=, orientation=)
        if self.tomato_tilt and self.peduncle is not None and object_name == APPLE_NAME:
            position, orientation = tilt_about_point(position, orientation, self.peduncle.stem["cut"],
                                                     *self.tomato_tilt)
            position, orientation = np.asarray(position), np.asarray(orientation)
        with self.lock:  # también se llama desde el hilo ZMQ
            super().set_object_pose(object_name, position, orientation, *args, **kwargs)
            if self.peduncle is not None:   # el único objeto es el tomate
                self.peduncle.reset()

    def prep_image_rendering(self, data, cached_link_states=None):
        super().prep_image_rendering(data, cached_link_states=cached_link_states)
        # los objetos (el tomate) van después de la escena y antes de los oclusores
        start = self.gaussians_backup._xyz.shape[0]
        self._object_gaussians = slice(start, self.robot_gaussian._xyz.shape[0])
        if not hasattr(self, "_fruit"):     # la oclusión se mide sobre el fruto y el tallo, sin la rama
            self._fruit = None
            if len(self.object_gaussians) == 1:
                name = self.splat_object_name_list[0]
                self._fruit = fruit_indices(self.object_config[name], self.object_gaussians[0].get_xyz.detach())
        if self._fruit is not None:
            self._object_gaussians = self._fruit + start
        if self.occluders is not None:
            self.occluders.append_to(self.robot_gaussian)

    def render_image(self, camera_name, cached_link_states=None):
        if camera_name not in self.cameras:
            raise ValueError(f"Unknown camera name {camera_name}")
        camera = self.cameras[camera_name].get()
        if camera is None:
            return None
        return render(camera, self.robot_gaussian, self.pipeline, self.background)["render"]

    # ── interfaz de backend (splatsim/robots/station: panel y recorder) ──────
    def clock(self) -> float:
        """Tiempo de las grabaciones: el simulado."""
        return self.sim_steps * SIM_DT

    @property
    def record_state_only(self) -> bool:
        return self.sim_clock == "realtime"

    @property
    def control_mode(self) -> str:
        return self.joint_ctrl.mode

    @property
    def urdf_path(self) -> str:
        """El URDF del robot de la escena (el mismo que carga PyBullet)."""
        return self.object_config[self.robot_name]["urdf_path"][0]

    def urdf_joint_positions(self) -> dict:
        """Posición de cada articulación de PyBullet por su nombre en el URDF."""
        c = self.pybullet_client
        with self.lock:
            if getattr(self, "_joint_names", None) is None:
                self._joint_names = [c.getJointInfo(self.dummy_robot, i)[1].decode()
                                     for i in range(c.getNumJoints(self.dummy_robot))]
            return {name: c.getJointState(self.dummy_robot, i)[0]
                    for i, name in enumerate(self._joint_names)}

    def robot_base_pose(self):
        with self.lock:
            return self.pybullet_client.getBasePositionAndOrientation(self.dummy_robot)

    @property
    def preview_cameras(self) -> list[str]:
        """Cámaras que se pueden ver en el panel (todas las del splat, no solo las grabadas)."""
        return list(self.cameras)

    def preview_images(self, names, max_age: float) -> dict:
        """uint8 HxWx3 por cámara: las de la última observación o la vista previa en curso si
        tienen menos de max_age s; las que falten se renderizan. Con sim_clock=realtime se
        piden al hilo de vista previa (que renderiza fuera del lock), así el panel no frena la
        física: pueden faltar las del primer pedido."""
        if self.sim_clock == "realtime":
            frame = self.get_preview(list(names))
            return dict(frame["images"]) if frame else {}
        images = self.recent_images(max_age)
        missing = [n for n in names if n not in images]
        if missing:
            images.update(self.render_preview(missing))
        return {n: to_uint8_image(images[n]) for n in names if images.get(n) is not None}

    def render_cameras(self, camera_names) -> dict:
        """Renderiza las cámaras con la escena actual, sin pasar por get_observations (que
        alimenta al recorder). Solo toma self.lock para copiar el estado de PyBullet: si quien
        llama no lo tiene tomado, la física sigue mientras se renderiza."""
        if getattr(self, "gaussians_backup", None) is None:
            return {}                    # sin cámaras en camera_names no se carga el splat
        data, cached, cameras = self._scene_snapshot(camera_names)
        with self.render_lock:
            self.prep_image_rendering(data=data, cached_link_states=cached)
            return {name: render(cam, self.robot_gaussian, self.pipeline, self.background)["render"]
                    for name, cam in cameras.items() if cam is not None}

    render_preview = render_cameras      # la vista previa del panel

    def _scene_snapshot(self, camera_names) -> tuple:
        """Lo que hace falta para renderizar el estado actual de PyBullet."""
        c = self.pybullet_client
        with self.lock:
            data = {}
            for name, body in zip(self.splat_object_name_list, self.urdf_object_list):
                data[f"{name}_position"], data[f"{name}_orientation"] = \
                    c.getBasePositionAndOrientation(body)
            cached = get_curr_link_states(self.dummy_robot, self.use_link_centers)
            cameras = {name: self.cameras[name].get() for name in camera_names}
        return data, cached, cameras

    def set_episode_occluders(self, entries: list[dict]) -> list[str]:
        """Las hojas de este episodio, además de las de --occluders. Devuelve sus nombres."""
        if self.occluders is None:
            if not entries:
                return []
            self.occluders = OccluderSet(self)
        return self.occluders.set_episode(entries)

    def robot_urdf(self) -> str:
        """urdf_path para los clientes (run_policy_trials.py calcula con él la pose de pregrasp)."""
        return self.urdf_path

    def set_camera_jitter(self, jitter: dict | None = None) -> None:
        """Corre y gira las cámaras base respecto de su pose nominal: {nombre: [dx, dy, dz, droll, dpitch,
        dyaw]} (m, rad; splatsim/utils/scene/scene_variation.py). Las que no están vuelven a la nominal."""
        jitter = jitter or {}
        unknown = set(jitter) - {n for n, cam in self.cameras.items() if hasattr(cam, "jitter")}
        if unknown:
            raise ValueError(f"set_camera_jitter: {sorted(unknown)} no son cámaras base")
        with self.lock:
            for name, cam in self.cameras.items():
                if hasattr(cam, "jitter"):
                    cam.jitter = tuple(float(v) for v in jitter.get(name, (0.0,) * 6))

    def place_trial_leaf(self, leaf_dir: str, target: float, key: int, seed: int = 0,
                         cameras: list[str] | None = None, reference_q: list[float] | None = None) -> dict:
        """Ensayos con oclusión (run_policy_trials.py --occlusion-targets): con el brazo y el tomate
        ya en su lugar, pone una hoja de leaf_dir que tape target % del tomate, ajustada como en
        render_recordings.py --leaf_dir (splatsim/utils/scene/leaf_variation.py). El sorteo (hoja,
        cámara, dirección, giro) depende solo de seed y key, así todos los modelos ven la misma hoja.
        target 0 quita las hojas del ensayo anterior. Devuelve el ajuste (leaf_fit).
        reference_q: articulaciones del brazo (5) en que se ajusta la hoja, p. ej. la pose de pregrasp
        para la cámara de muñeca, que en la pose inicial no ve el tomate. El brazo se pone ahí solo
        para medir (sin física) y vuelve a donde estaba; la hoja queda fija en el mundo."""
        from pathlib import Path
        from splatsim.utils.scene.leaf_variation import draw_episode, place_episode_leaf
        leaves = sorted(Path(leaf_dir).expanduser().glob("*.ply"))
        if not leaves:
            raise ValueError(f"No hay hojas en {leaf_dir}")
        cameras = list(cameras) if cameras else [c for c in self.camera_names if "wrist" not in c]
        draw = draw_episode(str(int(key)), leaves, (float(target),), seed)
        with self.lock:
            if reference_q is None:
                _, fit = place_episode_leaf(self, draw, cameras)
                return fit
            c, robot = self.pybullet_client, self.dummy_robot
            saved = [c.getJointState(robot, i)[:2] for i in range(c.getNumJoints(robot))]
            arm = [i for i in range(c.getNumJoints(robot))
                   if c.getJointInfo(robot, i)[2] != c.JOINT_FIXED][:len(reference_q)]
            try:
                for i, q in zip(arm, reference_q):
                    c.resetJointState(robot, i, float(q))
                for i in range(c.getNumJoints(robot)):   # sin FK, getLinkState daría la pose anterior
                    c.getLinkState(robot, i, computeForwardKinematics=True)
                _, fit = place_episode_leaf(self, draw, cameras)
            finally:
                for i, (q, v) in enumerate(saved):
                    c.resetJointState(robot, i, q, v)
                for i in range(c.getNumJoints(robot)):
                    c.getLinkState(robot, i, computeForwardKinematics=True)
        return {**fit, "reference_q": [round(float(q), 4) for q in reference_q]}

    def set_background_leaves(self, leaf_dir: str, key: int, tomato_xyz, seed: int = 0,
                              n_min: int = 40, n_max: int = 60) -> int:
        """Ensayos con hojas de fondo (run_policy_trials.py --background_leaf_dir): agrega a las hojas del
        ensayo (la de place_trial_leaf, si hay) entre n_min y n_max hojas detrás del tomate, como
        render_recordings.py --background_leaf_dir (splatsim/utils/scene/background_leaves.py). Se llama
        después de place_trial_leaf, que reemplaza las hojas del ensayo anterior. Devuelve cuántas puso."""
        from splatsim.utils.scene.background_leaves import BackgroundRanges, draw_background, leaf_files
        entries = draw_background(int(key), leaf_files(leaf_dir), tomato_xyz,
                                  BackgroundRanges(n_min=int(n_min), n_max=int(n_max)), int(seed))
        with self.lock:
            current = ([self.occluders.items[n].entry() for n in self.occluders._episode_names]
                       if self.occluders is not None else [])
            self.set_episode_occluders(current + entries)
        return len(entries)

    def measure_occlusion(self, camera_names=None) -> dict:
        """Cuánto del tomate tapa la escena en cada cámara (splatsim/utils/render/occlusion.py), con el
        brazo y los oclusores como estén ahora. Por defecto, las cámaras del servidor."""
        if getattr(self, "gaussians_backup", None) is None:
            return {}
        names = list(self.camera_names) if camera_names is None else list(camera_names)
        data, cached, cameras = self._scene_snapshot(names)

        def draw(camera, gaussian, background):
            return render(camera, gaussian, self.pipeline, background)["render"]

        with self.render_lock:
            self.prep_image_rendering(data=data, cached_link_states=cached)
            return {name: measure_camera(draw, self.robot_gaussian, self._object_gaussians, cam, self.background)
                    for name, cam in cameras.items() if cam is not None}

    def recent_images(self, max_age: float) -> dict:
        """Imágenes de la última observación pedida por un cliente (o de la vista previa en
        curso), si tienen menos de max_age s."""
        if time.monotonic() - self._last_images_time > max_age:
            return {}
        return dict(self._last_images)

    def _set_recent_images(self, images: dict) -> None:
        self._last_images = images
        self._last_images_time = time.monotonic()

    def get_preview(self, names, since: int = -1):
        """Vista previa para teleoperar: un hilo renderiza `names` sin parar mientras alguien la
        pida (deja de hacerlo 2 s después de la última petición). Devuelve
        {"id", "sim_time", "images": {nombre: uint8 HxWx3}}, o None si no hay un render más
        nuevo que `since`."""
        if self._preview is None:
            self._preview = PreviewStream(self)
        return self._preview.request(list(names), since)

    def state_observation(self) -> dict:
        """Observación sin imágenes (para grabar con sim_clock=realtime); incluye las posiciones
        de todas las articulaciones de PyBullet para poder renderizarla después."""
        with self.lock:
            obs = super().get_observations(render=False)
            self._add_extras(obs)
        return {k: v for k, v in obs.items() if not k.endswith("_rgb")}

    def _add_extras(self, obs: dict) -> None:
        c = self.pybullet_client
        obs["joint_positions"] = self.get_joint_state()
        if self._last_command is not None:   # lo que pidió el cliente (GELLO), para reproducirlo
            obs["joint_command"] = self._last_command
        obs["sim_time"] = self.sim_steps * SIM_DT
        obs["control_mode"] = self.joint_ctrl.mode
        obs["sim_clock"] = self.sim_clock
        obs["sim_joint_positions"] = np.array(
            [c.getJointState(self.dummy_robot, i)[0] for i in range(c.getNumJoints(self.dummy_robot))])
        if self.peduncle is not None:
            obs["peduncle_error"] = self.peduncle.error()
            obs["peduncle_cut"] = self.peduncle.cut
            obs["peduncle_held"] = self.peduncle.held
            obs["peduncle_cuttable"] = self.peduncle.would_cut()

    def active_camera_names(self) -> list[str]:
        return self.recorder.cameras_to_capture(self.camera_names)

    def get_observations(self):
        with self.lock, self.render_lock:
            obs = super().get_observations()
            self._add_extras(obs)
            self._set_recent_images({k: obs[k] for k in self.camera_names if obs.get(k) is not None})
            self.recorder.on_observation(obs)
            obs["recording"] = self.recorder.active  # tras on_observation: refleja el auto-stop
            obs["reset_joint_command"] = self.reset_joint_command()
        self.apple_window.set(obs.get("apple_rgb"))
        return obs

    def restore_state(self, obs: dict) -> None:
        """Pone la escena en el estado de una observación grabada (sim_joint_positions y objetos);
        lo usa scripts/xarm5/recordings/render_recordings.py."""
        c = self.pybullet_client
        with self.lock:
            for i, q in enumerate(obs["sim_joint_positions"]):
                c.resetJointState(self.dummy_robot, i, q)
                # getLinkState sin FK (p.ej. get_current_ee_pose) devolvería la pose anterior
                c.getLinkState(self.dummy_robot, i, computeForwardKinematics=True)
            for name, body in zip(self.splat_object_name_list, self.urdf_object_list):
                if f"{name}_position" in obs:
                    orientation = obs[f"{name}_orientation"]
                    position = obs[f"{name}_position"]
                    if self.tomato_yaw:   # el giro del episodio (render_recordings.py --variation)
                        orientation = turn_about_own_z(orientation, self.tomato_yaw)
                    if self.tomato_tilt and self.peduncle is not None and name == APPLE_NAME:
                        position, orientation = tilt_about_point(position, orientation,
                                                                 self.peduncle.stem["cut"], *self.tomato_tilt)
                    c.resetBasePositionAndOrientation(body, position, orientation)

    # ── control remoto (REMOTE_METHODS) ──────────────────────────────────────
    def reset_joint_command(self) -> np.ndarray:
        """Comando (5 joints + gripper cerrado) que lleva el brazo a la pose de reset."""
        arm = [self.initial_joint_state[i] * self.joint_signs[i] for i in range(5)]
        return np.array([*arm, 0.0])

    def reset_robot(self, settle_steps: int = 120) -> None:
        """Vuelve el brazo a la pose inicial al instante y cierra el gripper."""
        c = self.pybullet_client
        with self.lock:
            for i in range(1, len(self.initial_joint_state)):
                target = self.initial_joint_state[i - 1] * self.joint_signs[i - 1]
                c.resetJointState(self.dummy_robot, i, target)
                c.setJointMotorControl2(self.dummy_robot, i, c.POSITION_CONTROL,
                                        targetPosition=target, force=500)
            if self.flex_base is not None:
                self.flex_base.reset()
            self.close_gripper()
            self._step(settle_steps)
            self._holding = True         # el próximo comando parte de esta pose

    def start_recording(self, max_seconds: float | None = None, metadata: dict | None = None,
                        root: str | None = None, images_in_pkl: bool = True,
                        cameras: list[str] | None = None) -> str | None:
        with self.lock:
            return self.recorder.start(max_seconds, metadata, root, images_in_pkl, cameras)

    def stop_recording(self) -> None:
        with self.lock:
            if self.recorder.active:
                self.recorder.stop()

    # ── loop principal ───────────────────────────────────────────────────────
    def serve_loop(self):
        with self.lock:
            self.gripper.patch_for_splat()      # solo actúa la primera vez
            self.apple.update()
            for control in self.controls:
                control.update()
            self.recorder.tick()
            if self.trail is not None:
                self.trail.update(active=self.recorder.active)
            now = time.monotonic()
            elapsed = min(now - self._rt_last, MAX_REALTIME_STEP)
            self._rt_last = now
            idle = self._idle()
            if self.sim_clock == "realtime" and not idle and not self._holding:
                # la física sigue al reloj; los comandos solo cambian el objetivo
                self._rt_acc += elapsed / SIM_DT
                n = int(self._rt_acc)
                self._rt_acc -= n
                self._advance(n)
            # con fixed, mientras se graba solo los comandos avanzan la física (dt fijo por
            # frame aunque el cliente se pause, p.ej. durante la inferencia de la política);
            # en reposo se sigue simulando para poder mover el robot desde la GUI
            elif idle and not (self.recorder.active and self.sim_clock == "fixed"):
                if not self._holding:
                    self._hold()
                self._step()
        time.sleep(1 / LOOP_HZ)
        self.apple_window.show()

    def serve(self) -> None:
        self.setup_scene()
        self._zmq_server_thread.start()
        print("Ready to serve.")
        while True:
            self.serve_loop()

    def setup_scene(self) -> None:
        """Guarda los estados de referencia del render (el brazo en la pose del splat,
        splat_joint_states) y pone el robot en la pose inicial (joint_states)."""
        c = self.pybullet_client
        for i in range(len(self.initial_joint_state)):
            c.setJointMotorControl2(self.dummy_robot, i, c.VELOCITY_CONTROL, force=0)
        for i in range(1, len(self.splat_joint_state)):
            c.resetJointState(self.dummy_robot, i,
                              self.splat_joint_state[i - 1] * self.joint_signs[i - 1])
        self.initial_link_states = get_curr_link_states(self.dummy_robot, self.use_link_centers)
        for i in range(1, len(self.initial_joint_state)):
            c.resetJointState(self.dummy_robot, i,
                              self.initial_joint_state[i - 1] * self.joint_signs[i - 1])

        for i in range(1, self.num_dofs()):
            c.setJointMotorControl2(self.dummy_robot, i, c.VELOCITY_CONTROL,
                                    force=250, maxVelocity=0.2)
        self.close_gripper()
        self.initial_ee_pos, self.initial_ee_quat = self.get_current_ee_pose()

        for _ in range(10000):
            for j in range(1, len(self.initial_joint_state)):
                c.resetJointState(self.dummy_robot, j,
                                  self.initial_joint_state[j - 1] * self.joint_signs[j - 1])
            c.stepSimulation()
        self.gripper.patch_for_splat()
