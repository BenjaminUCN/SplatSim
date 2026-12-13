from __future__ import annotations

import os
from collections import deque
from typing import Any, Dict

import numpy as np
import pybullet as p
import torch
from lerobot.datasets import LeRobotDatasetMetadata
from lerobot.policies import make_pre_post_processors
from lerobot.policies.utils import build_inference_frame
from torchvision import transforms

from splatsim.image_classifier import SimpleCNN
from splatsim.policies.flow_matching import checkpoint_objective, use_flow
from splatsim.policies.mirror_encoder import checkpoint_flip, checkpoint_mirror, flip_cameras, use_mirror
from splatsim.utils.data.action_space import action_space_of
from splatsim.utils.data.registry import dataset_source_for_checkpoint, hub_repo_id
from splatsim.utils.scene.peduncle import CLOSED_FRACTION

_N_OBS_STEPS = 2   # temporal window size
_N_ACT_STEPS = 32  # action chunk size


DEFAULT_CHECKPOINT = "~/lerobot/examples/tutorial/diffusion/outputs/robot_learning_tutorial/diffusion_1021_1640"
DEFAULT_DATASET_ROOT = "~/lerobot/splatsim_test_data/splatsim_xarm5_lite_10fps_261020_2010"
IK_ORIENTATION_MODES = ("off", "hybrid")
IK_HYBRID_MAX_POS_ERR = 0.01   # m
CLOSE_COMMAND = 0.5   # orden de la pinza desde la que cuenta como "cerrar" (las demos dan 0/1)
EE_LINK_INDEX = 6
LOWER_TOLERANCE = 0.003   # rad (norma de 5): lower_before_cut_mm da por llegado el brazo a esto del final
LOWER_MAX_WAIT = 30       # pasos de control que espera esa llegada antes de cerrar igual


def checkpoint_relative_actions(checkpoint: str) -> bool:
    """train_config.yaml del modelo dice si se entrenó con acciones relativas al estado
    (train_diffusion.py --relative_actions); sin el archivo, absolutas."""
    import yaml
    path = os.path.join(checkpoint, "train_config.yaml")
    if not os.path.isfile(path):
        return False
    with open(path) as f:
        return bool((yaml.safe_load(f) or {}).get("relative_actions", False))


SAMPLERS = ("DDPM", "DDIM")   # de difusión; las políticas de flujo usan "flow" (Euler)


def set_sampler(policy, name: str | None = None, steps: int | None = None) -> tuple[str, int]:
    """Cambia el muestreador de difusión de un DiffusionPolicy ya cargado, sin reentrenar: DDIM usa el mismo
    beta schedule, la misma predicción (epsilon) y los mismos pasos de entrenamiento que el modelo. steps None:
    los del modelo (num_inference_steps, o num_train_timesteps si no lo fija). Devuelve (muestreador, pasos)."""
    from lerobot.policies.diffusion.modeling_diffusion import _make_noise_scheduler
    cfg, model = policy.config, policy.diffusion
    if name is not None:
        if name not in SAMPLERS:
            raise ValueError(f"noise_scheduler debe ser uno de {SAMPLERS}")
        cfg.noise_scheduler_type = name
        model.noise_scheduler = _make_noise_scheduler(
            name, num_train_timesteps=cfg.num_train_timesteps, beta_start=cfg.beta_start,
            beta_end=cfg.beta_end, beta_schedule=cfg.beta_schedule, clip_sample=cfg.clip_sample,
            clip_sample_range=cfg.clip_sample_range, prediction_type=cfg.prediction_type)
    if steps is not None:
        if not 1 <= steps <= cfg.num_train_timesteps:
            raise ValueError(f"num_inference_steps debe estar entre 1 y {cfg.num_train_timesteps}")
        cfg.num_inference_steps = steps
        model.num_inference_steps = steps
    return cfg.noise_scheduler_type, model.num_inference_steps


def time_chunks(policy, out: list[float]) -> None:
    """Anota en `out` los ms que tarda cada predicción de un bloque de acciones (generate_actions: codificar
    las imágenes y muestrear la difusión), con la GPU sincronizada antes y después."""
    import time
    generate = policy.diffusion.generate_actions

    def timed(*args, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        actions = generate(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1000)
        return actions
    policy.diffusion.generate_actions = timed


class LeRobotDiffusionAgent:
    """
    SplatSim agent wrapping a LeRobot DiffusionPolicy checkpoint.

    Produces action chunks of _N_ACT_STEPS steps and returns them one at a
    time. Re-runs inference only when the queue is empty.

    Args:
        checkpoint: local model folder, or Hugging Face repo id / URL.
        dataset_root: LeRobot dataset the policy was trained on: local folder, or Hugging Face
            repo id / URL (only meta/ is downloaded).
        device: "cuda" or "cpu".
        n_action_steps: acciones que se ejecutan por predicción (None: las del modelo, normalmente 32).
        ik_orientation: "off" solves IK for the predicted position only (what every trial did
            before 2026-11-10: the Euler angles passed to PyBullet were silently ignored);
            "hybrid" also asks for the predicted orientation and falls back to position-only
            when that moves the end effector more than IK_HYBRID_MAX_POS_ERR from the target
            (the xArm5 has 5 DOF, so not every pose is reachable).
        waypoint_tolerance: None ejecuta una acción por paso de control, llegue o no el brazo (lo de
            siempre). Con un valor (rad, norma de las 5 articulaciones), repite cada acción hasta que
            el brazo esté a menos de eso del comando, como el agente del SplatSim original (0.01), o
            hasta waypoint_max_steps pasos. Mientras repite, la observación igual entra a la cola de
            la política, así las n_obs_steps observaciones de la próxima predicción siguen siendo
            pasos seguidos, como en el entrenamiento.
        waypoint_max_steps: pasos de control como máximo por acción con waypoint_tolerance.
        gripper_threshold: None manda a la pinza el valor que predice la política (lo de siempre).
            Con un valor, manda 1 (cerrar) si la predicción es mayor o igual y 0 (abrir) si no, como en
            las demos del planificador, donde la orden es 0 o 1.
        hold_while_closing: cuando la orden de la pinza llega a CLOSE_COMMAND con la pinza todavía abierta,
            deja el brazo quieto en el objetivo de esa acción y manda cerrar del todo hasta que la pinza
            llega a CLOSED_FRACTION (0.8, cuando el simulador decide el corte); después sigue la política.
            Así cierran las demos del planificador, con el brazo quieto. Mientras tanto la política
            igual recibe las observaciones y saca acciones, que no se usan.
        latch_closed: una vez que la pinza llega a CLOSED_FRACTION, la orden de la pinza queda en 1 (cerrar)
            hasta el final del ensayo, como en las demos de cortar y sujetar; el brazo sigue a la política.
        close_when_cuttable: oráculo de la simulación para la cortadora. Ignora la orden de la pinza que
            predice la política: manda abrir hasta que la observación trae peduncle_cuttable (cerrar ahora
            cortaría) y entonces manda cerrar. La política solo aproxima; con hold_while_closing el brazo queda
            quieto mientras cierra. Da la cota de lo que se gana si el cierre lo decide una regla.
        close_detector: carpeta de un detector de cierre (splatsim/agents/close_detector.py, entrenado con
            scripts/xarm5/training/close_detector.py). Con la cortadora abierta, mira wrist_rgb en cada paso y, cuando la
            probabilidad de que cerrar corte llega a detector_threshold en detector_consecutive pasos seguidos,
            manda cerrar con el brazo quieto donde está (con hold_while_closing). La política igual puede cerrar
            antes por su cuenta: cierra lo que ocurra primero. Usa solo la imagen, como en el robot real.
        lower_before_cut_mm: con hold_while_closing, al detenerse para cortar baja la herramienta estos mm
            en z del mundo, en línea recta y con la orientación fija (IK de las 5 articulaciones,
            splatsim/utils/geometry/tool_line.py), a lower_speed_mm_s, con la cortadora abierta; espera a
            que el brazo llegue y recién entonces cierra. 0 = la secuencia de siempre. Si la recta no
            tiene IK, cierra donde se detuvo. Cada bajada queda en lower_log.
    """

    def __init__(
        self,
        checkpoint: str | None = None,
        dataset_root: str | None = None,
        device: str = "cuda",
        n_action_steps: int | None = None,
        ik_orientation: str = "off",
        waypoint_tolerance: float | None = None,
        waypoint_max_steps: int = 10,
        noise_scheduler: str | None = None,
        num_inference_steps: int | None = None,
        gripper_threshold: float | None = None,
        hold_while_closing: bool = False,
        latch_closed: bool = False,
        close_when_cuttable: bool = False,
        close_detector: str | None = None,
        detector_threshold: float = 0.9,
        detector_consecutive: int = 2,
        lower_before_cut_mm: float = 0.0,
        lower_speed_mm_s: float = 10.0,
        async_steps: int | None = None,
        async_thread: bool = False,
    ):
        """checkpoint: carpeta del modelo o repo del Hub (None -> DEFAULT_CHECKPOINT).
        dataset_root: dataset con que se entrenó, carpeta o repo del Hub; None -> se busca en
        configs/registry.yaml (scripts/xarm5/dataset/build_registry.py): su carpeta si existe en esta
        máquina, si no (modelo del Hub) su repo; si el modelo no está, DEFAULT_DATASET_ROOT.
        Inferencia asíncrona: el bloque siguiente se predice mientras se ejecuta el actual, así el brazo no se
        detiene a esperar la política. Se lanza cuando al bloque actual le quedan d acciones, con la ventana de
        observaciones de ese momento; al llegar se descartan sus primeras d acciones (las del tiempo que tardó)
        y reemplaza lo que quede del bloque anterior.
          async_steps=d: simulación, determinista: la predicción "tarda" exactamente d pasos de control.
          async_thread: robot real, en un hilo; d sale de la latencia medida y del periodo entre llamadas."""
        if ik_orientation not in IK_ORIENTATION_MODES:
            raise ValueError(f"ik_orientation debe ser uno de {IK_ORIENTATION_MODES}")
        self.ik_orientation = ik_orientation
        if waypoint_tolerance is not None and (waypoint_tolerance <= 0 or waypoint_max_steps < 1):
            raise ValueError("waypoint_tolerance debe ser > 0 y waypoint_max_steps >= 1")
        self.waypoint_tolerance = waypoint_tolerance
        self.waypoint_max_steps = waypoint_max_steps
        self.gripper_threshold = gripper_threshold
        self.hold_while_closing = hold_while_closing
        self._hold_joints: np.ndarray | None = None   # hold_while_closing: brazo quieto aquí mientras cierra
        self.hold_count = 0                            # veces que se quedó quieto para cerrar
        self.latch_closed = latch_closed
        self._latched = False                          # latch_closed: ya cerró, la pinza queda cerrada
        self.close_when_cuttable = close_when_cuttable
        self.close_detector = None
        if close_detector:
            from splatsim.agents.close_detector import CloseDetector
            self.close_detector = CloseDetector(close_detector, detector_threshold, detector_consecutive, device)
        self.detector_fires = 0                        # veces que cerró el detector
        if lower_before_cut_mm < 0 or lower_speed_mm_s <= 0:
            raise ValueError("lower_before_cut_mm >= 0 y lower_speed_mm_s > 0")
        self.lower_before_cut_mm = lower_before_cut_mm
        self.lower_speed_mm_s = lower_speed_mm_s
        self._lower_plan: list[np.ndarray] | None = None   # bajada en curso (articulaciones por paso)
        self._lower_i = 0
        self._lower_wait = 0
        self.lower_log: list[dict] = []                    # una entrada por bajada (ver _start_lowering)
        self.waypoint_counts = {"reached": 0, "timeout": 0}   # acciones que terminaron así
        self._held = 0                                         # pasos que lleva la acción actual
        self._last_joints: np.ndarray | None = None            # último comando articular (5)
        self.ik_counts = {"orientation": 0, "fallback": 0}   # hybrid: con orientación / sin ella
        self.device = device
        self._requested_n_action_steps = n_action_steps   # lo aplica _load_diffusion_policy_model
        # muestreador de la difusión al evaluar (None: el del modelo, DDPM de 100 pasos en todos hasta ahora)
        self._requested_sampler = (noise_scheduler, num_inference_steps)
        self.chunk_latencies_ms: list[float] = []         # una por bloque de acciones predicho
        self.async_steps = async_steps
        self.async_thread = async_thread
        self._async = async_steps is not None or async_thread
        self._executor = None
        if async_thread:
            from concurrent.futures import ThreadPoolExecutor
            self._executor = ThreadPoolExecutor(max_workers=1)
        self.new_chunk = False                            # el último act() empezó un bloque nuevo (síncrono)
        self.async_swaps: list[int] = []                  # acciones descartadas en cada cambio de bloque
        self._aq, self._pending, self._step = deque(), None, 0
        self._last_call = self._call_period = None
        self._obs_buffer: deque[dict[str, torch.Tensor]] = deque(maxlen=_N_OBS_STEPS)
        self._action_queue: list[np.ndarray] = []

        checkpoint = checkpoint or DEFAULT_CHECKPOINT
        checkpoint = hub_repo_id(checkpoint) or os.path.expanduser(checkpoint)
        if dataset_root is None:
            dataset_root = dataset_source_for_checkpoint(checkpoint) or DEFAULT_DATASET_ROOT
        dataset_repo = hub_repo_id(dataset_root)
        if dataset_repo:
            # sin root, LeRobotDatasetMetadata baja meta/ del Hub a ~/.cache/huggingface/lerobot
            dataset_id, dataset_root = dataset_repo, None
        else:
            dataset_root = os.path.expanduser(dataset_root)
            # con root local, el repo_id solo se usa como nombre
            dataset_id = f"local/{os.path.basename(dataset_root.rstrip('/'))}"
        print(f"[LeRobotDiffusionAgent] Dataset: {dataset_repo or dataset_root}")

        self._load_ik_dummy_robot()
        self._load_diffusion_policy_model(checkpoint, dataset_id, dataset_root)
        # acciones = pose del efector - pose del estado con que se predijo el chunk (pos y euler)
        self.relative_actions = checkpoint_relative_actions(checkpoint)
        self._chunk_reference: np.ndarray | None = None
        # pose: estado y acción = pose de link_eef, la acción pasa por la IK; joints: 5 articulaciones +
        # pinza, la acción va directo al robot (splatsim/utils/data/action_space.py)
        self.action_space = action_space_of(self.dataset_metadata.features)
        if self.action_space == "joints" and self.ik_orientation != "off":
            raise ValueError("un modelo en articulaciones no usa IK")
        print(f"[LeRobotDiffusionAgent] Espacio {self.action_space}, acciones "
              f"{'relativas' if self.relative_actions else 'absolutas'}, IK {self.ik_orientation}")

        self.make_new_prediction = True
    
    def _load_diffusion_policy_model(self, checkpoint: str, dataset_id: str, dataset_root: str | None): 
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
       
        if hub_repo_id(checkpoint):
            # se baja aquí todo el repo (~1 GB la primera vez, después queda en el caché) para
            # avisar que puede tardar; from_pretrained y los processors lo leen del caché
            from huggingface_hub import snapshot_download, try_to_load_from_cache
            if not isinstance(try_to_load_from_cache(checkpoint, "model.safetensors"), str):
                print(f"[LeRobotDiffusionAgent] Downloading {checkpoint} from the Hub "
                      "(~1 GB, only the first time)...", flush=True)
            snapshot_download(checkpoint)
        print(f"[LeRobotDiffusionAgent] Loading: {checkpoint}", flush=True)
        self.policy = DiffusionPolicy.from_pretrained(checkpoint)
        mirror = checkpoint_mirror(checkpoint)
        if mirror:
            # encoder en espejo (train_diffusion.py --mirror-cameras): la segunda cámara entra volteada
            use_mirror(self.policy, mirror, tie=False)
            print(f"[LeRobotDiffusionAgent] Encoder en espejo: {mirror[1]} volteada")
        flip = checkpoint_flip(checkpoint)
        if flip:   # train_diffusion.py --flip-cameras
            flip_cameras(self.policy, flip)
            print(f"[LeRobotDiffusionAgent] Cámaras volteadas: {flip}")
        self.policy.to(self.device)
        self.policy.eval()
        n_action_steps = self._requested_n_action_steps
        if n_action_steps is not None:
            # acciones ejecutadas por predicción: el chunk entrenado es de horizon pasos desde el primer
            # paso observado, así que caben hasta horizon - n_obs_steps + 1 (modeling_diffusion.py)
            cfg = self.policy.config
            limit = cfg.horizon - cfg.n_obs_steps + 1
            if not 1 <= n_action_steps <= limit:
                raise ValueError(f"n_action_steps debe estar entre 1 y {limit} (horizon {cfg.horizon}, "
                                 f"n_obs_steps {cfg.n_obs_steps})")
            print(f"[LeRobotDiffusionAgent] n_action_steps {cfg.n_action_steps} -> {n_action_steps}")
            cfg.n_action_steps = n_action_steps
            self.policy.reset()                  # la cola de acciones se crea con maxlen n_action_steps
        self._n_act_steps = self.policy.config.n_action_steps
        if checkpoint_objective(checkpoint) == "flow":
            # política de flujo (train_diffusion.py --objective flow): Euler con num_inference_steps pasos
            name, steps = self._requested_sampler
            if name not in (None, "flow"):
                raise ValueError(f"{checkpoint} es una política de flujo: noise_scheduler debe ser flow o nada")
            self.sampler = ("flow", use_flow(self.policy, steps))
        else:
            if self._requested_sampler[0] == "flow":
                raise ValueError(f"{checkpoint} es de difusión: noise_scheduler flow es solo para políticas de flujo")
            self.sampler = set_sampler(self.policy, *self._requested_sampler)
        print(f"[LeRobotDiffusionAgent] Muestreador {self.sampler[0]}, {self.sampler[1]} pasos")
        time_chunks(self.policy, self.chunk_latencies_ms)
        
        print("[LeRobotDiffusionAgent] Policy Config:.")
        print(self.policy.config)
        print("[LeRobotDiffusionAgent] Ready.")
                
        print("[LeRobotDiffusionAgent] Loading dataset metadata.")
        self.dataset_metadata = LeRobotDatasetMetadata(dataset_id, root=dataset_root)
        # features del dataset sin las cámaras que la política no usa: build_inference_frame
        # exige cada imagen que aparezca aquí, así el servidor solo renderiza las necesarias
        self.input_features = {
            k: ft for k, ft in self.dataset_metadata.features.items()
            if not k.startswith("observation.images.") or k in self.policy.config.image_features
        }
        print(f"[LeRobotDiffusionAgent] Cámaras: {list(self.policy.config.image_features)}")

        print("[LeRobotDiffusionAgent] Making pre-post processors.")
        stats = self.dataset_metadata.stats
        # modelo con acciones relativas: la acción se normalizó con las estadísticas de los deltas
        from splatsim.utils.data.relative_actions import load_stats
        relative_stats = load_stats(checkpoint) if os.path.isdir(checkpoint) else None
        if relative_stats is not None:
            stats = {**stats, "action": relative_stats}
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            checkpoint,
            dataset_stats=stats,
        )

    def _load_ik_dummy_robot(self):
        p.connect(p.DIRECT)
        
        urdf_path = os.path.expanduser("~/data/xarm5_lite_urdf/ufactory_xarm5_urdf/xarm5.urdf")
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(f"URDF file not found: {urdf_path}")
        base_position = [0, 0, 0]

        flags = p.URDF_USE_IMPLICIT_CYLINDER
        self.dummy_robot = p.loadURDF(
            urdf_path, useFixedBase=True, basePosition=base_position, flags=flags
        )
        
        (
        self.joint_indices,
        self.lower_limits,
        self.upper_limits,
        self.joint_ranges,
        self.joint_names,
        ) = self.get_revolute_joint_limits(robot_id=self.dummy_robot)

    def _load_image_classifier(self):
        
        self.classifier_model = SimpleCNN().cuda()
        
        transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])
        
        checkpoint_path = os.path.join(os.path.dirname(__file__), '..', 'image_classifier', 'best_model.pth')
        
        self.classifier_model.load_state_dict(torch.load(checkpoint_path))
        self.classifier_model.eval()

    def _load(self, checkpoint: str):
        """Load DiffusionPolicy from HF Hub or local path."""
        
    
    def safe_to_numpy(self, obj: Any) -> np.ndarray:

        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().numpy()

        if isinstance(obj, np.ndarray):
            return obj

        if isinstance(obj, (list, tuple)):
            return np.asarray(obj)

        if np.isscalar(obj):
            return np.asarray([obj])

        raise TypeError(f"Unsupported type: {type(obj)}")
    
    def _build_obs(self, obs):
        # joint_positions = obs["joint_positions"]
        # state = self.safe_to_numpy(joint_positions).astype(np.float32).flatten()
        state = obs["joint_positions" if self.action_space == "joints" else "state"]
        state = self.safe_to_numpy(state).astype(np.float32).flatten()
        
        # una imagen por cada cámara que usa la política (puede ser un subconjunto de las
        # del dataset); el servidor entrega tensores RGB CxHxW en [0, 1], igual que los PNG
        frame = {}
        for key in self.policy.config.image_features:
            cam = key.removeprefix("observation.images.")
            image = obs[cam]
            if hasattr(image, 'detach'):
                image = np.transpose(image.detach().cpu().numpy(), (1, 2, 0))  # CxHxW -> HxWxC
                image = (np.clip(image, 0, 1) * 255).astype(np.uint8)  # como el recorder
            frame[cam] = image
        for name in self.dataset_metadata.features['observation.state']['names']:
            frame[name] = state[self.dataset_metadata.features['observation.state']['names'].index(name)]

        frame = build_inference_frame(
            observation=frame,
            ds_features=self.input_features,
            device=self.device,
        )

        frame = self.preprocess(frame)
        
        return frame


    def get_revolute_joint_limits(self, robot_id):
        """
        Extract revolute joint information from a PyBullet robot.

        Returns:
            joint_indices : list[int]
                PyBullet joint indices for revolute joints.

            lower_limits : list[float]
                Lower joint limits (radians).

            upper_limits : list[float]
                Upper joint limits (radians).

            joint_ranges : list[float]
                Joint motion ranges (upper - lower).

            joint_names : list[str]
                Human-readable joint names.
        """

        joint_indices = []
        lower_limits = []
        upper_limits = []
        joint_ranges = []
        joint_names = []

        num_joints = p.getNumJoints(robot_id)

        for i in range(num_joints):
            info = p.getJointInfo(robot_id, i)

            joint_type = info[2]
            
            if joint_type == p.JOINT_REVOLUTE:
                joint_name = info[1].decode("utf-8")

                ll = info[8]
                ul = info[9]

                joint_indices.append(i)
                lower_limits.append(ll)
                upper_limits.append(ul)
                joint_ranges.append(ul - ll)
                joint_names.append(joint_name)

        return (
            joint_indices,
            lower_limits,
            upper_limits,
            joint_ranges,
            joint_names,
        )
        
    def draw_pose(self, position, quaternion, length=0.1, life_time=0):
        rot_matrix = p.getMatrixFromQuaternion(quaternion)

        x_axis = [rot_matrix[0], rot_matrix[3], rot_matrix[6]]
        y_axis = [rot_matrix[1], rot_matrix[4], rot_matrix[7]]
        z_axis = [rot_matrix[2], rot_matrix[5], rot_matrix[8]]

        x_end = [position[i] + length * x_axis[i] for i in range(3)]
        y_end = [position[i] + length * y_axis[i] for i in range(3)]
        z_end = [position[i] + length * z_axis[i] for i in range(3)]

        p.addUserDebugLine(position, x_end, [1, 0, 0], 2, lifeTime=life_time)
        p.addUserDebugLine(position, y_end, [0, 1, 0], 2, lifeTime=life_time)
        p.addUserDebugLine(position, z_end, [0, 0, 1], 2, lifeTime=life_time)


    def reset(self) -> None:
        """Al empezar un ensayo: vacía las colas de la política."""
        self.policy.reset()
        if getattr(self, "_pending", None) is not None and self._executor is not None:
            self._pending[2].result()        # que no quede un hilo usando la GPU con la ventana vieja
        self._aq = deque()                   # inferencia asíncrona: acciones absolutas del bloque actual
        self._pending = None                 # (paso de lanzamiento, referencia, futuro o acciones)
        self._step = 0
        self._last_call = None
        self._call_period = None
        self._chunk_reference = None
        self.make_new_prediction = True
        self._held = 0
        self._last_joints = None
        self._hold_joints = None
        self._lower_plan = None
        self._latched = False
        if self.close_detector is not None:
            self.close_detector.reset()

    def _observe_only(self, obs_frame: dict) -> None:
        """Mete la observación en la cola de la política sin sacar una acción (lo que hace
        select_action antes de predecir o sacar)."""
        from lerobot.policies.utils import populate_queues
        from lerobot.utils.constants import ACTION, OBS_IMAGES
        # el frame del preprocesador trae "action" vacía; select_action la saca antes de llenar las
        # colas, y si no se saca, ese None quedaría en la cola de acciones
        batch = {k: v for k, v in obs_frame.items() if k != ACTION}
        if self.policy.config.image_features:
            batch[OBS_IMAGES] = torch.stack([batch[k] for k in self.policy.config.image_features], dim=-4)
        self.policy._queues = populate_queues(self.policy._queues, batch, exclude_keys=[ACTION])

    def _waypoint_done(self, joints: np.ndarray) -> bool:
        """Modo waypoint: la acción actual ya terminó (llegó o se le acabaron los pasos)."""
        if self._last_joints is None:
            return True
        if np.linalg.norm(self._last_joints - joints) < self.waypoint_tolerance:
            self.waypoint_counts["reached"] += 1
            return True
        if self._held >= self.waypoint_max_steps:
            self.waypoint_counts["timeout"] += 1
            return True
        return False

    def _new_chunk_next(self) -> bool:
        """select_action va a predecir un chunk nuevo (su cola de acciones está vacía)."""
        queues = getattr(self.policy, "_queues", None)
        return not queues or len(queues.get("action", ())) == 0

    def _ik(self, position, rest, quaternion=None):
        kwargs = {"targetOrientation": quaternion} if quaternion is not None else {}
        return p.calculateInverseKinematics(
            self.dummy_robot, endEffectorLinkIndex=EE_LINK_INDEX, targetPosition=position,
            residualThreshold=0.00001, maxNumIterations=10000, restPoses=rest, **kwargs)

    @staticmethod
    def _gripper_closed(obs: dict, n_joints: int) -> float:
        """Cuánto está cerrada la pinza en la observación (0 abierta, 1 cerrada)."""
        if "gripper_position" in obs:
            return float(np.ravel(obs["gripper_position"])[0])
        return float(np.ravel(obs["joint_positions"])[n_joints])

    def _latch(self, obs: dict, n_joints: int, gripper: float) -> float:
        """latch_closed: la orden de la pinza en este paso."""
        if not self._latched and self._gripper_closed(obs, n_joints) >= CLOSED_FRACTION:
            self._latched = True
        return 1.0 if self._latched else gripper

    def _flange_pose(self, q) -> np.ndarray:
        """4x4 de la brida (EE_LINK_INDEX) del robot de IK con las articulaciones q (5)."""
        for i in range(1, 6):
            p.resetJointState(self.dummy_robot, i, float(q[i - 1]))
        state = p.getLinkState(self.dummy_robot, EE_LINK_INDEX, computeForwardKinematics=True)
        T = np.eye(4)
        T[:3, :3] = np.array(p.getMatrixFromQuaternion(state[5])).reshape(3, 3)
        T[:3, 3] = state[4]
        return T

    def _start_lowering(self, obs: dict, hold: np.ndarray) -> None:
        """lower_before_cut_mm: planea la recta hacia abajo desde donde se detuvo (el comando)."""
        from splatsim.utils.geometry.tool_line import straight_line
        hz = float(np.ravel(obs.get("control_hz", 10))[0])
        step = self.lower_speed_mm_s / 1000.0 / hz
        actual = np.asarray(obs["joint_positions"][:hold.size], dtype=float)
        plan = straight_line(self._flange_pose, hold, (0.0, 0.0, -self.lower_before_cut_mm / 1000.0), step)
        for i in range(1, 6):            # el robot de IK vuelve a la observación
            p.resetJointState(self.dummy_robot, i, float(actual[i - 1]))
        self.lower_log.append({"mm": self.lower_before_cut_mm, "ok": plan is not None,
                               "stop_command": hold.round(5).tolist(), "stop_actual": actual.round(5).tolist(),
                               "end_command": None if plan is None else plan[-1].round(5).tolist(),
                               "end_actual": None, "flange_dz_mm": None, "wait_steps": 0})
        if plan is None:
            print(f"[LeRobotDiffusionAgent] Sin IK para bajar {self.lower_before_cut_mm} mm: corta donde se detuvo")
            return
        self._lower_plan, self._lower_i, self._lower_wait = plan, 0, 0
        print(f"[LeRobotDiffusionAgent] Bajando {self.lower_before_cut_mm} mm antes de cortar ({len(plan)} pasos)")

    def _lowering(self, obs: dict) -> np.ndarray | None:
        """El comando de este paso mientras baja; None cuando ya llegó (y queda en lower_log)."""
        plan = self._lower_plan
        if self._lower_i < len(plan):
            self._lower_i += 1
            return plan[self._lower_i - 1].copy()
        actual = np.asarray(obs["joint_positions"][:plan[-1].size], dtype=float)
        if np.linalg.norm(actual - plan[-1]) > LOWER_TOLERANCE and self._lower_wait < LOWER_MAX_WAIT:
            self._lower_wait += 1
            return plan[-1].copy()
        log = self.lower_log[-1]
        start = self._flange_pose(log["stop_command"])[:3, 3]   # la recta parte del comando de detención
        end = self._flange_pose(actual)[:3, 3]
        for i in range(1, 6):
            p.resetJointState(self.dummy_robot, i, float(actual[i - 1]))
        log.update(end_actual=actual.round(5).tolist(), wait_steps=self._lower_wait,
                   flange_dz_mm=round(float(end[2] - start[2]) * 1000, 2))
        self._hold_joints, self._lower_plan = plan[-1].copy(), None
        return None

    def _hold_for_closing(self, obs: dict, joints: np.ndarray, gripper: float) -> tuple[np.ndarray, float]:
        """hold_while_closing: el comando del brazo y de la pinza en este paso."""
        closed = self._gripper_closed(obs, joints.size)
        if self._hold_joints is None and gripper >= CLOSE_COMMAND and closed < CLOSED_FRACTION:
            self._hold_joints = np.array(joints, dtype=float)
            self.hold_count += 1
            if getattr(self, "lower_before_cut_mm", 0) > 0:
                self._start_lowering(obs, self._hold_joints)
        if self._hold_joints is not None:
            if getattr(self, "_lower_plan", None) is not None:
                lowering = self._lowering(obs)
                if lowering is not None:
                    return lowering, 0.0       # abierta mientras baja
            if closed < CLOSED_FRACTION:
                return self._hold_joints.copy(), 1.0
            self._hold_joints = None   # ya cerró: la política sigue
        return joints, gripper

    @staticmethod
    def _cuttable_command(obs: dict) -> float:
        """close_when_cuttable: cerrar (1) si cerrar ahora cortaría el tallo, si no abrir (0)."""
        return 1.0 if obs.get("peduncle_cuttable") else 0.0

    def _detector_command(self, obs: dict, joints: np.ndarray, gripper: float) -> tuple[np.ndarray, float]:
        """close_detector: si dispara con la cortadora abierta, cerrar con el brazo en la posición actual."""
        from splatsim.agents.close_detector import OPEN_MAX
        if self._latched or self._hold_joints is not None or self._gripper_closed(obs, joints.size) >= OPEN_MAX:
            return joints, gripper
        if self.close_detector.fire(obs["wrist_rgb"]):
            self.detector_fires += 1
            return np.asarray(obs["joint_positions"][:joints.size], dtype=float), 1.0
        return joints, gripper

    def gripper_command(self) -> float:
        """Orden de la pinza: la predicha o, con gripper_threshold, 0/1."""
        g = float(self.ee_gripper)
        if self.gripper_threshold is None:
            return g
        return 1.0 if g >= self.gripper_threshold else 0.0

    def _solve_ik(self, position, quaternion, rest):
        """off: solo posición. hybrid: con orientación si el efector queda a menos de
        IK_HYBRID_MAX_POS_ERR del objetivo; si no, solo posición."""
        if self.ik_orientation == "off":
            return self._ik(position, rest)
        solution = self._ik(position, rest, quaternion)
        current = [p.getJointState(self.dummy_robot, i)[0] for i in range(1, 6)]
        for i in range(1, 6):
            p.resetJointState(self.dummy_robot, i, solution[i - 1])
        reached = np.array(p.getLinkState(self.dummy_robot, EE_LINK_INDEX, computeForwardKinematics=True)[4])
        for i in range(1, 6):
            p.resetJointState(self.dummy_robot, i, current[i - 1])
        if np.linalg.norm(reached - np.asarray(position)) <= IK_HYBRID_MAX_POS_ERR:
            self.ik_counts["orientation"] += 1
            return solution
        self.ik_counts["fallback"] += 1
        return self._ik(position, rest)

    # ── inferencia asíncrona ─────────────────────────────────────────────
    def _full_steps(self) -> int:
        cfg = self.policy.config
        return cfg.horizon - cfg.n_obs_steps + 1

    def _generate(self, batch: dict) -> torch.Tensor:
        """Bloque completo (horizon - n_obs_steps + 1 acciones desde el paso actual), normalizado."""
        cfg = self.policy.config
        n = cfg.n_action_steps
        cfg.n_action_steps = self._full_steps()     # generate_actions recorta a n_action_steps
        try:
            with torch.no_grad():
                return self.policy.diffusion.generate_actions(batch)
        finally:
            cfg.n_action_steps = n

    def _decode(self, raw: torch.Tensor, reference) -> list[np.ndarray]:
        out = []
        for i in range(raw.shape[1]):
            a = self.postprocess(raw[:, i]).squeeze().cpu().numpy()
            if self.relative_actions:
                from splatsim.utils.data.relative_actions import to_absolute
                a = to_absolute(a, reference, self.action_space)
            out.append(a)
        return out

    def _launch(self, obs) -> None:
        reference = None
        if self.relative_actions:
            reference = self.safe_to_numpy(
                obs["joint_positions" if self.action_space == "joints" else "state"]).astype(np.float64).flatten()
        q = self.policy._queues
        batch = {k: torch.stack(list(v), dim=1) for k, v in q.items() if k != "action" and len(v)}
        job = self._executor.submit(self._generate, batch) if self._executor else self._generate(batch)
        self._pending = (self._step, reference, job)

    def _lead(self) -> int:
        """Acciones que deben quedar en el bloque al lanzar la predicción siguiente."""
        n_exec = self.policy.config.n_action_steps
        cap = min(n_exec - 1, self._full_steps() - n_exec)
        if self.async_steps is not None:
            return max(1, min(self.async_steps, cap))
        if not self.chunk_latencies_ms or not self._call_period:
            return min(2, cap)
        lat = float(np.median(self.chunk_latencies_ms[-5:])) / 1000
        return max(1, min(int(np.ceil(lat / self._call_period)) + 1, cap))

    def _async_action(self, obs, obs_frame) -> np.ndarray:
        import time
        now = time.monotonic()
        if self._last_call is not None:
            dt = now - self._last_call
            self._call_period = dt if self._call_period is None else 0.8 * self._call_period + 0.2 * dt
        self._last_call = now
        self._observe_only(obs_frame)
        n_exec = self.policy.config.n_action_steps
        if not self._aq and self._pending is None:          # primer bloque del ensayo: síncrono
            self._launch(obs)
        elif self._pending is None and len(self._aq) <= self._lead():
            self._launch(obs)
        if self._pending is not None:
            launched, reference, job = self._pending
            if self._executor is not None:
                ready = job.done() or not self._aq            # sin acciones: hay que esperarla
            else:
                ready = not self._aq                          # simulación: llega justo al acabarse el bloque
            if ready:
                raw = job.result() if self._executor is not None else job
                skip = self._step - launched
                self._aq = deque(self._decode(raw, reference)[skip:skip + n_exec])
                self._pending = None
                self.async_swaps.append(skip)
        self._step += 1
        return self._aq.popleft()

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """
        obs["base_rgb"]        -> (H, W, 3)
        obs["joint_positions"] -> (6,)
        obs["state"] -> (7,)
        """
        
        obs_dict = obs.copy()
        
        for i in range(1, 6):
            p.resetJointState(self.dummy_robot, i, obs_dict['joint_positions'][i-1])
        
        
        if self.waypoint_tolerance is not None and not self.make_new_prediction:
            if self._waypoint_done(np.asarray(obs_dict["joint_positions"][:5], dtype=float)):
                self.make_new_prediction = True
            else:
                self._observe_only(self._build_obs(obs))

        if self.make_new_prediction:
            obs_frame = self._build_obs(obs)  # ya normalizado por self.preprocess

            if self.relative_actions and self._new_chunk_next():
                # el chunk que viene se entrenó relativo al estado del último paso observado
                # (pose: pos + euler; joints: las 5 articulaciones)
                self._chunk_reference = self.safe_to_numpy(
                    obs["joint_positions" if self.action_space == "joints" else "state"]).astype(np.float64).flatten()
            if getattr(self, "_async", False):     # los tests arman el agente sin __init__
                self.new_chunk = False
                action_np = self._async_action(obs, obs_frame)
            else:
                self.new_chunk = self._new_chunk_next()
                action = self.policy.select_action(obs_frame)
                action = self.postprocess(action)

                action_np = action.squeeze().cpu().numpy()
                if self.relative_actions:
                    from splatsim.utils.data.relative_actions import to_absolute
                    action_np = to_absolute(action_np, self._chunk_reference, self.action_space)
            self.action_prediction = action_np
            print(f"New action prediction: {self.action_prediction}")

            if self.action_space == "joints":
                self.target_joints = np.asarray(self.action_prediction[:5], dtype=float)
                self.ee_gripper = self.action_prediction[5]
            else:
                self.ee_pose = self.action_prediction[:3]
                self.ee_rot = self.action_prediction[3:6]
                self.ee_gripper = self.action_prediction[6]

            self.make_new_prediction = False
            self._held = 0

        joints_n = 5
        if self.action_space == "joints":
            dummy_joint_pos = self.target_joints        # sin IK
        else:
            ee_pose = self.ee_pose
            ee_rot = self.ee_rot

            ee_quat = p.getQuaternionFromEuler(ee_rot)
            print(f"ee_pose: ({ee_pose[0]:.3f}, {ee_pose[1]:.3f}, {ee_pose[2]:.3f})")
            print(f"ee_rot: ({ee_rot[0]:.3f}, {ee_rot[1]:.3f}, {ee_rot[2]:.3f})")

            self.draw_pose(ee_pose, ee_quat, life_time=1)

            rest = obs_dict["joint_positions"][:len(self.joint_indices)]
            dummy_joint_pos = self._solve_ik(ee_pose, ee_quat, rest)

        # calculate difference between current and target joint angles
        joint_diff = np.array(dummy_joint_pos)[:joints_n] - np.array(obs_dict['joint_positions'])[:joints_n]
        if self.waypoint_tolerance is not None:
            # la próxima llamada decide, con la posición a la que llegó, si sigue con esta acción
            self._held += 1
            self._last_joints = np.array(dummy_joint_pos, dtype=float)[:joints_n]
        elif np.linalg.norm(joint_diff) < 2.0:
            self.make_new_prediction = True
        else:
            print(f"Joint difference norm: {np.linalg.norm(joint_diff):.3f}")
            print(f"Joint difference: {joint_diff}")

        joints = np.array(dummy_joint_pos)[:joints_n]
        gripper = self.gripper_command()
        if self.close_when_cuttable:
            gripper = self._cuttable_command(obs_dict)
        if self.close_detector is not None:
            joints, gripper = self._detector_command(obs_dict, joints, gripper)
        if self.hold_while_closing:
            joints, gripper = self._hold_for_closing(obs_dict, joints, gripper)
        if self.latch_closed:
            gripper = self._latch(obs_dict, joints.size, gripper)
        joints = np.append(joints, gripper)
        
        return joints
    