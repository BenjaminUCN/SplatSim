import datetime
import glob
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tyro
import termcolor

import cv2


from splatsim.agents.agent import BimanualAgent, DummyAgent
from splatsim.agents.gello_agent import GelloAgent
from gello.data_utils.format_obs import save_frame
from gello.env import RobotEnv
from splatsim.robots.robot import PrintRobot
from gello.zmq_core.robot_node import ZMQClientRobot
from gello.zmq_core.camera_node import ZMQClientCamera
from splatsim.utils.paths import load_yaml
from splatsim.utils.remote_call import call




def print_color(*args, color=None, attrs=(), **kwargs):
    if len(args) > 0:
        args = tuple(termcolor.colored(arg, color=color, attrs=attrs) for arg in args)
    print(*args, **kwargs)


def teleop_loop(robot, agent, args) -> None:
    """GELLO con sim_clock=realtime: manda comandos a --hz sin pedir observaciones (renderizar
    cuesta ~0.2 s). Las cámaras que verá la política llegan aparte, por la vista previa del
    servidor, a lo que dé el render. Para grabar: 'r'/'s' + Enter en el servidor o el panel;
    se graba solo el estado y las imágenes se renderizan después (scripts/xarm5/recordings/render_recordings.py)."""
    names = ["base_rgb"] if args.no_wrist_camera else ["wrist_rgb", "base_rgb"]
    dofs = robot.num_dofs()
    print_color("\nTeleoperación en tiempo real (sim_clock=realtime) 🚀", color="green", attrs=("bold",))
    since, loop_hz, preview_hz, last_preview = -1, None, None, None
    prev = None
    start = time.time()
    while True:
        loop_start = time.time()
        if prev is not None:
            inst = 1 / max(loop_start - prev, 1e-6)
            loop_hz = inst if loop_hz is None else 0.9 * loop_hz + 0.1 * inst
        prev = loop_start

        action = agent.act({})
        robot.command_joint_state(action[:dofs])

        frame = None if args.no_camera_windows else call(robot, "get_preview", names=names, since=since)
        if frame is not None:
            since = frame["id"]
            now = time.time()
            if last_preview is not None:
                inst = 1 / max(now - last_preview, 1e-6)
                preview_hz = inst if preview_hz is None else 0.8 * preview_hz + 0.2 * inst
            last_preview = now
            for name, img in frame["images"].items():
                cv2.imshow(name, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)

        message = f"\rTime passed: {time.time() - start:.1f}"
        if loop_hz is not None:
            message += f"  loop {loop_hz:4.1f}/{args.hz} Hz"
        if preview_hz is not None:
            message += f"  cámaras {preview_hz:4.1f} Hz"
        print_color(message + "          ", color="white", attrs=("bold",), end="", flush=True)
        time.sleep(max(0, 1 / args.hz - (time.time() - loop_start)))


@dataclass
class Args:
    agent: str = "none"
    robot_port: int = 6001
    wrist_camera_port: int = 5000
    base_camera_port: int = 5001
    hostname: str = "127.0.0.1"
    robot_type: str = None  # only needed for quest agent or spacemouse agent
    #hz: int = 100
    hz: int = 30
    start_joints: Optional[Tuple[float, ...]] = None

    gello_port: Optional[str] = None
    mock: bool = False
    use_save_interface: bool = False
    data_dir: str = "~/data/bc_data"
    bimanual: bool = False
    verbose: bool = False

    # LeRobot conversion after session
    convert_to_lerobot: bool = False
    lerobot_input_dir: Optional[str] = None  # si None, usa data_dir/agent automáticamente
    lerobot_output_dir: str = "~/datasets/splatsim_v3"
    #lerobot_fps: int = 20
    lerobot_fps: int = 30

    # Camera flags
    no_wrist_camera: bool = False
    # sin las ventanas de cv2 con las cámaras (base/wrist); en teleoperación realtime tampoco se
    # piden las vistas al servidor. Las vistas siguen en la ventana Cameras del panel
    no_camera_windows: bool = False

    # lerobot_diffusion: modelo y dataset con que se entrenó, carpeta o repo del Hugging Face Hub
    # (user/repo o URL); None -> los por defecto del agente; el dataset se busca en configs/registry.yaml
    checkpoint: Optional[str] = None
    dataset_root: Optional[str] = None
    # lerobot_diffusion: las mismas opciones de inferencia que run_policy_trials.py (None/False: las del modelo)
    noise_scheduler: Optional[str] = None
    num_inference_steps: Optional[int] = None
    hold_while_closing: bool = False
    latch_closed: bool = False
    close_detector: Optional[str] = None
    detector_threshold: float = 0.9
    detector_consecutive: int = 2


def main(args):
    if args.mock:
        robot_client = PrintRobot(8, dont_print=False)
        camera_clients = {}
    else:
        camera_clients = {
            # you can optionally add camera nodes here for imitation learning purposes
            #"wrist": ZMQClientCamera(port=args.wrist_camera_port, host=args.hostname),
            #"base": ZMQClientCamera(port=args.base_camera_port, host=args.hostname),
        }
        robot_client = ZMQClientRobot(port=args.robot_port, host=args.hostname)
    env = RobotEnv(robot_client, control_rate_hz=args.hz, camera_dict=camera_clients)

    if args.bimanual:
        if args.agent == "gello":
            # dynamixel control box port map (to distinguish left and right gello)
            right = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT7WBG6A-if00-port0"
            left = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT7WBEIA-if00-port0"
            left_agent = GelloAgent(port=left)
            right_agent = GelloAgent(port=right)
            agent = BimanualAgent(left_agent, right_agent)
        elif args.agent == "quest":
            from splatsim.agents.quest_agent import SingleArmQuestAgent

            left_agent = SingleArmQuestAgent(robot_type=args.robot_type, which_hand="l")
            right_agent = SingleArmQuestAgent(
                robot_type=args.robot_type, which_hand="r"
            )
            agent = BimanualAgent(left_agent, right_agent)
            # raise NotImplementedError
        elif args.agent == "spacemouse":
            from splatsim.agents.spacemouse_agent import SpacemouseAgent

            left_path = "/dev/hidraw0"
            right_path = "/dev/hidraw1"
            left_agent = SpacemouseAgent(
                robot_type=args.robot_type, device_path=left_path, verbose=args.verbose
            )
            right_agent = SpacemouseAgent(
                robot_type=args.robot_type,
                device_path=right_path,
                verbose=args.verbose,
                invert_button=True,
            )
            agent = BimanualAgent(left_agent, right_agent)
        else:
            raise ValueError(f"Invalid agent name for bimanual: {args.agent}")

        # System setup specific. This reset configuration works well on our setup. If you are mounting the robot
        # differently, you need a separate reset joint configuration.
        reset_joints_left = np.deg2rad([0, -90, -90, -90, 90, 0, 0])
        reset_joints_right = np.deg2rad([0, -90, 90, -90, -90, 0, 0])
        reset_joints = np.concatenate([reset_joints_left, reset_joints_right])
        curr_joints = env.get_obs()["joint_positions"]
        max_delta = (np.abs(curr_joints - reset_joints)).max()
        steps = min(int(max_delta / 0.01), 100)

        for jnt in np.linspace(curr_joints, reset_joints, steps):
            env.step(jnt)
    else:
        if args.agent == "gello":
            gello_port = args.gello_port
            if gello_port is None:
                usb_ports = glob.glob("/dev/serial/by-id/*")
                print(f"Found {len(usb_ports)} ports")
                if len(usb_ports) > 0:
                    gello_port = usb_ports[0]
                    print('all usb ports:', usb_ports)
                    print(f"using port {gello_port}")
                else:
                    raise ValueError(
                        "No gello port found, please specify one or plug in gello"
                    )
            if args.start_joints is None:
                reset_joints = np.deg2rad(
                    [0, -90, 90, -90, -90, 0, 0]
                )  # Change this to your own reset joints
            else:
                reset_joints = args.start_joints
                reset_joints = np.array(reset_joints)
            agent = GelloAgent(port=gello_port, start_joints=reset_joints)
            # curr_joints = env.get_obs()["joint_positions"]
            
            # #if not np array, then convert to np array
            # if not isinstance(curr_joints, np.ndarray):
            #     curr_joints = np.array(curr_joints)
            
            # if reset_joints.shape == curr_joints.shape:
            #     max_delta = (np.abs(curr_joints - reset_joints)).max()
            #     steps = min(int(max_delta / 0.01), 100)

            #     for jnt in np.linspace(curr_joints, reset_joints, steps):
            #         env.step(jnt)
            #         time.sleep(0.001)
            startup_steps = 2
            query_new_joints_per_startup_step = True
        elif args.agent == "quest":
            from splatsim.agents.quest_agent import SingleArmQuestAgent

            agent = SingleArmQuestAgent(robot_type=args.robot_type, which_hand="l")
            startup_steps = 100
            query_new_joints_per_startup_step = True
        elif args.agent == "spacemouse":
            from splatsim.agents.spacemouse_agent import SpacemouseAgent

            agent = SpacemouseAgent(robot_type=args.robot_type, verbose=args.verbose)
            startup_steps = 100
            query_new_joints_per_startup_step = True
        elif args.agent == "dummy" or args.agent == "none":
            # robots that report a reset pose (e.g. the xArm5 splat server) go there instead of zeros
            reset_target = robot_client.get_observations().get("reset_joint_command")
            agent = DummyAgent(num_dofs=robot_client.num_dofs(), target=reset_target)
            startup_steps = 2
            query_new_joints_per_startup_step = True
        elif args.agent == "policy":
            from splatsim.agents.policy_agent import DiffusionAgent
            agent = DiffusionAgent(port="/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0")
            startup_steps = 25
            query_new_joints_per_startup_step = True
        elif args.agent == "policy6DOF":
            from splatsim.agents.policy_agent_6DOF import DiffusionAgent
            agent = DiffusionAgent(port="/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0")
            startup_steps = 25
            query_new_joints_per_startup_step = True
        elif args.agent == "lerobot_diffusion":
            from splatsim.agents.lerobot_diffusion_agent import LeRobotDiffusionAgent
            agent = LeRobotDiffusionAgent(
                checkpoint=args.checkpoint,
                dataset_root=args.dataset_root,
                device="cuda",
                noise_scheduler=args.noise_scheduler,
                num_inference_steps=args.num_inference_steps,
                hold_while_closing=args.hold_while_closing,
                latch_closed=args.latch_closed,
                close_detector=args.close_detector,
                detector_threshold=args.detector_threshold,
                detector_consecutive=args.detector_consecutive,
            )
            startup_steps = 2
            query_new_joints_per_startup_step = True
        elif args.agent == "ik":
            from splatsim.agents.ik_agent import InverseKinematicAgent
            agent = InverseKinematicAgent(device="cuda")
            startup_steps = 2
            query_new_joints_per_startup_step = True
        elif args.agent == "servoing":
            from splatsim.agents.servoing_agent import ServoingAgent
            agent = ServoingAgent(port="/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0")
            startup_steps = 25
            query_new_joints_per_startup_step = True
        elif args.agent == "interface":
            from splatsim.agents.interface_agent import InterfaceAgent
            agent = InterfaceAgent()
            startup_steps = 2
            query_new_joints_per_startup_step = True
        elif args.agent == "text_interface":
            from splatsim.agents.text_interface_agent import TextInterfaceAgent
            agent = TextInterfaceAgent()
            startup_steps = 2
            query_new_joints_per_startup_step = False
        elif args.agent == "slider_interface":
            from splatsim.agents.slider_interface_agent import SliderInterfaceAgent
            agent = SliderInterfaceAgent()
            startup_steps = 2
            query_new_joints_per_startup_step = False
        elif args.agent == "replay_action":
            from splatsim.agents.replay_action_agent import ReplayActionAgent
            folder_config = load_yaml("configs/folder_configs.yaml")
            traj_folder = folder_config["traj_folder"]
            agent = ReplayActionAgent(traj_folder=traj_folder, env=env, save_images=False)
            startup_steps = 2
            query_new_joints_per_startup_step = False
        elif args.agent == "replay_trajectory":
            from splatsim.agents.replay_trajectory_agent import ReplayTrajectoryAgent
            folder_config = load_yaml("configs/folder_configs.yaml")
            traj_folder = folder_config["traj_folder"]
            agent = ReplayTrajectoryAgent(traj_folder=traj_folder, env=env, save_images=False)
            startup_steps = 2
            query_new_joints_per_startup_step = False
        elif args.agent == "replay_trajectory_and_save":
            from splatsim.agents.replay_trajectory_agent import ReplayTrajectoryAgent
            folder_config = load_yaml("configs/folder_configs.yaml")
            traj_folder = folder_config["traj_folder"]
            agent = ReplayTrajectoryAgent(traj_folder=traj_folder, env=env, save_images=True)
            startup_steps = 2
            query_new_joints_per_startup_step = False
        else:
            raise ValueError("Invalid agent name")
        
    if args.use_save_interface:
        from gello.data_utils.keyboard_interface import KBReset

    # No more importing after this point

    # going to start position
    print("Going to start position")
    start_pos = agent.act(env.get_obs())
    obs = env.get_obs()
    joints = obs["joint_positions"]
    
    if not isinstance(joints, np.ndarray):
        joints = np.array(joints)
    
    #if start pose is of dimension 7 and joints is of dimension 6, then add last element to joints
    if start_pos.shape[0] == 7 and joints.shape[0] == 6:
        joints = np.append(joints, start_pos[-1])
        
    
    print('start_pos:', start_pos)
    print('joints:', joints)

    abs_deltas = np.abs(start_pos - joints)
    id_max_joint_delta = np.argmax(abs_deltas)

    # max_joint_delta = 0.8
    # if abs_deltas[id_max_joint_delta] > max_joint_delta:
    #     id_mask = abs_deltas > max_joint_delta
    #     print()
    #     ids = np.arange(len(id_mask))[id_mask]
    #     for i, delta, joint, current_j in zip(
    #         ids,
    #         abs_deltas[id_mask],
    #         start_pos[id_mask],
    #         joints[id_mask],
    #     ):
    #         print(
    #             f"joint[{i}]: \t delta: {delta:4.3f} , leader: \t{joint:4.3f} , follower: \t{current_j:4.3f}"
    #         )
    #     return

    print(f"Start pos: {len(start_pos)}", f"Joints: {len(joints)}")
    assert len(start_pos) == len(
        joints
    ), f"agent output dim = {len(start_pos)}, but env dim = {len(joints)}"

    max_delta = 0.05
    command_joints = start_pos
    for _ in range(startup_steps):
        obs = env.get_obs()
        if query_new_joints_per_startup_step:
            command_joints = agent.act(obs)
        current_joints = obs["joint_positions"]
        if not isinstance(current_joints, np.ndarray):
            current_joints = np.array(current_joints)
        
        flag = False
        if command_joints.shape[0] == 7 and current_joints.shape[0] == 6:
            current_joints = np.append(current_joints, command_joints[-1])
            flag = True
        
        delta = command_joints - current_joints
        max_joint_delta = np.abs(delta).max()
        if max_joint_delta > max_delta:
            delta = delta / max_joint_delta * max_delta
        
            
        if flag:
            delta = delta[:-1]
            current_joints = current_joints[:-1]
        env.step(current_joints + delta) # ------------------------------

    obs = env.get_obs()
    joints = obs["joint_positions"]
    if not isinstance(joints, np.ndarray):
        joints = np.array(joints)
    
    action = agent.act(obs)
    
    if action.shape[0] == 7 and joints.shape[0] == 6:
        joints = np.append(joints, action[-1])
    
    
    # if (action - joints > 0.5).any():
    #     print("Action is too big")

    #     # print which joints are too big
    #     joint_index = np.where(action - joints > 0.8)
    #     for j in joint_index:
    #         print(
    #             f"Joint [{j}], leader: {action[j]}, follower: {joints[j]}, diff: {action[j] - joints[j]}"
    #         )

    if args.use_save_interface:
        kb_interface = KBReset()

    print_color("\nStart 🚀🚀🚀", color="green", attrs=("bold",))

    # RobotEnv.get_obs solo copia algunas claves: sim_clock se le pide al servidor
    if (args.agent == "gello" and not args.mock and not args.use_save_interface
            and robot_client.get_observations().get("sim_clock") == "realtime"):
        try:
            teleop_loop(robot_client, agent, args)
        except KeyboardInterrupt:
            print_color("\nDeteniendo...", color="red", attrs=("bold",))
        return

    save_path = None
    start_time = time.time()
    loop_hz = None  # frecuencia real del lazo (promedio móvil), para ver si alcanza --hz
    prev_loop_start = None
    try:
     while True:
        loop_start = time.time()
        if prev_loop_start is not None:
            inst = 1 / max(loop_start - prev_loop_start, 1e-6)
            loop_hz = inst if loop_hz is None else 0.9 * loop_hz + 0.1 * inst
        prev_loop_start = loop_start

        num = time.time() - start_time
        message = f"\rTime passed: {round(num, 2)}"
        if loop_hz is not None:
            message += f"  loop {loop_hz:4.1f}/{args.hz} Hz"
            if loop_hz < 0.9 * args.hz:
                message += " (bajo --hz)"
        message += "          "
        print_color(
            message,
            color="white",
            attrs=("bold",),
            end="",
            flush=True,
        )
        action = agent.act(obs)
        dt = datetime.datetime.now()
        if args.use_save_interface:
            state = kb_interface.update()
            if state == "start":
                dt_time = datetime.datetime.now()
                save_path = (
                    Path(args.data_dir).expanduser()
                    / args.agent
                    / dt_time.strftime("%m%d_%H%M%S")
                )
                save_path.mkdir(parents=True, exist_ok=True)
                print(f"Saving to {save_path}")
            elif state == "save":
                assert save_path is not None, "something went wrong"
                #check whether each element of dict is not None
                if all(value is not None for value in obs.values()):
                    save_frame(save_path, dt, obs, action)
                    print('success')
    
            elif state == "normal":
                save_path = None
            else:
                raise ValueError(f"Invalid state {state}")
            
        if flag:
            action = action[:-1]
        obs = env.step(action)

        active_cameras = [] if args.no_camera_windows else (
            ["base_rgb"] if args.no_wrist_camera else ["wrist_rgb", "base_rgb"])
        for img_obs_name in active_cameras:
            if img_obs_name not in obs or obs[img_obs_name] is None:
                continue
            frame = obs[img_obs_name]
            
            if hasattr(frame, 'detach'):
                frame = np.transpose(frame.detach().cpu().numpy(), (1, 2, 0))  # CxHxW -> HxWxC
                frame = (frame * 255).astype(np.uint8)

            cv2.imshow(img_obs_name, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cv2.waitKey(1)

        loop_end = time.time()
        loop_duration = loop_end - loop_start
        # Keep the time locked at a fixed rate
        #sleep_time = max(0, (1 / 50) - (loop_duration))
        sleep_time = max(0, (1 /args.hz) - (loop_duration))
        if sleep_time > 0:
            time.sleep(sleep_time)
    except KeyboardInterrupt:
        print_color("\nDeteniendo...", color="red", attrs=("bold",))
    finally:
        if args.convert_to_lerobot:
            from splatsim.utils.data.lerobot_conversion import run_conversion, ConversionConfig
            print_color("\n[LeRobot] Iniciando conversión de .pkl a LeRobot v3...", color="yellow", attrs=("bold",))
            input_dir = (
                Path(args.lerobot_input_dir).expanduser()
                if args.lerobot_input_dir
                else Path(args.data_dir).expanduser() / args.agent
            )
            config = ConversionConfig(
                input_dirs=[input_dir],
                output_dir=Path(args.lerobot_output_dir).expanduser(),
                fps=args.lerobot_fps,
            )
            run_conversion(config, repo_suffix=datetime.datetime.now().strftime("%y%m%d_%H%M"))


if __name__ == "__main__":
    main(tyro.cli(Args))