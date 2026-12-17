# xArm5 Lite tomato harvesting

How this fork uses SplatSim with a **uFactory xArm5 Lite** for robotic tomato harvesting: the simulation and real-robot servers, the control panel, GELLO teleoperation and recording, rendering, training, the registry, and policy trials. For installation and the original SplatSim workflow see the [main README](../README.md). Commands and paths are relative to the repository root.

- [Paths to configure](#paths-to-configure)
- [Run the simulation server](#run-the-simulation-server)
- [Control modes](#control-modes)
- [Real xArm5 station](#real-xarm5-station)
- [hand_held_XL330 gripper](#hand_held_xl330-gripper)
- [Replay recordings in each control mode](#replay-recordings-in-each-control-mode)
- [Teleoperate and record with GELLO](#teleoperate-and-record-with-gello)
- [Record demonstrations](#record-demonstrations)
- [Perception episodes (starting arm pose × tomato category)](#perception-episodes-starting-arm-pose--tomato-category)
- [Train the diffusion policy](#train-the-diffusion-policy)
- [Training queue](#training-queue)
- [Training queue panel](#training-queue-panel)
- [Registry of recordings, datasets and models](#registry-of-recordings-datasets-and-models)
- [Run the diffusion policy](#run-the-diffusion-policy)
- [Automated policy trials](#automated-policy-trials)
- [Grasp point and success](#grasp-point-and-success)
- [Comparing models](#comparing-models)

The scripts added by this fork are in `scripts/xarm5/`, one folder per stage:

| Folder | Scripts |
|---|---|
| `scene/` | splats of real objects and scenes (`splat_from_video.py`, `real_tomato_object.py`, `add_peduncle.py`, `segment_leaf.py`, `splat_object_urdf.py`, `hand_held_splat.py`), scene previews and the grasp point |
| `robot/` | URDF and meshes of the hand_held_XL330 gripper and the D435i, gripper calibration, wrist-camera frame check |
| `recordings/` | planner demos (`plan_trajectories.py`, `plan_perception_episodes.py`), rendering, mirroring, replay, review, occlusion and maintenance of recordings |
| `dataset/` | LeRobot dataset tools (resize, joint space, comparison) and the registry (`build_registry.py`) |
| `training/` | `train_diffusion.py`, the training queue and its panel, data jobs, the close detector |
| `trials/` | automated policy trials and their comparison |
| `cloud/` | cloud orchestrator panel and the trials stage on a pod |
| `upkeep/` | disk upkeep: prune verified render PNGs, pack trial images |

Scripts that import each other do it as a package (`from scripts.xarm5.recordings.render_recordings import make_server`), with the repository root on `sys.path`. `scripts/` keeps SplatSim's own scripts; three of them are also the entry points of the xArm5 workflow and were extended for it: `launch_nodes.py` (simulation or real-robot server), `run_env_sim.py` (GELLO or policy client) and `launch_camera_nodes.py` (RealSense cameras). Run everything from the repository root.

## Paths to configure

Paths to data outside the repo are written relative to the home folder (`~/...`), so the same configs work for any user as long as the data has the same layout under the home folder:

| Path | What it holds |
|---|---|
| `~/data/xarm5_lite_urdf/ufactory_xarm5_urdf/` | xArm5 URDF (`urdf_path` in `configs/object_configs/objects.yaml`, IK in the agents) |
| `~/data/Colmaps/<scene>/` | colmap folder and gaussian splat output of each scene (`source_path`, `model_path`) |
| `~/data/bc_data/` | recordings (`traj_folder` in `configs/folder_configs.yaml`) |
| `~/lerobot/splatsim_test_data/` | LeRobot datasets |
| `~/lerobot/examples/tutorial/diffusion/outputs/` | trained models |

Configs are read with `splatsim.utils.paths.load_yaml`, which expands `~` in every path; scripts that write paths (`build_registry.py`, `estimate_grasp_point.py`, `articulated_robot_pipeline.py`) write them back with `~`. Write new paths in configs as `~/...`, not `/home/<user>/...`.

Each scene also needs `data/labels_path/<robot_name>_labels.npy` and `data/pcds_path/<robot_name>_pcd.ply`, which are included for `xarm5_lite_plant_v0`–`v3`.

## Run the simulation server

```bash
python scripts/launch_nodes.py --robot sim_xarm5 --robot_name xarm5_lite_plant_v3 --hz 10
```

- `--robot`: `sim_xarm5` (default) for the simulation, `xarm5` for the real robot.
- `--robot_name`: the scene from `objects.yaml` (default `xarm5_lite_plant_v3`, the latest).

Both defaults point at this setup, so `python scripts/launch_nodes.py --hz 10` is the same command.
- `--gui`: `viser` (default) opens a web control panel at http://localhost:8080 (`--panel_port`); `pybullet` keeps the old PyBullet sliders and buttons instead.
- `--control_mode`: how joint targets (from the policy or GELLO) are followed: `position` (default), `interp` or `velocity`; see [Control modes](#control-modes).
- `--move_apple`: only with `--gui pybullet`, adds the tomato sliders and buttons (the viser panel always has them).
- `--hz`: the rate at which the client sends commands. **It must match `--hz` of the client** (`run_env_sim.py`, default 30). Each command advances the simulation by exactly `1/hz` seconds, so recorded frames are evenly spaced in simulated time.
- `--sim_clock`: `fixed` (default) is the behavior above, right for the policy and trials: the dataset step and the policy step are the same simulated time no matter how slow rendering is. If the client loop can't keep up with `--hz`, the simulation runs in slow motion. For **GELLO teleoperation** use `realtime` (see [Teleoperate and record with GELLO](#teleoperate-and-record-with-gello)): physics runs continuously at wall-clock speed and commands only change the target. `run_env_sim.py` prints the actual loop rate next to `--hz`.

The server renders `base_rgb`, `base_left_rgb`, `base_right_rgb` and `wrist_rgb` from the gaussian splat; render only an arrangement with `--arrangement 2cam`, or any subset with `--cameras base_rgb wrist_rgb` (every rendered camera is recorded). Camera FoV, recording length and other constants live in `splatsim/robots/xarm/config.py`.

**Control panel (viser).** Open http://localhost:8080 in a browser. The 3D view shows the robot's URDF following its joints (the same URDF PyBullet loads; *Robot → Show robot (URDF)* hides it; needs `yourdfpy`, in `requirements.txt`), the world frame, the end effector, the base camera frustums, the tomato and the saved grid positions. On the real arm the base cameras are drawn from their pose and intrinsics in `configs/xarm5_real.yaml` (field of view, D435i body, name; *Robot → Show base cameras*), and the URDF is a copy without the wrist camera's axis cylinders (`build_hand_held_urdf.py --no-camera-axes`). The controls are split into a main panel (docked right) with two tabs and a separate *Cameras* window (docked left); both can be moved, docked or minimized.

*Run* tab:
- *Robot*: Reset Robot Joints, the control mode (`position` / `interp` / `velocity`, see [Control modes](#control-modes)), which can be changed while a policy runs and resumes from the current pose, and the sim clock (`fixed` / `realtime`, see `--sim_clock`). **Control Hz** changes the server's `--hz` without restarting it: Run and the trials use the new rate, and the model info warns when it differs from the fps of the model's dataset. In sim it must divide the 240 Hz physics rate (5, 10, 15, 20, 30...) so each command is a whole number of steps; on the real arm it is 1-30 Hz. It can't change while a policy started from the panel is running or a recording is active.
- *Policy*: pick a model from `configs/registry.yaml` (by `name`, or `suggested_name`), see its description, cameras and dataset, and Run / Stop it. Run starts `run_env_sim.py --agent lerobot_diffusion --checkpoint <model>` in another process with the server's `--hz` and port (optionally resetting the robot first); its output goes to the server terminal. Reload Registry picks up a regenerated registry. Its *Inference* subfolder sets the sampler, inference steps, *Hold while closing*, *Latch closed* and the close detector, passed to Run and to the Trials tab (initial values: `policy_options` in `configs/xarm5_real.yaml`). Run and the Trials tab share the Stop button: only one client drives the robot at a time. *Load model* adds a model by path or from the Hugging Face Hub, for machines that don't have the registry's folders (e.g. a laptop next to the real arm): the model's final folder (`config.json` + `model.safetensors`) or its Hub repo (`user/repo` or a huggingface.co URL), and the LeRobot dataset it was trained on, also a folder or Hub repo (empty = the one in the registry: its folder if it is on this machine, else its Hub repo). It checks that the dataset has the model's cameras, selects it, and passes `--dataset_root` to Run and the trials; loaded models are kept in `configs/local_models.yaml` (not in git) and listed first, marked `· local`.
- *Trials* tab: runs `run_policy_trials.py`. Tick one or more models (the `· local` ones are ticked at start; with several, each position and trial runs all of them with the tomato in the same place, in rotating order, each in its own folder `~/data/policy_trials/<checkpoint folder>/<date>/`), the grid, positions (`4-15`, `0,2,5-7`, empty = all), trials per position and seconds per trial; it shows the number of trials and a rough duration. *Condition* is a free label saved in `trials.csv` (`--condition`); *Leaf occlusion* (real arm, `--leaf_conditions`): tick *No leaf* and/or *Leaf on <camera>*; every ticked condition runs with the tomato in the same place, in rotating order, and a camera condition runs only the models that use that camera (*All models in every condition* = `--leaf_all_models`). Before each trial one question asks to place the tomato and the leaf; every camera view shows how much of the tomato is covered: the leaf's camera against the cover % ± tolerance, the others against 0 (they must stay clear). `trials.csv` keeps the condition in `leaf_cover_camera` (empty = no leaf), the cover in each view in `leaf_cover_by_camera`, and each model's place in `--models` in `model_index`. From home the wrist camera does not see the tomato, so its cover cannot be measured. *Resume* lists the runs that all ticked models have, with how many trials each has done, to continue a stopped run with `--resume` (keep the same grid, positions and trials per position). The inference options come from Run → Policy → Inference. **Record one trial here** runs one trial of the single ticked model at the tomato's current position without moving it (`--here`): recording starts when the policy starts acting and lasts *Trial seconds* (its `pos_idx` is the grid index if the tomato is on a grid position, else -1). Initial values: `trial_options` in `configs/xarm5_real.yaml`. The progress, last result and results folders show below the buttons, with the *Operator* box.
- *GELLO*: Start GELLO / Stop launches `run_env_sim.py --agent gello --gello_port <port> --start_joints <joints>` as the client (it shares the one-client slot with the policy). *Port* lists the connected ports that have a calibration in `PORT_CONFIG_MAP` (`splatsim/agents/gello_agent.py`; the agent requires that exact name, e.g. `/dev/ttyACM0`) and warns if you lack permission (`sudo usermod -aG dialout $USER`); *Start joints* comes from `configs/gello.yaml`. Untick *Camera windows* to start it without the cv2 windows of `base_rgb` / `wrist_rgb` (`--no_camera_windows`; with `realtime` it then stops asking the server for those views too); the panel's *Cameras* window keeps showing them, and with `realtime` it gets them from the same render thread, outside the physics lock. The client runs at 30 Hz (`realtime_hz`) with `--sim_clock realtime`, otherwise at the server's Control Hz.
- *Recording*: Start / Stop (same as `r`/`s` + Enter in the terminal) and the frame count. *Folder* picks where new recordings go, among the folders next to the default one (e.g. `~/data/bc_data/*`), and *Create Folder* makes a new one; it shows how many episodes the folder has and warns when its recordings are of the other kind (with images vs state only) than what the server records now. The folder can't change during a recording.
- *Replay*: replays recorded episodes on the robot in each control mode, see [Replay recordings in each control mode](#replay-recordings-in-each-control-mode).

*Scene* tab:
- *Tomato*: xyz, rpy (degrees, about the world x, y, z axes; 0, 0, 0 = upright), a gizmo that moves and rotates it, Random Position, Save Position to Grid, and a list to load a saved grid position (or click its orange sphere in the 3D view); **Remove Grid Position** removes the selected one from the grid after a confirmation (the later positions move down one number; trials already run keep their old `pos_idx`). Random Position and loading a grid position keep the tomato's rotation; the grid stores positions only, and `run_policy_trials.py` puts the tomato upright. *Random range* sets where Random Position puts the tomato, with *Shape*:
  - `box`: min / max corners as numbers or by dragging the corners of the translucent orange box in the 3D view.
  - `hemisphere`: a half shell around the arm's shoulder, so the tomato stays within reach: *Center* (default the shoulder, joint2, 0.267 m above the base), *Radius min/max* (default 0.5–0.95 m; with the grasp point 0.17 m past the end effector the arm reaches about 0.93 m from the shoulder), *Facing* (the horizontal direction of its axis, 180° = −x, towards the plant), *Z min/max* (cuts it at those heights) and *X min/max* (cuts it along x, e.g. to keep the tomato away from the robot or from the wall; ±1.5 m, the default, is no cut). Random Position (and `plan_trajectories.py`) samples it uniformly. Its info line counts how many grid positions fall inside.
  - *Show range* draws it in the 3D view and *Gizmos* adds its drag handles (the box corners or the hemisphere center); both off by default. Random Position uses the range right away; *Save Range* keeps the shape and both ranges in `configs/apple_grid.yaml` (`random_shape`, `random_range`, `random_hemisphere`, next to the grid positions) for the next runs. Without saved values they are `APPLE_RANGE` and `APPLE_HEMISPHERE` in `splatsim/robots/xarm/config.py`, with the box selected.
- *Base cameras*: one tab per camera with its xyz / rpy; drag the gizmo in the 3D view or type the values. Save Camera Poses.

*Tools* tab: **Start** / **Stop** the recordings reviewer (`review_recordings.py`, port 8081) and the training queue (`train_server.py`, port 8082) without another terminal, each with a link that opens it in a new browser tab (using the host this panel was opened with, so it also works from another computer). They run in their own session, so stopping the robot server does not stop them (nor does stopping the queue stop a training in progress); their output goes to `~/.cache/splatsim/tools/<script>.log`. Stop also works on a tool started by an earlier run of the panel or from a terminal: the panel finds it by the PID it saved (`~/.cache/splatsim/tools/<script>.pid`) or by its port, and only if its command line is that tool's script. If one is already running, Start shows its link instead of starting another, and the status warns when it runs an older version (started before the script last changed, or from an old path): Stop and Start to update it. Each panel has its own browser tab title: *xArm5 sim*, *xArm5 real*, *Recordings review*, *Training queue*. Under WSL, *USB (WSL)* shows whether the GELLO (CH343) and the RealSense cameras are attached and attaches them with `usbipd attach --wsl` (what the Windows `.bat` did); a device that is not shared yet needs `usbipd bind --busid <id>` once from an admin terminal. On native Linux the section is hidden.

*Cameras* window: one checkbox per camera (`base_rgb` and `wrist_rgb` on by default), refreshed about twice per second. While a client (e.g. a running policy) is requesting observations, the window reuses those images; otherwise each active camera costs one render.

If `configs/apple_grid.yaml` has positions, the tomato starts at the first one.

**Cameras and arrangements.** `configs/camera_poses.yaml` defines the fixed base cameras (`base_rgb` in the center, `base_left_rgb` and `base_right_rgb` to the sides) and the camera arrangements, which are the subsets used to train and evaluate:

| Arrangement | Cameras |
|---|---|
| `1cam` | `base_rgb` |
| `2cam` | `base_rgb`, `wrist_rgb` |
| `3cam` | `base_left_rgb`, `base_right_rgb`, `wrist_rgb` |

Record with all cameras (the default) so every arrangement is trained on the same demonstrations; then pick the arrangement with `arrangement:` in the training config. Adjust the poses in the panel (*Scene* tab, one tab per base camera, or `--gui pybullet` sliders) and press Save Camera Poses, which rewrites the poses and keeps the arrangements; edit the arrangements by hand. In the *Cameras* window, the Arrangement list turns on the previews of an arrangement.

## Control modes

The policy and GELLO always send joint positions; `--control_mode` only changes how the low-level loop (30 Hz) follows them. The same law, in `splatsim/robots/joint_controller.py`, runs in the simulator and in the real xArm5 driver (`--robot xarm5`), so both behave alike:

| Mode | Real xArm | Behavior |
|---|---|---|
| `position` | mode 1, `set_servo_angle_j` | Step toward the latest target, at most `max_delta` per tick (0.05 rad on the real arm, `SIM_MAX_DELTA` = 0.15 rad in sim). Reaches each target and waits for the next one (stop-and-go). |
| `interp` | mode 1, `set_servo_angle_j` | Minimum-jerk interpolation from the previous command to the new target over one command period. Continuous motion, one period of delay. |
| `velocity` | mode 4, `vc_set_joint_velocity` | `v = feedforward + kp·error`, with velocity and acceleration limits. The feedforward is the velocity implied by consecutive targets, so the arm keeps moving between them. Each command carries a `duration` watchdog: if the control thread stalls, the arm stops. |

Start the real robot with the same `--hz` the client uses (e.g. `--hz 10` for the policy), since `interp` and `velocity` use it as the expected time between targets. Gains (`kp`, `v_max`, `a_max`, ...) are in `ControllerGains`. Each observation includes `control_mode`. Try `velocity` on the real arm with low `v_max` first and the emergency stop at hand.

## Real xArm5 station

The real arm runs behind the same ZMQ protocol, recorder and control panel as the simulator (`splatsim/robots/station/`), so `run_env_sim.py` (GELLO or the policy), `run_policy_trials.py` and the panel work against both. Settings are in `configs/xarm5_real.yaml`: IP, `urdf` (shown in the panel's 3D view; `null` = the one of `--robot_name` in `objects.yaml`), `home_joints` (the pose **Reset Robot** moves to, slowly; `null` = Reset Robot does nothing), `reset_speed`, the cameras and the recordings folder.
```bash
python scripts/launch_camera_nodes.py --config configs/xarm5_real.yaml   # one ZMQ node per RealSense
python scripts/launch_nodes.py --robot xarm5 --hz 10 [--control_mode interp] [--gui none]
```
- Cameras: each entry of `cameras` maps the name the policy sees (`base_rgb`, `wrist_rgb`, as in the sim) to a RealSense serial and a port. With `serial: null` the nodes take the detected cameras in order, which is not stable across reboots; set the serials (`launch_camera_nodes.py` prints them) once the cameras are mounted. Images are 640×480 RGB uint8, the sim's size.
- The panel (http://localhost:8080) has the *Run* tab: Reset Robot, control mode, Policy (Run / Stop), Recording and the camera views. There is no Scene tab: the tomato is placed by hand.
- Recording (`r`/`s` + Enter or the panel) saves one frame per command with the camera images, in `recordings`; frames carry the server clock in `time` (there is no simulated time, so the step is whatever the client loop achieves).
- If a camera node is not running, observations fail with a message naming its port, and the server keeps serving.
- **Trials on the real arm** use the same Trials tab as in the sim (*Run Trials* or *Record one trial here*). Since there is no tomato position, `run_policy_trials.py` asks the operator through an *Operator* box in the Trials tab: before each trial, after Reset Robot, "place the tomato at grid position #k" (**Start** / **Skip** / **Stop trials**; with *Record one trial here*, wherever you want it), and after it "result?" (**Success** / **Fail** / **Discard**). The answer goes to the `manual_success` column of `trials.csv` (Discard writes no row, the recording stays), the trial is paced at the server's `--hz` on the wall clock, and `compare_trials.py` counts the operator's mark as the success of those trials. The grid positions are in sim world coordinates: mark where each one falls on the real plant before running trials.
- `--robot_ip` overrides the IP in the file. Test new settings with low speeds and the emergency stop at hand.

## hand_held_XL330 gripper

The hand-held pruner replaces the xArm gripper. Its Dynamixel XL330 is driven from the PC by USB through an OpenRB-150, not through the arm's controller. The command keeps the same meaning in the sim and on the real arm: **0 = open, 1 = closed**.

### Real gripper

1. **Firmware:** upload *File → Examples → OpenRB-150 → usb_to_dynamixel* to the board. It only passes bytes between USB and the servo, and the PC talks to it with the DynamixelSDK.
2. **Power:** over USB the board's fuse limits current to 500 mA, which is not enough to cut. Feed the board's terminal with a **5 V** supply and set the power jumper to match. Do not use 12 V: the XL330's voltage limit is 7 V.
3. **Calibrate and test**, first without the blade:
   ```bash
   python scripts/xarm5/robot/xl330_gripper.py status
   python scripts/xarm5/robot/xl330_gripper.py calibrate   # by hand: open, then closed; saved in configs/xarm5_real.yaml
   python scripts/xarm5/robot/xl330_gripper.py move 0.5
   ```
4. **Run** the station as usual. `gripper.type: xl330` in `configs/xarm5_real.yaml` selects this gripper (`xarm` selects the old one). GELLO, the policy and the recorder need no changes, and the panel gets a *Gripper* folder with its state, Open, Close, Torque off and Recover.

Behavior:
- Starting the server does not move the servo: it holds where it is until the first command.
- Serial traffic runs in its own thread, so a slow or unplugged servo does not delay the arm's 30 Hz loop. If the gripper fails, the arm keeps working and the panel shows why.
- If the servo pushes without advancing for `stall_seconds`, it stops pushing until the command changes by more than 10 %.
- After a servo error or a lost USB connection, commands are ignored until **Recover**, so the blade does not move by itself when the connection returns.
- While the arm is stopped, the gripper holds and ignores commands, and it does not resume the earlier command after Enable arm. **The arm's emergency stop does not cut the servo's power**: the software only notices through the arm's state. Give the servo its own power switch.

Check these on the station:
- `/dev/ttyACM0` is in `PORT_CONFIG_MAP`, and the OpenRB-150 may also get that name. The gripper finds its board by USB identity and the panel hides that port from the GELLO list, but the GELLO may then appear as `ttyACM1`. Add the GELLO's `/dev/serial/by-id/...` path to `PORT_CONFIG_MAP`.
- Under WSL, *Tools → USB* looks for "OpenRB" in `usbipd list`. If Windows shows the board with another name, attach it by hand.
- Set the tool's mass and center of gravity in uFactory Studio: they are not those of the old gripper.

### Simulator

```bash
python scripts/xarm5/robot/build_hand_held_urdf.py                 # xarm5_hand_held.urdf, next to xarm5.urdf
python scripts/xarm5/scene/hand_held_splat.py --scene xarm5_lite_plant_v3   # adds xarm5_lite_plant_v3_hand_held
python scripts/launch_nodes.py --robot sim_xarm5 --robot_name xarm5_lite_plant_v3_hand_held --hz 10
python scripts/xarm5/scene/estimate_grasp_point.py                 # the grasp point becomes the middle of the blade edge
```
Edit `urdf_path` in `configs/object_configs/objects.yaml` or pass `--urdf` if your URDF is elsewhere. For the real station's 3D view, set `urdf` in `configs/xarm5_real.yaml` to the new file.

- **URDF:** removes `xarm_gripper_base_link` and everything below it, and attaches the tool at the same place. `wrist_camera_link` keeps its pose, so the wrist camera is unchanged; the `mount_xarm5` disc bolts directly to the bottom plate, and the tool has no GoPro. The default orientation puts the assembly's +z (the top cover's side) towards the link's +x; if your mount differs, use `--roll-deg`.
- **Wrist camera and stand:** the D435i is bolted to the Camera Stand_1300, a 3 mm plate between the flange and `mount_xarm5`, so the tool sits 3 mm past the flange. The URDF draws the stand and Intel's D435i housing as visuals of `wrist_camera_link`; the link's pose is unchanged and no links are added. The meshes are in `splatsim/robot_definitions/meshes/wrist_camera/` (`scripts/xarm5/robot/build_d435i_mesh.py` makes the D435i ones from `d435.dae` in realsense-ros, Apache-2.0). The panel draws the same D435i at each base camera, on its desk tripod (`splatsim/utils/scene/camera_tripod.py`, approximate sizes, kept vertical under the camera and standing on z = 0). The sim frame is about 3 cm from where the real RGB lens sits: see [the wrist camera experiment](experiments/wrist_camera_frame.md).
- **Actuated joint:** `gripper_drive_joint` is the XL330 horn. Its travel is `HAND_HELD_TRAVEL_RAD` in `splatsim/robots/station/urdf_view.py` (107.6°, RoboHarvest's value); set it to the travel printed by `calibrate`.
- **Pruner:** it is traced from photos on a 7 mm grid (about ±1-2 mm), not from the CAD. The fixed body is the steel handle with the anvil, and the moving body is the toothed jaw with its black plate. `hand_held_jaw_joint` turns the jaw about the pivot, in proportion to the horn: `JAW_TRAVEL_RAD` in `splatsim/utils/scene/hand_held.py` (35.3°) is measured between the open and closed photos, but the real rod is not simulated. `--moving-part` adds another mesh to the horn.
- **Splat:** `hand_held_splat.py` needs no new scan. It removes the old gripper's Gaussians, adds flat-colored ones sampled on the CAD meshes, remaps the per-link labels and writes a new scene; the original is untouched. It looks like CAD, not like a photo. For a policy meant for the real robot, prefer a new scan ([Adding a new robot](../README.md#adding-a-new-robot)) with the same URDF and `gripper: hand_held_xl330`; if the jaw was not open in the scan, also set `splat_gripper_value` (fraction of the travel).
- **Mirrored recordings:** the tool is not symmetric across its axis (the blade edge is about 10 mm off it), so `mirror_recordings.py` produces motions the real tool would not make with the same grasp.

`python -m unittest tests/test_hand_held_xl330.py` tests the driver, the URDF and the splat merge without hardware, PyBullet or GPU. `scripts/xarm5/robot/export_hand_held_meshes.py` regenerates the meshes when the CAD changes.

### Tomato peduncle

A placeholder until there is a scan of a tomato with its peduncle: a green cylinder of Gaussians on top of the tomato, to test approaching the peduncle and cutting it. This scene mounts the tool with the blue top cover down, 180° from `xarm5_lite_plant_v3_hand_held`.

```bash
python scripts/xarm5/robot/build_hand_held_urdf.py --dst ~/data/xarm5_lite_urdf/ufactory_xarm5_urdf/xarm5_hand_held_down.urdf
python scripts/xarm5/scene/hand_held_splat.py --new-scene xarm5_lite_plant_v3_hand_held_down --urdf ~/data/xarm5_lite_urdf/ufactory_xarm5_urdf/xarm5_hand_held_down.urdf
python scripts/xarm5/scene/add_peduncle.py --scene xarm5_lite_plant_v3_hand_held_down [--length 0.05] [--radius 0.0025]
python scripts/xarm5/recordings/plan_trajectories.py --episodes 6 --out ~/data/bc_data/planned_cut --robot_name xarm5_lite_plant_v3_hand_held_down --target peduncle
python scripts/xarm5/recordings/render_recordings.py ~/data/bc_data/planned_cut --fps 10 --robot_name xarm5_lite_plant_v3_hand_held_down
```

`xarm5_lite_plant_v3_hand_held_v4_down` is the same scene with the v4 tool, to compare with `_hand_held_down`:

- **v4 changes:** the XL330 is 9.30 mm closer to the arm, so the horn axis is at (12.7, 4.565) mm. The pruner has measured dimensions and sits 7.10 mm higher, on two columns of the bottom plate. An HN05 adapter on the horn drives a 62.72 mm rod to a pin on the pruner's moving plate, which forms a four-bar linkage.
- **Linkage:** `hand_held_rod_joint` hangs from the horn. In the sim only the horn has a motor; after every physics step, the jaw and rod are set from the horn angle (`splatsim/utils/scene/hand_held_linkage.py`). The horn turns 85.9° from open to closed, and the jaw closes faster at the start: at half the horn travel it is 61 % closed.
- **Meshes:** `splatsim/robot_definitions/meshes/hand_held_xl330_v4/` is built from the CAD package by `scripts/xarm5/robot/import_hand_held_v4.py`. Its `manifest.json` holds the geometry that changed and the linkage parameters. The package has no new XL330, horn or screw meshes, so it uses the v3 ones moved by 9.30 mm; the mount and top cover are the v3 ones.
- **Unconfirmed in the CAD:** where the pruner pin goes, the width of `anvil_lip`, the 6 × 3 mm rod, and the sign between the horn angle and the Dynamixel position.
- **Not covered yet:** the real station's 3D view (`xarm5_urdf_joints` in `urdf_view.py`) still moves the jaw in proportion to the horn.

```bash
python scripts/xarm5/robot/import_hand_held_v4.py ~/Downloads/paquete_v4
python scripts/xarm5/robot/build_hand_held_urdf.py --mesh-dir splatsim/robot_definitions/meshes/hand_held_xl330_v4 --dst ~/data/xarm5_lite_urdf/ufactory_xarm5_urdf/xarm5_hand_held_v4_down.urdf
python scripts/xarm5/scene/hand_held_splat.py --new-scene xarm5_lite_plant_v3_hand_held_v4_down --urdf '~/data/xarm5_lite_urdf/ufactory_xarm5_urdf/xarm5_hand_held_v4_down.urdf' --mesh-dir splatsim/robot_definitions/meshes/hand_held_xl330_v4
python scripts/xarm5/scene/add_peduncle.py --scene xarm5_lite_plant_v3_hand_held_v4_down
```

`xarm5_lite_plant_v3_hand_held_down_cam_down` is the same scene with the camera stand turned 180° on the flange, so the D435i sits below the tool (on the blue cover's side). The camera is remounted turned 180° on the stand, so its image stays upright; the tool now shows at the top of the wrist image instead of the bottom. It shares the splat of `_hand_held_down` (the camera is not in the splat):

```bash
python scripts/xarm5/robot/build_hand_held_urdf.py --camera-down --dst ~/data/xarm5_lite_urdf/ufactory_xarm5_urdf/xarm5_hand_held_down_cam_down.urdf
cp data/labels_path/xarm5_lite_plant_v3_hand_held_down_labels.npy data/labels_path/xarm5_lite_plant_v3_hand_held_down_cam_down_labels.npy
```

`add_peduncle.py` writes a new splat next to the original tomato and adds `plastic_apple_peduncle` to `objects.yaml`, with the `bottom`, `top` and `cut` points of the stem in the tomato's frame. The scene's `object_overrides` makes it use that tomato under its usual name, so other scenes are unchanged. For a real scan, change `ply_path`, `aabb` and those points.

With `--target peduncle` the planner puts the middle of the blade edge on the `cut` point, arrives open, closes at the start of the hold, and then backs away still closed. Episodes that don't end with the tomato held are discarded, and `meta.json` records `peduncle_cut` and `peduncle_held`. Frames record `peduncle_error` (m, blade to `cut` point), `peduncle_cut` and `peduncle_held`, and the panel's *Tomato* folder shows them.

The pruner is cut-and-hold. A cut happens when the jaw finishes closing (gripper at 0.8) with the stem crossing the blade plane, within 15 mm of the middle of the edge and at most 45° from the pivot axis. Arriving already closed doesn't cut.

With `cut_range_mm` in the peduncle entry of `objects.yaml` (`[17, 67]` for `plastic_apple_peduncle`, the whole edge from heel to tip; it was `[17, 42]`, mid-edge to pivot, while the real pruner could not cut near the tip), the cut uses the measured pruner instead (`real_cut_check` in `splatsim/utils/scene/peduncle.py`, geometry in `hand_held.py`: `REAL_PIVOT_MM`, `BLADE_HEEL/MID/TIP`). When the jaw reaches 0.8, the stem must cross the blade plane at most 45° from the pivot axis, 17–67 mm from the real pivot, and between the anvil and the blade, which is then 7.6° open in the real two-stage mechanism. The stem's radius gives some margin. `peduncle_error` is then measured from the middle of that range (42 mm), 3.8° towards the open side. `plan_perception_episodes.py --target peduncle` aims each episode at a random point of the real edge, `--cut-radius-mm 38 46` mm from the pivot by default (C400-R used `26 34`, for the 17–42 mm range), and records it as `cut_radius_mm` in `meta.json`. `plan_trajectories.py` aims at the middle of the CAD blade (about 44 mm from the real pivot). Without `cut_range_mm`, the old rule applies.

The tomato then moves rigidly with the pruner until the gripper opens below 0.6, when it falls. Placing it again restores it.

**Limits:**

- The stem has no collisions and nothing pushes it. It stays whole and moves with the tomato, so no stub stays on the plant.
- While held, the tomato is fixed to the blade: it doesn't swing or slip, and it doesn't collide.
- The 15 mm, 45° and the 0.8 and 0.6 gripper values are chosen, not measured on the real pruner.
- The stem is straight and vertical, and the tomato doesn't turn. With `joint5` at 0, the tool's pitch is the angle between the stem and the pivot axis, which is why the planner keeps it between -25° and 0°.
- `run_policy_trials.py` still measures against the grasp point, not the cut point.

### Splat of a single real object

As in the original SplatSim, the splat is trained with the background and the object is cropped afterwards. With the background in the photos, the background's gaussians form where the background really is (boxes, table), not next to the object. With `--carve`, the crop uses one mask of the object per photo instead of a box:

```bash
# all steps: photos or video → COLMAP → masks → train → carve
python scripts/xarm5/scene/splat_from_video.py ~/Videos/tomate.mp4 --out ~/data/Colmaps/tomate --fps 2 --sharp-window 5 --carve
# or after convert.py, which leaves images/ and sparse/0
python scripts/xarm5/scene/splat_from_video.py ~/data/Colmaps/tomate --out ~/data/Colmaps/tomate --carve --steps mask train carve
```

With `--sharp-window N`, the `frames` step extracts N times more photos (`--fps` × N) and keeps the sharpest of each N consecutive ones (`splatsim/utils/scene/sharpness.py`). Sharpness is the variance of the Laplacian of the grayscale photo, measured at 1280 px wide. It also depends on content, since a close-up of a smooth tomato scores low even in focus, so photos are compared only with their neighbors, which show almost the same thing. `<out>/sharpness.csv` lists every extracted photo, its sharpness and whether it was kept. The log warns about groups whose sharpest photo is still under 0.3 × the median of the kept ones. In the tomato video (66 s, `--fps 2 --sharp-window 5`), the median sharpness of the kept photos is 284, against 121 for one fixed photo out of every 5, and photos under that threshold drop from 54 to 28 of ~132. Without it, 13 of the 16 photos COLMAP couldn't place were blurred.

The `mask` step (`splatsim/utils/scene/object_masks.py`) makes one mask per photo of `images/` with rembg in `masks/<photo>.png` (255 = object). `--mask-model` is `birefnet-general` by default. It keeps the peduncle and the branch, and takes about 3.4 s per photo on the RTX 5080. `isnet-general-use` takes about 0.1 s, but it cut off the peduncle, sometimes lost the tomato and let a box through. The log gives the median fraction of each photo covered by the object and warns about photos with an empty mask. Check `masks/`, fix the masks you need by hand, and rerun with `--reuse-masks`: masks already in `masks/` are kept and only missing ones are computed.

The `carve` step (`splatsim/utils/scene/carve.py`) projects each gaussian into every COLMAP camera (`sparse/0`, undistorted PINHOLE, the same frame as the splat). It deletes the gaussians that fall outside the mask, grown by `--carve-dilate-px` (10), in more than `--carve-max-outside` (20 %) of the photos where they are in frame, and those in frame in fewer than `--carve-min-views` (3) photos. A point of the object falls inside its silhouette in every photo, and a background point falls outside in almost all of them. The vote tolerates masks that cut the peduncle in a few photos. It writes `point_cloud_carved.ply` next to the splat in a few seconds.

**The object must not move.** Carving, and the splat itself, assume the object stays still while the camera moves. In the first tomato video the tomato hung from a string and swung. COLMAP places the cameras with the static background, so the tomato's center, triangulated from the masks, reprojects a median of 1.25 tomato radii from where it is seen, 0.5–2.1 depending on the part of the video. The tomato came out smeared and the carve deleted everything. Fix the object rigidly (e.g. the stem in a clamp) before recording.

Training on photos composited on white (`train.py -w`) doesn't work. A white opaque gaussian and empty space give the same pixel, so nothing removes them. COLMAP's initial points, mostly on the background, turned into a white shell around the tomato: 51 % of the gaussians. With RGBA photos, `train.py` multiplies the render by the alpha, so the background isn't even in the loss.

rembg is installed in the `fork-splatsim` env without its `opencv-python-headless` dependency, because it would overwrite `opencv-python`'s `cv2`. It uses `onnxruntime-gpu==1.23.2`, the CUDA 12 build that matches torch's libraries: 1.32 asks for CUDA 13 and falls back to the CPU. The first mask takes about a minute while CUDA compiles. The render image for pods doesn't have rembg, so the cloud *Scene* job doesn't have `--carve`.

To use a real tomato in the simulation, `real_tomato_object.py` adds it to `objects.yaml` in the same frame as `plastic_apple`. That frame has its origin at the bottom of the fruit, z along the peduncle, and units in meters:

```bash
python scripts/xarm5/scene/real_tomato_object.py ~/data/Colmaps/tomate_tab --name tomato_real_tab \
    --scene xarm5_lite_plant_v3_hand_held_down_cam_down_tilt
```

The frame is computed in `splatsim/utils/scene/real_object.py`:

- **Fruit:** a sphere is fitted to the red gaussians.
- **Object:** the connected component that holds the fruit. This also drops the loose gaussians the carve leaves.
- **z axis:** from the fruit's center to the centroid of the non-red gaussians 1–2 radii away. x points where the branch leans; `--yaw` turns it about z.
- **Scale:** the fruit's width becomes `--diameter`. COLMAP has no scale, so the default is the synthetic tomato's 7.28 cm, which matches the collision mesh in PyBullet.
- **Peduncle:** `bottom` is the top of the fruit and `top` is where the stem leaves the axis by more than 4 mm. `cut` is halfway along the part that is visible, because the sepals, curled upward, hide the first 2 cm of the stem. `cut_range_mm` is copied from `plastic_apple_peduncle`.

The script writes the object's `.ply` to `~/data/output/<name>/` and, next to it, `<name>.png` with two views of the peduncle it found. Check that image. With `--scene`, it also adds `<scene>_<name>`, a copy of that scene that swaps the tomato through `object_overrides`. That scene needs its own `data/labels_path/<scene>_labels.npy`, a copy of the base scene's.

For `tomate_tab` (232 photos), 11 249 gaussians are kept and the stem runs straight 3.4 cm above the fruit. The planner cuts it in both episodes of `plan_trajectories.py --target peduncle`.

To see the real tomato in the PyBullet window and in the panel's 3D view, rather than the synthetic apple and a red sphere, give it a URDF made from its splat:

```bash
python scripts/xarm5/scene/splat_object_urdf.py tomato_real_tab
```

The script works in the object's frame, using its `transformation`, and keeps the gaussians inside its `aabb`:

1. It adds up their opacities on a 1.5 mm voxel grid, smooths the result and thresholds it.
2. It fills the inside (the fruit's splat is a shell), keeps the largest piece and extracts the surface with marching cubes.
3. It colors each vertex from the nearest gaussians.

PyBullet ignores vertex colors in an `.obj`, so each face gets a flat color from a 64×64 palette texture. Mass, friction and the collision mesh come from `--template` (`plastic_apple` by default), so the physics is unchanged: `real_tomato_object.py` already scaled the tomato to that collision mesh.

The output goes to `~/data/output/<name>/urdf/`: `model.urdf`, `visual.obj` with its `.mtl` and palette, `collision.obj`, `visual_colors.ply` (the mesh the panel shows) and `preview.png` (three PyBullet views; check it). The script also adds `urdf_path` to the object in `objects.yaml`. The sim loads that URDF instead of the one from `urdf_models`, including through a scene's `object_overrides`. The splat renders don't use the mesh.

`--threshold` (default 0.015) sets how much of the splat becomes surface: lower closes holes and thickens the stem, higher thins the mesh. For `tomato_real_tab` the mesh has 20 000 faces and measures 11.7 × 7.5 × 19.1 cm with the branch. The fruit's median radius is 32.7 mm, against 33.2 mm for its red gaussians. The stem comes out about twice as thick as the real one (12 mm across just above the fruit, against 5.8 mm), so the panel draws the mesh semitransparent (`SPLAT_MESH_OPACITY` in `panel.py`, 0.45), to keep the stem cylinder and its cut point visible.

## Replay recordings in each control mode

To compare `position`, `interp` and `velocity` on the same motion (e.g. on the real arm), record one GELLO demonstration and replay it in each mode:
```bash
python scripts/xarm5/recordings/replay_recordings.py ~/data/bc_data/<folder> --episodes 0 2 [--modes position velocity] [--hz 10]
```
or from the panel's *Replay* folder (Run tab): *Source* (a recording folder), *Episodes* (`0,2,5-7`, empty = all), one checkbox per mode, *Record replays* and *Ask before each*, then **Replay**; Stop is shared with the policy and GELLO. For each episode and each mode it switches the server's control mode, runs Reset Robot and checks that the arm is at the saved reset pose (`reset_joint_command`: the sim's start pose, or `home_joints` in `configs/xarm5_real.yaml` on the real arm; within `--start_tolerance`, 0.03 rad, or that replay is skipped), moves slowly to the episode's first pose (`--approach_speed`, 0.3 rad/s), and sends the trajectory at the server's Control Hz, resampled from the recorded times. So every replay starts from the same place, whatever ran before it. Without a reset pose (`home_joints: null`) it refuses to start. Afterwards the server goes back to its previous mode.
- Before starting it checks each episode for self-collisions with the robot's URDF (`splatsim/utils/geometry/self_collision.py`, `--robot_name`): the trajectory and the approach from the reset pose, every 50 ms. An episode where two arm links touch is skipped and the pair is printed (`--no-collision-check` to skip the check). Pairs of neighbouring links, which touch at the joint, and the gripper's own links are ignored. It caught the `gello_test_viser` episode that self-collided on the real arm (links 1 and 3 overlap by 26 mm), and none of the `gello_3plants` demos (whose closest links stay 17 mm apart).
- `--order rotate` (default) rotates the order of the modes from one episode to the next (position → interp → velocity, then interp → velocity → position, ...), so each mode goes first, second and last equally often and drift over the session (the arm warming up, the operator) doesn't favour one; `--order fixed` keeps `--modes`' order. With a multiple of 3 episodes it is balanced exactly.
- What is replayed is what the client commanded while recording (`joint_command`, saved in each frame since this feature). Older recordings only have the position the arm reached (`joint_positions`), which is replayed instead; the summary marks it with `commanded = False`.
- On the real arm the *Operator* box (Policy folder) asks before each replay (**Start** / **Skip** / **Stop replays**), to put the tomato back and have the emergency stop at hand. In the sim it does not ask, unless *Ask before each* is ticked.
- If the first pose is more than `--max_approach` (1 rad) from where the arm is after the reset, that replay is skipped instead of moving there: Reset Robot is missing, or the recording is from another robot. Sim recordings can have a joint 5 a full turn (2π) away from the real arm.
- Output in `<folder>_replay/<date>/`: one folder per mode with the replays as normal episodes (open them in the reviewer; `meta.json` names the source episode), and `summary.csv` with the tracking error of the 5 arm joints against the source trajectory: RMS, maximum and final error (rad, worst joint at each instant), and `lag_s`, the delay that best aligns them, plus `order` (1 = the mode ran first in its episode), `run`, `start_err` (distance to the reset pose at the start) and `min_link_dist` (closest two arm links get along the trajectory). The panel shows the last results.

Compare the modes with statistics:
```bash
python scripts/xarm5/recordings/compare_replays.py ~/data/bc_data/<folder>_replay [--exclude 001] [--metric rms_err max_err lag_s] [--out <dir>]
```
It joins every `summary.csv` of the folder (or the files given) and, since each trajectory is replayed in every mode, compares them paired: per metric, only trajectories with all modes, a Friedman test across modes and an exact Wilcoxon signed-rank test per pair with Holm's correction. Errors are compared on a log scale (relative change, so 10 % less counts the same on a slow and a fast trajectory); the lag in seconds. Each pair also gets its effect size (paired Cohen's d) and how many trajectories would detect it with 80 % power, a rough estimate with few trajectories, for planning the next session. With 3 modes no pair can be significant below 7 trajectories, even if one mode wins in all. It warns about replays whose lag hit the search limit (0.5 s: the arm did not follow, e.g. a collision; leave them out with `--exclude`), shows the RMS error by position in the sequence (order effect), and notes when trajectories with and without `joint_command` are mixed. With `--out`, it writes `summary.md` and `per_episode.csv`.

## Teleoperate and record with GELLO

Rendering one observation takes ~0.25 s (mostly deforming the robot splat to the current pose), so a loop that renders every step can't follow a hand in real time, and recording a frame per rendered step gives an irregular, mislabeled time step. With `--sim_clock realtime` teleoperation and rendering are decoupled:
```bash
python scripts/launch_nodes.py --robot sim_xarm5 --robot_name xarm5_lite_plant_v3 --sim_clock realtime
python scripts/run_env_sim.py --agent gello --gello_port /dev/ttyACM0 --start_joints -3.1415 0.4712 -1.8151 0.4188 1.5708 0
```
- The client sends commands at `--hz` (30) without asking for observations; the server's physics follows the clock and the arm follows the leader smoothly (in sim the joint step limit is `SIM_MAX_DELTA`, 0.15 rad per 30 Hz tick, looser than the real arm's 0.05).
- `wrist_rgb` and `base_rgb` (only `base_rgb` with `--no_wrist_camera`) keep showing what the policy will see: a server thread renders them continuously, outside the physics lock, at whatever rate rendering allows (~3-4 Hz), and the client shows them in its windows. The status line shows the loop and camera rates.
- Recording (`r`/`s` + Enter in the server, or the panel) saves **state only**, one frame per command (~30 Hz), with `sim_time` and every PyBullet joint position (`sim_joint_positions`), up to `TELEOP_MAX_RECORD_SECONDS` (120 s).

Then render the images at a fixed rate:
```bash
python scripts/xarm5/recordings/render_recordings.py ~/data/bc_data/<folder> --fps 10 [--arrangement 2cam | --cameras ...]   # → <folder>_10hz
```
`--workers N` renders N episodes at a time in separate processes, each with the scene loaded on the GPU. Rendering is limited by the CPU (reading the `.pkl` files, physics, PNG compression) and leaves the GPU at ~25 %, but each process takes ~8 GB of GPU memory (measured with `xarm5_lite_plant_v3` and 2 cameras): on a 16 GB GPU only one fits, and two run slower than one because the memory spills over (to RAM, under WSL). It only helps on a GPU with memory for N scenes. The same option exists in `mirror_recordings.py`.

Each episode is resampled by `sim_time` to exactly `1/fps` (joints interpolated to each instant, state recomputed from that pose, gripper command from the nearest frame) and rendered in the same format as below, so the reviewer and the converter work unchanged. Convert it with the same `--fps`, and run the policy with `--sim_clock fixed --hz <fps>`: the dataset step and the policy step are then the same simulated time. The same recordings can be rendered again with other cameras or rates. Review and label the rendered folder (stop labels are per frame); `selection.yaml` is copied over. The output folder gets a `render_info.yaml` (source folder, fps, cameras); when the reviewer opens it, *Show source recording* overlays the original teleoperation trail (orange, ~30 Hz samples) on the resampled frames (blue dots), and the *Resampling* folder shows the source and resampled rates and how far the resampled poses are from the original path, plus a figure of x/y/z and gripper over time.

`render_recordings.py` replaces `--agent replay_trajectory_and_save` for these recordings. That agent replays the joints as commands through the server, so the rendered pose is wherever the controller got to in each step (and the step is the server's `--hz`), and it writes the images into the source episode. `render_recordings.py` restores the exact recorded pose (all joints, gripper included), resamples to an exact rate, writes to a separate folder and needs no running server.

## Record demonstrations

With `--sim_clock fixed` (the default), a server running and a client sending commands (e.g. a policy), type in the **server** terminal:

- `r` + Enter: start recording
- `s` + Enter: stop recording (it also stops automatically after `MAX_RECORD_SECONDS` of simulated time, 2 s by default)

One frame is saved per command received, in `traj_folder`:

```
<traj_folder>/000/00001.pkl, 00002.pkl, ...        # observations: joints, ee state, object poses, sim_time
<traj_folder>/000/image_1/base_rgb_00001.png, ...  # one image per camera and frame
```

Check that recordings have a constant time step:
```bash
python scripts/xarm5/recordings/check_recording_timing.py [traj_folder]
```

Review recordings before converting them:
```bash
python scripts/xarm5/recordings/review_recordings.py   # http://localhost:8081, folders of ~/data/bc_data (--root, --port)
```
It shows the end-effector trail of the selected episode with a color gradient from start (violet) to end (yellow), the tomato, the other trails of the folder (gray = kept, red = discarded), frame-by-frame playback with the recorded camera images, and the frames, duration and end-effector–tomato distance of each episode. Tick **Discard episode** to exclude it: the selection is saved in `<folder>/selection.yaml` and the converter skips those episodes (`--ignore_selection` to include them). *View → Show robot (URDF)* shows the robot at the playback frame, from the recorded `joint_positions` (the URDF of `--robot_name` in `objects.yaml`, default `xarm5_lite_plant_v3`, or `--urdf <file>`; needs `yourdfpy`), in a single translucent color so the trail stays visible; *Robot opacity* sets how much. To remove episodes for good, **Delete → This episode** or **All discarded** (the ones marked in this folder) asks for confirmation and then deletes their folders, with the images, from disk; their discard mark and stop label go too. It can't be undone, and the numbering keeps the gaps (new recordings continue after the highest number). The first time a folder is opened its trails are read in the background (the `.pkl` files include the images, ~1-2 s per episode); after that they come from a cache in `~/.cache/splatsim/trails/`.

**Stop labels for the visual classifier.** The classifier decides when the arm is in grasp position, so the policy can stop. In the reviewer's *Stop labels* folder each episode gets a frame `valid_from`: from there to the end the arm is in position (positive), frames before it are negatives, and the few frames right before it are left out as ambiguous. For sim recordings it is proposed automatically from the grasp error (see [Grasp point](#grasp-point-and-success)): **Accept auto**, **Valid from this frame** (at the playback frame), **No valid frames**, **Exclude** or **Reset**. Real recordings have no tomato position and are labeled by hand. The plot shows the grasp error over the episode, *Trail color → stop label* paints the trail by label (green in position, blue not yet, gray unused), and *Show → stop: unlabeled* walks through the episodes still to review. Labels are saved in `<folder>/stop_labels.yaml` (`splatsim/utils/data/stop_labels.py`).

The reviewer's *LeRobot dataset* folder does the next steps for the open folder: for state-only recordings, **Render** runs `render_recordings.py` (fps and camera arrangement) and opens the rendered folder; for recordings with images, **Convert** runs the converter below with the output folder (`~/lerobot/splatsim_test_data` by default), fps (the rendered rate when known), cameras, a name suffix, whether to include discarded episodes and whether to push to the Hub (off by default), with a progress bar, and then runs `build_registry.py` so the dataset shows in the robot panel after *Reload Registry*.

Or from a terminal: convert recordings to a LeRobot dataset (it detects the image numbering of each episode, both the current per-frame one and the interleaved one of older recordings; by default it pushes the dataset to the Hugging Face Hub at the end):
```bash
python splatsim/utils/data/lerobot_conversion.py --input_dir <traj_folder> --output_dir <dataset_dir> --fps 10 [--cameras base_rgb base_left_rgb base_right_rgb wrist_rgb] [--no_push]
```
`--input_dir` takes several folders to merge them into one dataset; `--no_push` keeps the dataset local instead of pushing it to the Hugging Face Hub.

**Synthetic demonstrations with a planner.** To get more demonstrations than teleoperation gives, generate them:
```bash
python scripts/xarm5/recordings/plan_trajectories.py --episodes 100 [--out ~/data/bc_data/planned] [--seed 0] [--positions random|grid] [--perturb 0.1]
```
Each episode puts the tomato at a random position (the range saved in `configs/apple_grid.yaml`, hemisphere or box, at most `--max-azimuth` 30° from the robot's front and at least `--exclude-grid` 5 cm from the grid positions, which stay for the trials) or cycles through the grid (`--positions grid`), and plans the motion the way the `gello_3plants` demos end: the tool axis points at the tomato in the arm's plane (joint5 ≈ 0) with a random downward tilt (`--pitch-deg`, -50° to -5°; the demos' median is -20°), and the tomato ends at the grasp point (`configs/grasp_point.yaml`). Phases: a start pause, a minimum-jerk move in joint space to a pose a few cm back along the tool axis (`--pregrasp`), a straight approach to the grasp (inverse kinematics every 5 mm), and a hold (`--hold`, 2-5 s, like the demos that spend their second half near the tomato). Speeds, pauses and the pre-grasp distance are drawn per episode; `--perturb` (rad) adds a smooth deviation on the way that is corrected before arriving, so the data shows recoveries. The trajectory runs in the xArm5 server (same physics and joint controller as teleoperation, `--control-hz` 30, no cameras, no GPU; ~1 s per episode) and is recorded state-only, one frame per command, like a GELLO recording with `--sim_clock realtime`, so it is rendered with `render_recordings.py`. An episode whose final grasp error is over `--max-final-error` (3 cm; with the gripper center as grasp point the tomato hits the gripper's base and stops it 1.2–2 cm short) is dropped and another position tried; after `--max-attempts` (30) failed positions it says so and tries again, and it gives up only after `--max-failed-in-row` (3) such rounds. `--episodes` is the number the folder should end with: the episodes it already has count, and only the missing ones are generated, after the folder's highest number, so running it again (or *Retry* in the training queue) completes an interrupted run; each `meta.json` has its plan (tomato, tilt, phases, final error) and `plan_info.yaml` the parameters of each run. In the training queue, *Data → Generate (planner)* queues it as the first step of a chain (generate → render → mirror → convert). The plant has no collision geometry, so planned paths can go through leaves that the real arm would have to avoid.

**Mirrored copy of a dataset.** To balance a dataset whose tomatoes lean to one side, double it with its mirror image:
```bash
python scripts/xarm5/recordings/mirror_recordings.py ~/data/bc_data/gello_3plants [--robot-name xarm5_lite_plant_v3] [--cameras ... | --arrangement ...]   # → gello_3plants_mirrored
```
The output has the original episodes under their own numbers (000-205) followed by their mirrors (the mirror of episode n is n + 206, in general n + the highest source number + 1; `mirror_offset` in `mirror_info.yaml`), all rendered with the same cameras, so the dataset doesn't mix two camera framings; each frame has `mirrored: True/False`. `--no-with-original` writes only the mirrors, under the source numbers. Discarded episodes in the source `selection.yaml` stay discarded, along with their mirrors. It reflects every episode across the robot's xz plane (y → −y): the tomato goes to (x, −y, z) and the arm makes the symmetric motion, which for the xArm5 is exact by flipping the sign of joint1 (base) and joint5 (wrist roll); the end-effector pose (`ee_pos_quat`, `state`, `action`) is recomputed in PyBullet and the cameras are rendered again rather than flipped, since the wrist camera is mounted to one side and the scene isn't symmetric. It works on old recordings (it takes the arm pose from `all_joint_positions`; their `joint_positions` is sometimes the command) and on current ones (`sim_joint_positions`). Frames keep their numbering and aren't resampled; the images are written per frame, only as `.png` (not inside the `.pkl`), with the current camera poses and the gripper. The plant isn't mirrored, so check a few episodes in the reviewer: a mirrored tomato can end up in front of different foliage. Keep each episode and its mirror on the same side of a train/validation split. The output has a `mirror_info.yaml` (source, scene, cameras, mirror offset).

## Leaf occluders

Cut a leaf out of the scene's splat and place it in the images, to create occlusions the plant doesn't have.

**Cut a leaf:**

```bash
python scripts/xarm5/scene/segment_leaf.py [--robot_name xarm5_lite_plant_v3] [--port 8083]
```

Open http://localhost:8083: the scene's splat, seen from `base_rgb`. With *Pick* on, a click on a leaf selects it (in red): the selection grows from the visible surface under the cursor through connected gaussians while the surface stays smooth and the color similar. The sliders redo the last click. If it spills onto another leaf, lower *Max bend* or *Max step*; if it stops short, raise *Link* or *Color tolerance*, or click again on the part that's missing, since clicks add up. *Click does* switches to *Brush add* or *Brush erase* for touching up by hand. *Show only selection* shows the leaf alone. **Save Leaf** writes `~/data/occluders/<scene>/<name>.ply`, an ordinary splat, and `<name>.yaml` with its center, size and transformation to the world. A click on a highlight can select almost nothing, since it has no green to compare with: undo and click a greener spot.

**Place it in the scene:**

```bash
python scripts/launch_nodes.py --robot sim_xarm5 --robot_name xarm5_lite_plant_v3 --occluders configs/occluders.yaml
```

Without `--occluders` no leaf is loaded. With it, the panel's *Scene* tab has an *Occluders* folder: **Add to Scene** adds a saved leaf (the same one several times if you want; leaves saved after the server started need a restart to be listed), a gizmo moves and rotates it, and **Put Between Camera and Tomato** places it on the line from the tomato to the chosen base camera (*Tomato → camera*: 0 = at the tomato, 1 = at the camera). **Save Occluders** writes the file. The file holds each leaf's center position in the world and its rotation (`wxyz`; identity = as in the plant).

**Render with them:** `render_recordings.py <folder> --occluders configs/occluders.yaml` adds the same leaves to every episode and notes them in `render_info.yaml`.

**Limits:**

- Leaves exist only in the images. They have no collisions, so the arm goes through them and the planner ignores them.
- The poses are fixed for the whole render: there is no per-episode randomization yet.
- Policy runs and `run_policy_trials.py` see the leaves of the server they connect to. `mirror_recordings.py` doesn't take the flag, so a mirrored dataset is rendered without leaves.
- The original leaf stays in the plant: placing one adds a copy.
- A leaf that was partly hidden by others during the capture has gaps there, and the tomato shows through them. The side facing away from the capture is less defined, so a leaf rotated a lot looks blurrier.

## Occlusion percentage

How much of the tomato is covered in each camera. The scene is rendered twice, with the tomato painted black and white: the difference is exactly what the tomato contributes to each pixel after alpha blending, so translucent leaves count for what they cover, with no thresholds. Divided by the silhouette of the tomato alone, it gives the visible fraction (`splatsim/utils/render/occlusion.py`). It takes about 0.2 s per camera. Levels: `0-25`, `25-50`, `50-75`, `75-100` and `out_of_view`.

The percentage counts everything in front of the tomato: plant, occluders, the arm, and the gripper in the wrist camera. It is relative to the part of the tomato inside the image: when the frame cuts the tomato, `cut_by_frame` says so, and a sliver can read as 100%.

**In the panel** (*Scene* tab, sim only): **Measure Occlusion** shows it for the server's cameras. With `--occluders`, **Fit to Target** (*Occluders* folder) slides the selected leaf sideways, at the *Tomato → camera* distance, until it covers *Target occlusion* in the chosen camera. It says so if the leaf can't reach it, or if the rest of the scene already covers more. Leaves are irregular, so a larger coverage isn't always closer to the center.

**Over a recording folder:**

```bash
python scripts/xarm5/recordings/measure_occlusion.py ~/data/bc_data/<folder> [--frames 8] [--arrangement 2cam] [--occluders configs/occluders.yaml] [--out <dir>]
```

It works on state-only and old recordings, with the current camera poses (not the ones used when recording), and writes `occlusion.csv` (per episode, frame and camera) and `occlusion_summary.csv` (per episode and camera: `start`, `mean`, `end`, `level`, `start_cut`). `level` comes from `start`, the first measured instant with the tomato in frame, because later the arm covers it too. The counts per level printed at the end leave out the episodes with `start_cut`.

**In trials:** `run_policy_trials.py` measures each trial right after placing the tomato, before the arm moves, and adds `occlusion_<camera>` to `trials.csv` and `meta.json`. On the real arm it isn't measured. `compare_trials.py` doesn't group by these columns yet.

**A different leaf per episode:** when rendering a state-only recording, each episode can get a random leaf fitted to a random occlusion target:

```bash
python scripts/xarm5/recordings/render_recordings.py ~/data/bc_data/<folder> --fps 10 --leaf_dir ~/data/occluders/<scene> [--occlusion_targets 0 25 50 75] [--leaf_cameras base_rgb base_left_rgb base_right_rgb] [--seed 0]
```

The draw (target, leaf, camera, direction, roll) depends only on the seed and the episode name, so it doesn't change with `--workers` or when resuming. The leaf is fitted on the first frame and stays fixed in the world for the whole episode. It is fitted in one camera, drawn among those that see the whole tomato, so the other cameras get whatever coverage results from that pose.

Each episode's `meta.json` records `occluders` (the leaf, which `measure_occlusion.py` puts back when measuring that folder) and `leaf_fit`, whose `status` is one of:

- `ok`: reached the target.
- `too_small`: the leaf can't reach it, even near the camera; `occlusion` says how far it got.
- `no_leaf`: the target was 0.
- `already_covered`: the scene already covers the target, so no leaf is added.
- `no_camera`: no camera sees the whole tomato, so no leaf is added.

The leaf has no collisions, so the fit looks for a distance that keeps its center at least 10 cm from where the arm passes during the episode, moving it toward the camera if needed. `arm_distance` records what was left. Only recordings with `sim_joint_positions` can be rendered this way (`gello_3plants` can't).

## Perception episodes (starting arm pose × tomato category)

Planner episodes for studying how the scene's appearance changes with where the arm starts and with whether the tomato can be seen, from the fixed base camera (eye-to-hand). They follow the structure of `gello_3plants`, where each tomato position has a group of 5 demonstrations that start from different poses: the reset pose, out of view to each side, and two with the arm in view. Each tomato position (a *set*) gives 4 tomato categories × 5 starting poses = 20 episodes. Each one starts at its pose and ends grasping the tomato with the [planner](#record-demonstrations) (same trajectory, same server, state only), and is rendered afterwards with `render_recordings.py`.

```bash
python scripts/xarm5/recordings/plan_perception_episodes.py --positions 10 [--out ~/data/bc_data/perception] [--seed 0]
python scripts/xarm5/recordings/render_recordings.py ~/data/bc_data/perception --fps 10
```

| ID | Starting pose | How it is chosen | In `gello_3plants` (p10–p90) |
|---|---|---|---|
| A1 | `OUT_LEFT` | The arm low (joint2–4 = `--side-joints` ± `--side-jitter`), joint1 turned until no pixel of it is in the image, plus `--side-extra`. Which side is left is read from the image | joint1 +0.80 to +1.08 |
| A2 | `OUT_RIGHT` | Same, to the other side | joint1 −1.30 to −0.92 |
| A3 | `BASE` | The reset pose: centered, above the image | the reset pose |
| A4 | `IN_VIEW_FAR` | Grasp point `--far-distance` (0.4–0.6 m) from the tomato, within ±`--start-cone-deg` (35°) of the tomato → base direction, with the arm in view | 0.34–0.61 m, arm 7–26 % of the image |
| A5 | `IN_VIEW_NEAR` | Same, at `--near-distance` (0.2–0.3 m) | 0.22–0.42 m |

| ID | Tomato | Where |
|---|---|---|
| B1 | visible, in place | A position sampled from the hemisphere in `configs/apple_grid.yaml`, in frame and not covered by the plant |
| B2 | hidden, in place | The same position, covered by a leaf from `--leaf-dir` (default `~/data/occluders/<scene>`) fitted in the camera (`--hidden-target` 98 %) away from where the arm passes in its 5 episodes. The leaf goes in `meta.json` (`occluders`), and `render_recordings.py` and `measure_occlusion.py` put it back |
| B3 | hidden, displaced | B4 moved sideways until no pixel of the tomato is in the image |
| B4 | visible, displaced | B1 moved `--float-offset` (0.15 m) toward the camera: same pixel, larger |

The tomato goes wherever the hemisphere allows, with or without the plant behind it, so "in place" means the set's position, not a check that it touches the plant. B1 positions are spread out (farthest-point sampling over `--candidates`) and are kept only if every condition can be met: there is a grasp, A4 and A5 have a pose with the arm in view, B1 and B4 are visible, and B3 is out of frame. They are saved in `<out>/positions.yaml`. A finished set is marked in `<out>/sets/<set>.json` and skipped when running again. A set cut off halfway is regenerated, and a higher `--positions` adds sets far from the existing ones.

**Checks on the first instant of each episode** (`splatsim/utils/scene/perception_design.py`, limits in `--thresholds.*`, calibrated on `gello_3plants`):

- Arm: a PyBullet mask of the robot seen from the camera (`splatsim/utils/render/camera_view.py`, same pose and FOV as the splat render). This is geometry only, so the plant does not cover the arm here. A1–A3 need 0 pixels, and in A3 the end effector must project above the image and centered. A4/A5 need the arm to cover 3–35 % of the image, with the grasp point ≥ 0.35 m (A4) or ≤ 0.33 m (A5) from the tomato.
- Tomato: the splat occlusion ([Occlusion percentage](#occlusion-percentage)) with the arm in the reset pose (out of frame). B1/B4 need ≤ 50 % covered and not cut by the frame. B2 needs ≥ 90 % covered or out of frame. B3 needs to be out of frame.
- The episode must end with the tomato within `--max-final-error` (3 cm) of the grasp point. Each episode gets up to `--plan-attempts` plans (tilt, speeds, pauses).

An episode that fails is saved with `valid: false` and its reasons, or not saved with `--invalid skip`. `start.tomato_with_arm` records the occlusion with the arm at its starting pose: with the camera next to the arm's base, A4/A5 often hide the tomato.

**Output:** episodes `000/`, `001/`, … like `plan_trajectories.py`, 20 in a row per set. Each `meta.json` has `set`, `tomato_category`, `arm_config`, `apple_position`, `valid`, `reasons`, `start` (pose, arm mask, end effector projection, grasp distance), `tomato_scene`, `occluders`, and the plan. There is also `perception_episodes.csv` (one row per condition, including those not saved), `positions.yaml`, `sets/<set>.json` and `perception_info.yaml` (camera pose, reset pose, arguments). A set takes about 30 s on an RTX 5080, plus choosing the positions (it needs the GPU for the splat occlusion). Rendering it takes about 4 minutes at 5 fps with one camera.

Limits: the leaf in B2 has no collisions and sits between the camera and the tomato, so at the end of the approach the gripper is behind it (`leaf_fit.arm_distance` records how close the arm passes). The plant has no collisions either.

## Train the diffusion policy

Parameters (dataset, cameras, `n_obs_steps`, `horizon`, `n_action_steps`, steps, batch size, Hub upload…) live in `configs/train/diffusion.yaml`. Copy it per experiment, or override any field from the CLI:
```bash
python scripts/xarm5/training/train_diffusion.py --config configs/train/diffusion.yaml
python scripts/xarm5/training/train_diffusion.py --config configs/train/diffusion.yaml --horizon 32 --cameras base_rgb --no-push-to-hub
```
The output folder `<output_root>/<model_name>/` gets the final policy, checkpoints every `save_freq` steps and the resolved `train_config.yaml`.

**Flow policy.** `--objective flow` trains a flow-matching (rectified flow) policy with the same network: the U-Net, image encoders, normalization and saved files of the diffusion policy. Only the loss and the sampler change (`splatsim/policies/flow_matching.py`). Training mixes noise and action as `(1 - t) noise + t action`, with `t` uniform in [0, 1], and the network predicts the velocity `action - noise`. Sampling integrates from noise to action with `--flow-steps` Euler steps (10 by default). `train_config.yaml` records `objective: flow`. The agent reads it and samples with Euler, and `run_policy_trials.py --num_inference_steps` changes the number of steps. `--noise_scheduler` must be omitted or `flow`, and trials record the sampler as `flow`.

**Weights & Biases.** With `wandb: true` (default) each training is a W&B run in `wandb_project` (`splatsim-diffusion`; `wandb_entity`, default the account's): its name is the model name, its notes the description and its tag the short name, with the whole config plus the cameras used and the dataset's episodes, frames and fps. Every `wandb_log_freq` steps (10) it logs `train/loss`, `train/lr` and `train/steps_per_s`, and `checkpoint/loss` at each saved checkpoint; at the end the training minutes, final loss and model folder. The run URL and id are appended to `train_config.yaml` (`wandb_run`, `wandb_id`). Log in once per machine with `wandb login` (or set `WANDB_API_KEY`); without it the run is saved offline in `<output_root>/<model_name>/wandb/` instead of failing (a training in the queue can't answer a login prompt), and is uploaded later with `wandb sync <that folder>/offline-run-*`. `--no-wandb` (or *wandb* unticked in the queue's *New job*) trains without it; `wandb_mode: offline` always keeps it local.

## Training queue

Train several models one after another, e.g. to compare camera arrangements or horizons:
```bash
python scripts/xarm5/training/train_queue.py configs/train/queue_example.yaml --dry_run   # list the runs
python scripts/xarm5/training/train_queue.py configs/train/queue_example.yaml             # train them
```
A queue file has a `base` config, `common` overrides, explicit `runs` (each with `name`, `description` and any training field) and an optional `sweep` (one run per combination of values, named like `h32-a16-2cam`). Each run's final config, log and status go to `~/data/train_queues/<queue>/`; relaunching skips finished runs (`--rerun` to repeat them, `--only <name>` to pick some). When the queue ends, `configs/registry.yaml` is regenerated so the new models show up in the panel with their name and description.

## Training queue panel

To keep adding trainings while one is running (e.g. queue the next one before leaving an 8-hour run overnight):
```bash
python scripts/xarm5/training/train_server.py   # http://localhost:8082
```
- *New job*: name, description, base config, dataset (from the registry), camera arrangement or cameras, horizons, steps, batch size and any other training field as YAML. It checks that `horizon` is a multiple of 8, that `n_action_steps` fits in the horizon and that the dataset has the arrangement's cameras.
- *Data*: queues data jobs for a folder of `~/data/bc_data` (`--recordings_root`), chained so each step takes the previous one's output and waits for it: **Generate (planner)** (`plan_trajectories.py` into a new or existing folder: episodes, positions, seed, perturbation; instead of an existing recordings folder) → **Render** (`render_recordings.py`: fps, cameras and workers; on by default for state-only recordings, and required before mirroring or converting them) → **Mirror** (`mirror_recordings.py`: keep the originals or not, cameras, workers) → **Convert** to LeRobot (output folder, fps, cameras, name suffix, include discarded, push to Hub). It shows the plan with each step's output folder before adding it (a render or mirror folder that already exists keeps its finished episodes; a dataset name that exists or is queued must change its suffix). The dataset a queued conversion will make shows in *New job → Dataset* as `⏳ #<job> <name>`: a training on it waits for the conversion.
- *Queue*: the running jobs' progress (training: step, loss, speed, ETA; data jobs: episodes or frames done and ETA) and log tail; the job list with each job's kind and the job it waits for (reorder, retry, duplicate, remove); **Pause queue** (finish the running jobs, don't start more); **Run CPU jobs alongside**; **Stop running jobs** (stops them and pauses the queue); and *Import queue file* to add the runs of a `train_queue.py` file.

Jobs use one of two lanes: trainings, renders and mirrors use the GPU and run one at a time (two of them may not fit in its memory); the planner and conversions to LeRobot use only the CPU, and with **Run CPU jobs alongside** (on by default) one runs next to the GPU job, e.g. converting dataset B while model A trains. Jobs start in queue order as soon as their lane is free and the job they depend on is done. Turn it off if the machine runs short of RAM (training with many dataloader workers plus a conversion): then one job runs at a time.

The queue is saved in `~/data/train_queues/live/jobs.yaml` with each job's config and log. Each job runs in its own session: closing the panel does not stop them, and reopening it picks them up again (each log ends with the job's exit code). A job that depends on another starts only when that one is done; if it fails, the next steps wait until it is retried or removed. After each finished training or conversion the registry is regenerated, so the model or dataset appears in the simulator panel.

## Cloud queue

`scripts/xarm5/cloud/cloud_server.py` (http://localhost:8083) runs data and training jobs on rented GPUs instead of this PC, each job in its own Vast pod, several at once. It doesn't replace the training queue.

```bash
python scripts/xarm5/cloud/cloud_server.py
```

It needs `~/.config/splatsim/cloud.env` (copy `configs/cloud.env.example`, `chmod 600`), `rclone` and the `vastai` CLI logged in. Data travels through a Cloudflare R2 bucket.

- *Data*: chains **Render** → **Mirror** → **Convert** for a folder of `~/data/bc_data`. It shows each stage's frames, transfers and estimated cost before queuing. Intermediate images stay in the bucket: only the last stage comes down to this PC, and what was used is then deleted from the bucket. To review a render before converting it, queue Render alone.
- *New job*: trains a model, on a dataset of this PC or on one still queued (`⏳ #<job> <name>`), and waits for it.
- *Scene*: makes a scene from a video of the robot (see below).
- *Queue*: progress, cost and log of each job, with Stop, Retry and Remove.
- *Limits*: pods at once, the budget of the whole queue and a pause.

Each pod stops itself when it finishes or reaches its *Max cost*, even if this PC is off, and a closed panel picks its pods up again when reopened (`~/data/cloud_queue/`). Speeds come from `history.yaml`, so a job with no comparable measurement has no estimate and you set its maximum yourself. The cost shown in the queue is an estimate: while a pod runs it already includes the whole predicted transfer, uploads too, and if the pod ends without finishing only its hours and download remain. The balance can drop less. An offer whose transfer alone exceeds the maximum isn't used, and in some machines 40 GB of renders cost more than the compute. Recordings travel as one `<episode>.tar` per episode instead of one object per file, so the bucket sees a few hundred operations instead of hundreds of thousands, and the folder is the same again once extracted. A cut upload repeats only the missing episodes, and an unchanged episode is not sent again; this hashes each package, which reads every file. The *Progress* column shows the phase, how long it has been there, its counters (episodes while moving recordings, frames or steps while running) and ⚠️ if they stop for 3 minutes. Pods report every 30 s. Folders that do not travel in packages, like a dataset or a model, only show which folder is moving. To change a maximum, select the job in *Queue* and use *Set max cost*; it can't be done while the job has a pod, and a failed job then needs *Retry*.

### From another PC

The queue is also kept in R2 (`queue/` in the bucket), so a panel on another PC sees the same jobs. Only one panel controls it at a time, because two would launch two pods per job and delete each other's pods as orphans. The panel in control renews a lease in R2 every cycle; the others show the queue read only, with *Take control* at the top of *Queue*. If nobody holds the lease, or it expired because its panel died (90 s), it is taken at once. Otherwise the panel in control finishes its uploads and downloads, uploads the queue and lets go. *Release control*, Ctrl+C or `docker stop` let go too, so close the panel on one PC before moving to the other. Paths travel with `~`, so each PC uses its own home. `--no-sync` keeps the queue on this PC only, and `--name` sets how the other panels see this one.

The files don't move with the queue. Uploads come from the PC in control, and a job whose recordings or dataset aren't there waits with *falta en este PC* instead of failing. Outputs come down to the PC in control, unless *Leave output in R2* was checked when queuing: then the output stays in the bucket until *Download output* (in *Queue*) brings it to whichever PC has control. The first time a PC shares its queue, a queue with jobs wins over an empty one, and local changes that never reached R2 are kept as `jobs.yaml.bak<time>`.

On a laptop, as a fallback to keep watching and launching jobs when the lab is offline, the panel runs in Docker without cloning the repo (`docker/panel.Dockerfile`: Python and `rclone`, no torch). Once, run `vastai set api-key <key>` (it stays in `~/.config/vastai`) and copy `~/.config/splatsim/cloud.env` from the lab. Then:

```bash
docker run -d --name splatsim-panel --restart unless-stopped --init --stop-timeout 30 \
  --user "$(id -u):$(id -g)" -e HOME="$HOME" -e SPLATSIM_PANEL_NAME=laptop -p 127.0.0.1:8083:8083 \
  -v "$HOME/data:$HOME/data" -v "$HOME/lerobot:$HOME/lerobot" \
  -v "$HOME/.config/splatsim:$HOME/.config/splatsim:ro" -v "$HOME/.config/vastai:$HOME/.config/vastai" \
  ghcr.io/benjaminucn/splatsim-panel:latest                 # http://localhost:8083
docker stop splatsim-panel                                  # lets go of control
```

`docker/panel.compose.yml` does the same from a checkout. It runs as your user with your home, so downloads belong to you and paths match the ones outside. The port only listens on localhost, since the panel has no password and spends Vast credit. The configs (camera poses, `objects.yaml`, training bases) are the ones in the image, from the last push that rebuilt it, so scene alignment and config changes stay in the lab.

A pod's start is mostly the image download: 18 s on a machine that already had it, 7–25 min otherwise. So the queue goes first to a machine where one of its pods ran in the last 14 days (`machines.yaml`, *cached* in the offers table), as long as it costs at most $0.15 more than the best offer (`PREFER_CACHED_USD`), and leaves for last a machine that failed in that time. An offer you choose by hand still comes first. The hosts can delete the image, so *cached* is likely, not certain; each job's detail shows how long its pod took to start.

Pods render from the images `splatsim-train` and `splatsim-render`, built by `.github/workflows/images.yml`, which reuses the published layers: pushing code leaves the 4.5 GB dependency layer as it was, and changing `requirements-train.txt` or `scripts/runpod_setup.sh` makes every machine download it again. Render and mirror receive this PC's camera poses and scene config with each job, and upload only the scene files needed (about 1.1 GB: COLMAP `sparse`, the trained splat, two photos, the URDF, the tomato). With `SPLATSIM_HEADLESS=1`, PyBullet runs without a window; the images are identical to rendering with one. Use `--workers` on a GPU with about 8 GB per worker.

*Random leaf occlusions* (*Data*, with Render) does the same as `--leaf_dir` in [A different leaf per episode](#occlusion-percentage): it uploads the leaf folder to `assets/occluders/` and leaves the output in `<folder>_<fps>hz_leaves`. Mirror is refused with it, because `mirror_recordings.py` renders without the leaves while keeping the `meta.json` that says they are there. The estimate adds an unmeasured 10 s per episode for the fit (`LEAF_FIT_S`), and these renders aren't added to the speed history.

**A scene from a video.** *Scene* runs `scripts/xarm5/scene/splat_from_video.py` on a pod: it takes the frames out of the video (*Frames per second*, 0 = all of them), runs COLMAP as `convert.py` does (one OPENCV camera, exhaustive matching, undistorted images in `images/` and `sparse/0`) and trains the splat with the submodule's `train.py` (*Iterations*, 30000 by default). Give it a video or a folder of photos. COLMAP comes from `pycolmap-cuda12`, in the render image, so feature extraction and matching run on the GPU; the lab's COLMAP from apt has no CUDA. If COLMAP places fewer than half of the photos the job fails before training, and under 80% it warns in the log. *sequential* matching is faster but only works with consecutive frames of a video. The scene comes down to `~/data/Colmaps/<name>/` without `input/` and `distorted/`, with the photos packed as one `.tar` per folder. There is no measured speed yet, so set the max cost yourself; `train.py` keeps the photos in RAM (`--data_device cpu`, about 20 GB for 1300 photos), hence the 48 GB minimum.

The job then stays as `aligning`: the splat must be aligned with the URDF by hand ([Align the simulator and the splat](../README.md#align-the-simulator-and-the-splat)), and jobs that depend on it wait. Select it in *Queue* to see the steps for that scene. **Add entry to objects.yaml** appends an entry copied from another scene (*Copy entry from*, same URDF and gripper) with this scene's paths and the identity matrix; set `joint_states` yourself. Then run `articulated_robot_pipeline.py` for the URDF point cloud, align in CloudCompare, paste the matrix and run it again for the labels. **Approve scene** checks that the entry points to this scene, that the matrix is a real 4×4 transform and not the identity, and that `data/labels_path/<robot>_labels.npy` was made with the current matrix and box. To check that, it counts the splat points that fall in the box as the pipeline does, and the existing scenes `xarm5_lite_plant_v0`–`v3` pass.

## Registry of recordings, datasets and models

`configs/registry.yaml` links each model to the dataset it was trained on, and each dataset to the GELLO recordings it was converted from. Regenerate it after recording, converting or training:
```bash
python scripts/xarm5/dataset/build_registry.py   # defaults: ~/data/bc_data, ~/lerobot/splatsim_test_data, ~/lerobot/examples/tutorial/diffusion/outputs
```
Models are matched to datasets exactly through the normalization statistics stored in the model, and datasets to recordings through their sequence of episode lengths. Fill in `name`, `description` and `notes` by hand (or set `name` / `description` in the training config): regenerating keeps them. Each model also gets a `suggested_name` built from its metadata.

## Run the diffusion policy

Start the server as above, then run the policy with the same `--hz` it was trained at (10 for the current datasets):
```bash
python scripts/run_env_sim.py --agent lerobot_diffusion --hz 10 [--checkpoint <model folder>]
```
Without `--checkpoint` it uses `DEFAULT_CHECKPOINT` in `splatsim/agents/lerobot_diffusion_agent.py`. The dataset the model was trained on is looked up in `configs/registry.yaml` (override with `--dataset_root`).

`--checkpoint` and `--dataset_root` also take a Hugging Face Hub repo (`user/repo` or a huggingface.co URL), to run a model trained on another machine. `train_diffusion.py` uploads each model to `<hub_user>/robot_learning_tutorial_<model_name>` and the converter each dataset to `<hub_user>/<dataset name>`; for a Hub model without `--dataset_root`, the dataset is found through the registry (its folder if it is on this machine, else its Hub repo, of which only `meta/` is downloaded):
```bash
python scripts/run_env_sim.py --agent lerobot_diffusion --hz 10 --checkpoint LuEduSoHu/robot_learning_tutorial_diffusion_1021_1640
```
The policy needs `lerobot` (and with it `huggingface_hub`) in the same environment as `run_env_sim.py`. `run_policy_trials.py` takes the same two options. You can also run a model from the panel's *Policy* folder.

## Automated policy trials

`scripts/xarm5/trials/run_policy_trials.py` evaluates the policy over a grid of tomato positions without manual timing. It loads the policy once, then for each position and trial it resets the arm, places the tomato, resets the policy, records the rollout and stops after a fixed simulated duration.

1. Define the tomato positions `(x, y, z)` to test in `configs/apple_grid.yaml`. The easiest way is to place the tomato from the control panel (*Tomato* folder) and press **Save Position to Grid** for each position you want; you can also edit the file by hand.
2. Start the server:
   ```bash
   python scripts/launch_nodes.py --robot sim_xarm5 --robot_name xarm5_lite_plant_v3 --hz 10
   ```
3. Run the trials:
   ```bash
   python scripts/xarm5/trials/run_policy_trials.py --trials-per-position 3 --trial-seconds 15
   python scripts/xarm5/trials/run_policy_trials.py --positions 0 4 8 --trials-per-position 1   # only some positions
   ```

Results are saved in `~/data/policy_trials/<model name>/<date>/` (change the base with `--output-dir` and the model folder with `--run-name`; by default it is the model's `name` or `suggested_name` in `configs/registry.yaml`):
- `000/`, `001/`, ...: one recording per trial, in the same format as demonstrations, plus a `meta.json` with the tomato position and trial index.
- `trials.csv`: one row per trial with the number of frames and the final and minimum distance between the end effector and the tomato.

Press Ctrl+C to stop early; the current recording is closed and the arm is reset.

To watch the trials, open the reviewer on that folder: `python scripts/xarm5/recordings/review_recordings.py --root ~/data/policy_trials`. The *Folder* dropdown lists the runs as `<date time> · <run name> · <successes>/<trials>`, newest first. *Folder filters* narrow it by **Date** (the day the run started), **Task** (grasp, cut, or recordings that are not trial runs), **Leaf** (runs with leaf-occlusion trials or not), **Sampler** (`DDIM-16`, `DDPM-100`; older runs did not save it) and **Search**. Search takes words that must all appear in the run's path or its parameters, and `-word` excludes a word: `a4j s2 -n4`, or `hybrid` for the runs with hybrid IK. Under the dropdown the open run shows its date, result, sampler, model, action steps per prediction, IK, blanked cameras, gripper threshold, waypoint tolerance and trial length (`splatsim/utils/trials/run_index.py`). The *Trial filters* folder then filters its episodes by result, occlusion level, row and grid position. In cut runs, success means the peduncle was cut and held (`peduncle_held`), and the episode list shows the minimum blade-to-cut-point distance.

Trial images take most of the disk (three 640x480 PNGs per frame, ~12 GB per 64-trial run). `python scripts/xarm5/upkeep/pack_trial_images.py ~/data/policy_trials --workers 4` turns each camera of each episode into one lossless H.264 video (`image_1/<cam>.mp4` plus `image_1/videos.json` with the original frame numbers; `splatsim/utils/data/frame_video.py`), about 5x smaller. Before it deletes the PNGs it checks that every decoded frame matches them exactly. It is resumable, runs at low priority and skips folders modified in the last hour. The reviewer shows packed episodes the same way. Converters that read PNGs (`lerobot_conversion.py`) still need them, so do not pack recordings you will convert, or write them back first with `--restore`.

## Grasp point and success

`obs["state"]` is the pose of the arm's last link (`link_eef`), not the gripper, so the raw end-effector–tomato distance never drops below ~13 cm, even in a perfect demo. Success is measured instead by where the tomato sits **in the end-effector frame**: the **grasp point** in `configs/grasp_point.yaml` is where its center should be, and the **grasp error** of a frame is the distance between the two (`splatsim/utils/trials/grasp_point.py`). `run_policy_trials.py` records the final and minimum grasp error of each trial, and a trial succeeds when it gets within 4 cm; the reviewer's automatic stop labels and `plan_trajectories.py`'s target use the same point.
```bash
python scripts/xarm5/scene/estimate_grasp_point.py [--point gripper|demos]   # writes configs/grasp_point.yaml
```
- `--point gripper` (default): the middle of the space between the fingers, from the robot's URDF (the two finger links with the gripper open): [0, 0, 0.129], 4 cm before `link_tcp` (the fingertips).
- `--point demos`: the median of where the tomato was in the demos' last frame, [-0.019, 0.003, 0.168] for `gello_3plants`: at fingertip height and 2 cm off the gripper axis, since those demos were recorded without a gripper. 97 % of them end within 4 cm of it, but only 34 % within 4 cm of the gripper center.

Either way the file also keeps `demo_point` and how the demos end relative to the chosen point. Each row of `trials.csv` records the point its grasp errors were measured with (`grasp_point`); `compare_trials.py` recomputes, from the recorded `.pkl` files, the trials measured with another point (or before that column existed), so a comparison always uses the current point.

In the sim the tomato's collision shape is 8.3 cm wide and the open gripper leaves 8.2 cm between the fingers, so the gripper base stops it ~1.7 cm before the gripper center: planned trajectories that aim there end ~1.7 cm short, and many positions are dropped by `--max-final-error`.

The reviewer shows it: *View → Show grasp point* draws the success zone (a 4 cm sphere around the grasp point, green while the tomato is inside), the grasp point (green) and the gripper center (blue) at the playback frame, and *Playback* shows the frame's grasp error and tomato–gripper center distance.

The reviewer's *Grasp point* folder changes it, e.g. for another gripper whose target is not the tomato's center (a cut-and-hold gripper aiming at the stem has no model in the sim): **Set to** *Gripper center*, *Demos' end* (`demo_point`) or *Tomato here* (where the tomato is, in the end-effector frame, at the playback frame: play a demo to the pose the tool should end in and take it), type the coordinates (m, in the `link_eef` frame, z along the tool), or tick **Move with gizmo** and drag it in the 3D view (it moves with the end effector). Edits apply at once to the view (success zone, the frame's grasp error, automatic stop labels), also across folders, and only **Save** writes `configs/grasp_point.yaml` (`point_source: manual` for typed, dragged or *Tomato here* points), which then applies to trials, stop labels and the planner; **Revert** goes back to the saved one. Saving keeps `demo_point` and drops the `final_*` statistics, which referred to the previous point (`estimate_grasp_point.py` recomputes them).

## Comparing models

After running trials for several models (panel *Trials* or `run_policy_trials.py`), compare them:
```bash
python scripts/xarm5/trials/compare_trials.py ~/data/policy_trials/2cam-h64 ~/data/policy_trials/1cam-h64 ~/data/policy_trials/3cam-h64
```
Each argument is a model folder (all its runs are pooled) or a single run, optionally as `label=path`. Success is a minimum grasp error ≤ 4 cm by default (`--metric final_grasp_err`, or the raw `min_dist` / `final_dist`; `--success_dist` changes the threshold); trials recorded before the grasp error existed get it computed from their saved frames. It reports each model's success rate with a 95% Wilson interval, a Fisher exact test (2 models) or a chi-square test plus Holm-corrected pairwise Fisher tests (3 or more), and writes `summary.md`, CSV tables and three figures (success rate, success per tomato position, distance per trial) to `~/data/policy_trials/comparisons/<date>/`. With 9 positions, plan on ~10 trials per position per model for these tests to detect moderate differences.
