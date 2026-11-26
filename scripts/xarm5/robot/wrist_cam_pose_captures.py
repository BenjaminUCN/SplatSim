"""Mount check for the wrist camera: moves the real xArm5 slowly (0.2 rad/s) through the tilted home,
J4 -10 deg and J1 +10 deg, saves the wrist D415 frame at each (rotated 180 deg, as the camera node
streams it with flip: true) and the measured joints, then returns home. Fit the frames against the
sim scene (SIFT + Kabsch on the wall) to get the camera mount rotation. Redo it after remounting.

    python scripts/xarm5/robot/wrist_cam_pose_captures.py      # nothing else may be driving the arm

Motion = mode 1 + set_servo_angle_j streamed at 100 Hz on a minimum-jerk profile (same as the
panel's Reset Robot in splatsim/robots/xarm_real/server.py). The lab network may not pass the xArm
report ports, so state comes from get_state()/get_servo_angle() queries, never a.state or wait=True."""
import json, sys, time
import numpy as np
from PIL import Image
from xarm.wrapper import XArmAPI
sys.path.insert(0, "/home/doctoradoia/SplatSim/submodules/gello_software")
from gello.cameras.realsense_camera import RealSenseCamera
import pyrealsense2 as rs

OUT = "/home/doctoradoia/data/wrist_cam_check_2026-11-24/"
SERIAL = "243722061184"
HOME = np.array([0.0, -0.4886, -0.5235, -0.2858, 0.0])   # tilted reset (configs/xarm5_real.yaml)
D10 = np.deg2rad(10)
POSES = {
    "home_tilt": HOME,
    "j4_m10": HOME + [0, 0, 0, -D10, 0],   # toward the old reset (-0.6056)
    "j1_p10": HOME + [D10, 0, 0, 0, 0],
}
SPEED = 0.2   # rad/s of the joint that moves most
HZ = 100


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def joints(a):
    code, j = a.get_servo_angle(is_radian=True)
    if code != 0:
        raise SystemExit(f"get_servo_angle code {code}")
    return np.array(j[:5])


def move(a, target, name):
    q0 = joints(a)
    duration = max(np.abs(target - q0).max() / SPEED, 1.0)
    print(f"{name}: {duration:.1f} s, from {np.round(q0, 4)} to {np.round(target, 4)}", flush=True)
    start = time.monotonic()
    checked = False
    while True:
        t = time.monotonic() - start
        q = q0 + min_jerk(t / duration) * (target - q0)
        ret = a.set_servo_angle_j(list(q), wait=False, is_radian=True)
        if ret != 0 or a.error_code:
            raise SystemExit(f"{name}: set_servo_angle_j -> {ret}, state {a.state}, err {a.error_code}, warn {a.warn_code}")
        if t >= duration:
            err = np.abs(joints(a) - target).max()
            if err < 0.005 or t > duration + 3:
                print(f"  reached, max error {err:.4f} rad", flush=True)
                return
        if not checked and t > 1.0:
            checked = True
            if np.abs(joints(a) - q0).max() < 1e-4 and np.abs(target - q0).max() > 0.01:
                raise SystemExit(f"{name}: arm not moving after 1 s (state {a.state}, mode {a.mode}, err {a.error_code})")
        time.sleep(1 / HZ)


for d in rs.context().devices:   # a killed earlier pipeline can leave the D415 not streaming
    if d.get_info(rs.camera_info.serial_number) == SERIAL:
        d.hardware_reset()
time.sleep(6)
cam = RealSenseCamera(SERIAL, flip=True)
for _ in range(15):
    cam.read()
print("camera ok", flush=True)

a = XArmAPI("172.16.33.89", is_radian=True)
codes = {"clean_error": a.clean_error(), "clean_warn": a.clean_warn(), "motion_enable": a.motion_enable(True)}
time.sleep(1)
codes["set_mode_1"] = a.set_mode(1); time.sleep(1)
codes["set_state_0"] = a.set_state(0); time.sleep(1)
# This network may not pass the report ports (30001-30003): a.state/a.mode/a.error_code then keep
# their initial values (4, 0, 0). Ask the arm directly, as XArmRobot._check_arm(query=True) does.
stream = getattr(a._arm, "_stream_report", None)
print("report stream connected:", bool(stream is not None and stream.connected), flush=True)
print("enable codes", codes, "get_state", a.get_state(), "err/warn", a.get_err_warn_code(), flush=True)
if any(codes.values()):
    raise SystemExit("enable failed")
code, st = a.get_state()
if code != 0 or st not in (1, 2):
    raise SystemExit(f"arm not ready: get_state -> {code}, {st} (4 = stopped, e.g. emergency stop)")
log = {}
try:
    for name, q in POSES.items():
        move(a, q, name)
        time.sleep(1.5)
        for _ in range(10):
            img, _ = cam.read()
        j = joints(a)
        Image.fromarray(img).save(OUT + f"d415_wrist_flip_{name}.png")
        log[name] = {"commanded": np.round(q, 5).tolist(), "measured": np.round(j, 5).tolist(),
                     "tcp_mm_rad": [round(x, 4) for x in a.position]}
        print("  saved", name, log[name]["measured"], flush=True)
    move(a, HOME, "back_home")
finally:
    log["jaw"] = "see pruner.py status at capture time"
    json.dump(log, open(OUT + "d415_wrist_flip_poses.json", "w"), indent=1)
    print("final joints", np.round(joints(a), 4), "err", a.error_code, flush=True)
    a.disconnect()
