"""Record scripted SO-101 stacking demos (red cube on blue; green is a distractor) (Mimic source demos) without a teleop device.

Same recorder and success rule as scripts/record_scripted.py (PiPER), driven through the upstream
SO-101 absolute-pose IK: action = [grasp-point pos, quat xyzw (robot base frame), closedness 0 open..1 shut].
Grasps are top-down with the jaw closing axis aligned to the cube's yaw: of the four 90-deg options, the one
nearest the arm's radial direction (easy for the 5-DOF wrist) whose moving-jaw side is clear of other cubes.
The jaw opens only to 0.7 rad while working; fully open it swings 10 cm sideways and hits the tower.
Runs in env_arena:  python scripts/so101_record_scripted.py --num_demos 10 --dataset_file datasets/so101_src.hdf5
"""

import argparse
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="SO101-Stack-IK-Abs-Visuomotor")
parser.add_argument("--num_demos", type=int, default=10)
parser.add_argument("--dataset_file", default="datasets/so101_src.hdf5")
parser.add_argument("--max_tries", type=int, default=10**9, help="stop after this many attempts")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--open", type=float, default=0.6, help="gripper closedness while approaching (0 = fully open)")
parser.add_argument("--shift", type=float, default=0.0, help="grasp target offset [m] along the closing axis, towards the moving jaw")
parser.add_argument("--noise", type=float, default=0.0, help="uniform xy error [m] on the grasp target (emulates policy error)")
parser.add_argument("--gif", default=None, help="save the first attempt, front | wrist side by side")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.utils.math as M  # noqa: E402
import so101_twin  # noqa: E402,F401
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg  # noqa: E402
from isaaclab.managers import DatasetExportMode  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

NUM_SUCCESS_STEPS = 10
UP, GRASP_DZ, PLACE_DZ = 0.08, 0.003, 0.049  # approach height, TCP above cube centre, cube-on-cube offset
OPEN, SHUT, WIDE = args.open, 1.0, 0.0  # gripper closedness: working opening (jaw 0.7 rad), closed, fully open
CUBES = ("cube_1", "cube_2", "cube_3")

cfg = parse_env_cfg(args.task, num_envs=1)
cfg.seed = args.seed
cfg.terminations.time_out = None
success = cfg.terminations.success
cfg.terminations.success = None
cfg.recorders = ActionStateRecorderManagerCfg()
out_dir, out_name = os.path.split(os.path.abspath(args.dataset_file))
cfg.recorders.dataset_export_dir_path, cfg.recorders.dataset_filename = out_dir, os.path.splitext(out_name)[0]
cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
env = gym.make(args.task, cfg=cfg).unwrapped
dev = env.device
frames = []


def rel(name):
    return env.scene[name].data.root_pos_w.torch[0] - env.scene.env_origins[0]


def base_frame():
    r = env.scene["robot"].data
    return r.root_pos_w.torch[0] - env.scene.env_origins[0], M.matrix_from_quat(r.root_quat_w.torch[:1])[0]


def grasp_angle(name, ignore=()):
    """Jaw closing-axis azimuth (env frame) for a top-down grasp of cube `name`; the moving jaw is on its + side."""
    q = env.scene[name].data.root_quat_w.torch[0]  # xyzw
    yaw = math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))
    p = rel(name)
    radial = math.atan2(p[1], p[0])
    others = [rel(c)[:2] - p[:2] for c in CUBES if c != name and c not in ignore]

    def cost(a):
        side = torch.tensor((math.cos(a), math.sin(a)), device=dev)
        blocked = any(float(d.norm()) < 0.11 and float(d @ side) > 0.5 * float(d.norm()) for d in others)
        return abs(math.remainder(a - radial, 2 * math.pi)) + math.pi * blocked

    return min((yaw + k * math.pi / 2 for k in range(-2, 3)), key=cost)


def action(pos, angle, grip):
    """TCP at env-frame `pos`, fingers down, closing axis at `angle` -> IK-Abs action in the base frame."""
    c, s = math.cos(angle), math.sin(angle)
    rot = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev)  # cols: x close, y, z up
    t_b, r_b = base_frame()
    pos_b = r_b.T @ (pos - t_b)
    quat_b = M.quat_from_matrix((r_b.T @ rot).unsqueeze(0))[0]
    return torch.cat([pos_b, quat_b, torch.tensor([grip], device=dev)]).unsqueeze(0)


cmd = {}


def go(target, angle, grip, steps):
    """Move the TCP to `target` in a straight line over `steps` env steps (20 Hz)."""
    start = cmd.get("pos", target)
    for i in range(1, steps + 1):
        cmd["pos"] = start + (target - start) * i / steps
        obs, *_ = env.step(action(cmd["pos"], angle, grip))
        if args.gif and not done:
            front, wrist = (obs["policy"][k][0].to(torch.uint8).cpu().numpy() for k in ("front_cam", "wrist_cam"))
            frames.append(Image.fromarray(np.concatenate([front, wrist], axis=1)))


def demo():
    up = torch.tensor((0.0, 0.0, UP), device=dev)
    cmd.clear()
    cmd["pos"] = env.scene["ee_frame"].data.target_pos_w.torch[0, 0] - env.scene.env_origins[0]
    for pick, onto in (("cube_2", "cube_1"),):
        a, p = grasp_angle(pick), rel(pick)
        p = p + args.shift * torch.tensor((math.cos(a), math.sin(a), 0.0), device=dev)
        p[:2] += (torch.rand(2, device=dev) * 2 - 1) * args.noise
        go(p + up, a, OPEN, 40)
        go(p + torch.tensor((0, 0, GRASP_DZ), device=dev), a, OPEN, 25)
        go(cmd["pos"], a, SHUT, 20)
        go(p + up, a, SHUT, 25)
        b, q = grasp_angle(onto, ignore=(pick,)), rel(onto)
        go(q + up, b, SHUT, 40)
        place = q + torch.tensor((0, 0, PLACE_DZ), device=dev)
        go(place, b, SHUT, 30)
        go(place, b, OPEN, 15)
        go(place + up, b, OPEN, 20)  # clear of the placed cube before moving sideways
    go(cmd["pos"], b, WIDE, 20)  # success needs the jaw fully open
    for _ in range(NUM_SUCCESS_STEPS):
        go(cmd["pos"], b, WIDE, 1)
        if not bool(success.func(env, **success.params)[0]):
            return False
    return True


done = tries = 0
env.reset()
while done < args.num_demos and tries < args.max_tries:
    tries += 1
    ok = demo()
    if frames:
        frames[0].save(args.gif, save_all=True, append_images=frames[1::2], duration=100, loop=0)
        frames.clear()
        args.gif = None
    if ok:
        env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
        env.recorder_manager.set_success_to_episodes([0], torch.tensor([[True]], device=dev))
        env.recorder_manager.export_episodes([0])
        done += 1
    print(f"demos {done}/{args.num_demos} (tries {tries})", flush=True)
    env.recorder_manager.reset()
    env.reset()

env.close()
app.close()
