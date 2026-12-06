"""Record scripted PiPER stacking demos (Mimic source demos) without a teleop device.

Same recorder and success rule as Isaac Lab's record_demos.py (success held for 10 steps,
only successful episodes exported), driven by a waypoint controller instead of a keyboard.
Runs in env_arena:  python scripts/record_scripted.py --num_demos 10 --dataset_file datasets/piper_src.hdf5
"""

import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="IsaacContrib-Stack-Cube-Piper-IK-Rel-Visuomotor")
parser.add_argument("--num_demos", type=int, default=10)
parser.add_argument("--dataset_file", default="datasets/piper_src.hdf5")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless, args.enable_cameras = True, True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import piper_twin  # noqa: E402,F401
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg  # noqa: E402
from isaaclab.managers import DatasetExportMode  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

NUM_SUCCESS_STEPS = 10
UP, PLACE = (0.0, 0.0, 0.10), (0.0, 0.0, 0.045)  # approach height, cube-on-cube height offset

cfg = parse_env_cfg(args.task, num_envs=1)
cfg.seed = args.seed
cfg.terminations.time_out = None
success = cfg.terminations.success
cfg.terminations.success = None
cfg.recorders = ActionStateRecorderManagerCfg()
cfg.recorders.dataset_export_dir_path, cfg.recorders.dataset_filename = os.path.split(os.path.abspath(args.dataset_file))
cfg.recorders.dataset_filename = os.path.splitext(cfg.recorders.dataset_filename)[0]
cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
env = gym.make(args.task, cfg=cfg).unwrapped
dev = env.device


def rel(name):
    return env.scene[name].data.root_pos_w.torch[0] - env.scene.env_origins[0]


def eef():
    return env.scene["ee_frame"].data.target_pos_w.torch[0, 0] - env.scene.env_origins[0]


def go(target, grip, steps):
    """P-control the TCP to a target (IK-relative action, scale 0.5), gripper +1 open / -1 close."""
    for _ in range(steps):
        a = torch.zeros(1, 7, device=dev)
        a[0, :3] = torch.clamp((target - eef()) * 0.8, -0.02, 0.02) / 0.5
        a[0, 6] = grip
        env.step(a)


def demo():
    up, place = torch.tensor(UP, device=dev), torch.tensor(PLACE, device=dev)
    for pick, onto in (("cube_2", "cube_1"), ("cube_3", "cube_2")):
        p = rel(pick)
        go(p + up, 1, 40)
        go(p, 1, 25)
        go(p, -1, 12)
        go(p + up, -1, 25)
        q = rel(onto)
        go(q + up, -1, 40)
        go(q + place, -1, 25)
        go(q + place, 1, 10)
        go(q + up, 1, 15)
    for _ in range(NUM_SUCCESS_STEPS):
        env.step(torch.tensor([[0, 0, 0, 0, 0, 0, 1.0]], device=dev))
        if not bool(success.func(env, **success.params)[0]):
            return False
    return True


done = tries = 0
env.reset()
while done < args.num_demos:
    tries += 1
    if demo():
        env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
        env.recorder_manager.set_success_to_episodes([0], torch.tensor([[True]], device=dev))
        env.recorder_manager.export_episodes([0])
        done += 1
    print(f"demos {done}/{args.num_demos} (tries {tries})", flush=True)
    env.recorder_manager.reset()
    env.reset()

env.close()
app.close()
