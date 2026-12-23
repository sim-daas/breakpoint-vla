"""Isaac Lab HDF5 (recorded or Mimic-generated twin demos) -> LeRobot v3 dataset. Runs in env_lerobot.

Sim records IK actions because Mimic needs them. The dataset stores absolute joint-position
labels instead, so sim and real demos share one action space:
  piper: observation.state = [joint1..6, finger opening]          (from obs/joint_pos_abs)
         action            = [joint1..6 PD targets set by action t, gripper command (+1 open, -1 close)]
  so101: observation.state = [5 arm joints, gripper jaw]           (as LeRobot's so101_follower)
         action            = [5 arm joints, gripper jaw] PD targets set by action t
The targets are recorded one step later (obs/joint_pos_target at t+1), i.e. what the IK commanded,
which replays exactly through the same PD; measured next-step joints lag and replay worse.

  python scripts/hdf5_to_lerobot.py datasets/piper_gen.hdf5 datasets/lerobot/piper_stack_1000 --max_episodes 1000
  python scripts/hdf5_to_lerobot.py datasets/so101_gen.hdf5 datasets/lerobot/so101_stack_1000 --robot so101
  --real_units (so101): LeRobot so_follower units and names, so twin data merges with real teleop:
         degrees from the calibration midpoint, gripper 0 (shut)..100 (open), `<joint>.pos`, robot_type so_follower.
         Cameras missing from the hdf5 (e.g. the wrist camera) are skipped.
"""

import argparse

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

TASKS = {"piper": "Stack the red cube on the blue cube, then the green cube on the red cube.", "so101": "Put the red cube on the blue cube.",
         "tube": "Put the test tube into the other rack."}
ROBOTS = {  # hdf5 camera -> LeRobot image key, joint names (the last is the gripper)
    "piper": ({"table_cam": "table_cam"}, [f"joint{i}" for i in range(1, 7)] + ["gripper"]),
    "so101": (
        {"front_cam": "front", "wrist_cam": "wrist"},
        ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
    ),
}

parser = argparse.ArgumentParser()
parser.add_argument("hdf5")
parser.add_argument("out", help="dataset root directory (must not exist)")
parser.add_argument("--robot", choices=ROBOTS, default="piper")
parser.add_argument("--repo_id", default=None, help="default local/<robot>_stack")
parser.add_argument("--task", choices=("stack", "tube"), default="stack", help="so101: task instruction")
parser.add_argument("--max_episodes", type=int, default=None)
parser.add_argument("--real_units", action="store_true", help="so101: LeRobot so_follower units/names (see above)")
parser.add_argument("--fps", type=int, default=20, help="env step rate: sim dt 0.01 x decimation 5")
args = parser.parse_args()
cams, joints = ROBOTS[args.robot]
dof = len(joints)
# Twin URDF zero -> real calibration midpoint, per arm joint: (sign, offset_deg). Identity until measured on the
# real arm (URDF zero pose plus one other known pose).
REAL = {j: (1.0, 0.0) for j in joints[:-1]}
JAW_OPEN = 1.745  # twin jaw limit [rad] -> real gripper 100


def to_real(x):
    """[..., 5 arm rad + jaw rad] -> [..., 5 arm deg + gripper 0..100]."""
    x = x.copy()
    for i, j in enumerate(joints[:-1]):
        x[..., i] = REAL[j][0] * np.degrees(x[..., i]) + REAL[j][1]
    x[..., -1] = x[..., -1] / JAW_OPEN * 100
    return x


with h5py.File(args.hdf5) as f:
    demos = sorted(f["data"], key=lambda n: int(n.split("_")[-1]))
    demos = [n for n in demos if f["data"][n].attrs.get("success", True)][: args.max_episodes]
    cams = {c: k for c, k in cams.items() if f"obs/{c}" in f["data"][demos[0]]}
    names = [f"{j}.pos" for j in joints] if args.real_units else joints
    video = {"dtype": "video", "shape": f["data"][demos[0]][f"obs/{next(iter(cams))}"].shape[1:]}
    ds = LeRobotDataset.create(
        args.repo_id or f"local/{args.robot}_stack",
        args.fps,
        {
            **{f"observation.images.{k}": video | {"names": ["height", "width", "channels"]} for k in cams.values()},
            "observation.state": {"dtype": "float32", "shape": (dof,), "names": names},
            "action": {"dtype": "float32", "shape": (dof,), "names": names},
        },
        root=args.out,
        robot_type="so_follower" if args.real_units else args.robot,
    )
    for n in demos:
        d = f["data"][n]
        q = d["obs/joint_pos_abs"][:, :dof].astype(np.float32)  # piper: 6 arm joints + finger 1 (fingers mirror)
        imgs = {k: d[f"obs/{c}"][:] for c, k in cams.items()}
        target = d["obs/joint_pos_target"][:, :dof]
        action = np.concatenate([target[1:], target[-1:]]).astype(np.float32)
        if args.robot == "piper":  # binary gripper command, not the finger target
            action[:, -1] = d["actions"][:, -1]
        if args.real_units:
            q, action = to_real(q), to_real(action)
        # The renderer can return a blank first frame right after a reset (<= 1 frame measured); drop it.
        first = next(t for t in range(len(q)) if imgs[next(iter(imgs))][t].std() >= 5)
        for t in range(first, len(q)):
            frame = {f"observation.images.{k}": v[t] for k, v in imgs.items()}
            ds.add_frame(frame | {"observation.state": q[t], "action": action[t], "task": TASKS["tube" if args.task == "tube" else args.robot]})
        ds.save_episode()
    ds.finalize()
print(f"{len(demos)} episodes -> {args.out}")
