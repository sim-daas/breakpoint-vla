"""Record 1080p videos of a served policy in the SO-101 twin: front view and wrist POV, kept by outcome
(successes by default; failures for the baseline side of a camera-shift comparison).

The policy still sees its 320x240 front/wrist cameras; two extra 1920x1080 cameras at the same poses render
only for the video. Each env streams frames straight to ffmpeg (NVENC), so nothing large sits in memory;
files of episodes not kept are deleted. Per kept episode: <tag>_front.mp4, <tag>_wrist.mp4 and <tag>_pip.mp4
(front with the wrist view inset). Videos are selected successes, not a success rate: report rates from
eval_sim.py. Runs in env_arena, with scripts/serve_policy.py running in env_lerobot.

  python scripts/record_video.py --want 3 --cam_view 30,0 --out_dir outputs/videos/act_fixed_az30
"""

import argparse
import os
import subprocess

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--want", type=int, default=3, help="episodes to keep")
parser.add_argument("--keep", choices=("success", "failure", "all"), default="success")
parser.add_argument("--max_rounds", type=int, default=10)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--seed", type=int, default=0, help="round r uses seed + r; 0 = the test seeds")
parser.add_argument("--cam_view", default="0,0", help="front-camera viewpoint 'azimuth_deg,height_m'")
parser.add_argument("--exec_steps", type=int, default=20)
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--fps", type=int, default=20, help="env step rate (sim dt 0.01 x decimation 5)")
parser.add_argument("--out_dir", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import so101_twin  # noqa: E402,F401
from isaaclab_arena.policy.websocket_client import WebsocketClientPolicy  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from so101_twin.stack_env_cfg import WRIST_POS, WRIST_ROT, _camera  # noqa: E402

TASK_ID, TASK = "SO101-Stack-Joint-Pos-Visuomotor", "Put the red cube on the blue cube."
W, H = 1920, 1080
CAMS = {"front_cam": "front", "wrist_cam": "wrist"}

cfg = parse_env_cfg(TASK_ID, num_envs=args.num_envs)
az, dz = map(float, args.cam_view.split(","))
cfg.events.place_front_cam.params = {"azimuth_deg": az, "height": dz}
cfg.scene.front_hd = _camera("{ENV_REGEX_NS}/front_hd", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
cfg.scene.wrist_hd = _camera("{ENV_REGEX_NS}/Robot/gripper/wrist_hd", WRIST_POS, WRIST_ROT)
for cam in (cfg.scene.front_hd, cfg.scene.wrist_hd):
    cam.height, cam.width = H, W
    cam.spawn.vertical_aperture = cam.spawn.horizontal_aperture * H / W  # same horizontal FOV, 16:9
env = gym.make(TASK_ID, cfg=cfg).unwrapped
client = WebsocketClientPolicy(host="localhost", port=args.port)
os.makedirs(args.out_dir, exist_ok=True)


def encoder(path):
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(args.fps), "-i", "-", "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "20", "-pix_fmt", "yuv420p", path],
        stdin=subprocess.PIPE,
    )


def pip(tag):
    """Front view with the wrist view inset at a third of the width, bottom right."""
    base = os.path.join(args.out_dir, tag)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", f"{base}_front.mp4", "-i", f"{base}_wrist.mp4", "-filter_complex",
         "[1]scale=640:-2,pad=iw+8:ih+8:4:4:white[w];[0][w]overlay=W-w-24:H-h-24",
         "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "20", f"{base}_pip.mp4"],
        check=True,
    )


kept = 0
for r in range(args.max_rounds):
    seed = args.seed + r
    env.seed(seed)
    obs, _ = env.reset()
    n, max_steps = args.num_envs, env.max_episode_length
    tags = [f"seed{seed}_env{i}_az{az:g}_dz{dz:g}" for i in range(n)]
    pipes = {(i, c): encoder(os.path.join(args.out_dir, f"{tags[i]}_{c}.mp4")) for i in range(n) for c in ("front", "wrist")}
    done, success = np.zeros(n, bool), np.zeros(n, bool)
    for t in range(max_steps):
        if t % args.exec_steps == 0:
            chunk = client.infer({
                "images": {k: obs["policy"][c].to(torch.uint8).cpu().numpy() for c, k in CAMS.items()},
                "state": obs["policy"]["joint_pos_abs"][:, :6].cpu().numpy(),
                "task": TASK,
            })["actions"]
        # Frames of the state the policy acts on; an ended env has already auto-reset, so it stops recording.
        frames = {c: env.scene.sensors[f"{c}_hd"].data.output["rgb"][..., :3].to(torch.uint8).cpu().numpy() for c in ("front", "wrist")}
        for i in np.flatnonzero(~done):
            for c in ("front", "wrist"):
                pipes[i, c].stdin.write(frames[c][i].tobytes())
        obs, _, terminated, truncated, _ = env.step(torch.from_numpy(chunk[:, t % args.exec_steps]).to(env.device))
        live = ~done
        success |= env.termination_manager.get_term("success").cpu().numpy() & live
        done |= (terminated | truncated).cpu().numpy() & live
        if done.all():
            break
    match = {"success": success, "failure": ~success, "all": np.ones(n, bool)}[args.keep]
    keep = match & (np.cumsum(match) <= args.want - kept)
    for (i, c), p in pipes.items():
        p.stdin.close()
        p.wait()
        if not keep[i]:
            os.remove(os.path.join(args.out_dir, f"{tags[i]}_{c}.mp4"))
    for i in np.flatnonzero(keep):
        pip(tags[i])
    kept += int(keep.sum())
    print(f"round {r} seed {seed}: {success.sum()}/{n} success, kept {kept}/{args.want} ({args.keep})", flush=True)
    if kept >= args.want:
        break

env.close()
app.close()
