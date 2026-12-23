"""Closed-loop eval of a served policy in a joint-position twin (PiPER or SO-101). Runs in env_arena,
with scripts/serve_policy.py running in env_lerobot.

Episodes run in rounds of --num_envs; round r is seeded with base + r (val base 1000, test base 0),
so every policy sees the same initial conditions. One CSV row per episode; `stage` is the furthest
subtask reached (none / grasp_1 / stack_1 / grasp_2 / success), the input to Phase 3 failure labels.

  python scripts/eval_sim.py --policy smolvla --ckpt 020000 --episodes 100 --seeds test --out outputs/eval/phase1.csv
  python scripts/eval_sim.py --robot so101 --cam_view 30,0.1 --policy act --out outputs/eval/so101.csv  # moved camera
"""

import argparse
import csv
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--robot", choices=("piper", "so101"), default="piper")
parser.add_argument("--task", choices=("stack", "tube"), default="stack", help="so101 task")
parser.add_argument("--cam_view", default=None, help="so101: front-camera viewpoint 'azimuth_deg,height_m'")
parser.add_argument("--policy", required=True, help="label, e.g. smolvla or act")
parser.add_argument("--ckpt", default="", help="label, e.g. the checkpoint step")
parser.add_argument("--run", default="", help="label, e.g. the training run name")
parser.add_argument("--condition", default=None, help="label; default 'nominal' or the camera view")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--num_envs", type=int, default=10)
parser.add_argument("--seeds", choices=("val", "test"), default="val")
parser.add_argument("--exec_steps", type=int, default=10, help="actions executed per predicted chunk")
parser.add_argument("--host", default="localhost")
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--out", required=True, help="CSV, appended to")
parser.add_argument("--gif", default=None, help="save env 0 of the first round")
parser.add_argument("--move", default=None, help="move the front camera: 'step:az_deg:height_m,...' (so101_twin/perturb.py)")
parser.add_argument("--rack_shift", default=None, help="tube: slide the target rack: 'start_step,steps,metres'")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless, args.enable_cameras = True, True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import piper_twin  # noqa: E402,F401
import so101_twin  # noqa: E402,F401
from so101_twin.perturb import Perturb  # noqa: E402
from isaaclab_arena.policy.websocket_client import WebsocketClientPolicy  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASKS = {  # instruction, subtask stages in order
    "piper": ("Stack the red cube on the blue cube, then the green cube on the red cube.", ("grasp_1", "stack_1", "grasp_2")),
    "so101": ("Put the red cube on the blue cube.", ("grasp_1",)),
    "so101_tube": ("Put the test tube into the other rack.", ("grasp_1",)),
}

TASK_ID, CAMS, DOF = {  # sim camera -> served image key, state dims
    "piper": ("IsaacContrib-Stack-Cube-Piper-Joint-Pos-Visuomotor", {"table_cam": "table_cam"}, 7),
    "so101": ("SO101-Stack-Joint-Pos-Visuomotor", {"front_cam": "front", "wrist_cam": "wrist"}, 6),
    "so101_tube": ("SO101-Tube-Joint-Pos-Visuomotor", {"front_cam": "front", "wrist_cam": "wrist"}, 6),
}[KEY := args.robot + ("_tube" if args.robot == "so101" and args.task == "tube" else "")]
cfg = parse_env_cfg(TASK_ID, num_envs=args.num_envs)
if args.cam_view:
    az, dz = map(float, args.cam_view.split(","))
    cfg.events.place_front_cam.params = {"azimuth_deg": az, "height": dz}
TASK, STAGES = TASKS[KEY]
condition = args.condition or (f"cam_az{az:g}_dz{dz:g}" if args.cam_view else "nominal")
env = gym.make(TASK_ID, cfg=cfg).unwrapped
perturb = Perturb(env, args.move, args.rack_shift)
client = WebsocketClientPolicy(host=args.host, port=args.port)
max_steps = env.max_episode_length
base = 1000 if args.seeds == "val" else 0

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
new_file = not os.path.exists(args.out)
with open(args.out, "a", newline="") as f:
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["run", "policy", "ckpt", "condition", "seed", "env", "success", "stage", "steps"])
    for r in range((args.episodes + args.num_envs - 1) // args.num_envs):
        seed = base + r
        env.seed(seed)
        obs, _ = env.reset()
        n = args.num_envs
        done = np.zeros(n, bool)
        success = np.zeros(n, bool)
        stage = np.zeros(n, int)  # index into ("none",) + STAGES + ("success",)
        steps = np.full(n, max_steps)
        frames = []
        for t in range(max_steps):
            if t % args.exec_steps == 0:
                chunk = client.infer(
                    {
                        "images": {k: obs["policy"][c].to(torch.uint8).cpu().numpy() for c, k in CAMS.items()},
                        "state": obs["policy"]["joint_pos_abs"][:, :DOF].cpu().numpy(),
                        "task": TASK,
                    }
                )["actions"]
            action = torch.from_numpy(chunk[:, t % args.exec_steps]).to(env.device)
            perturb.apply(t)
            obs, _, terminated, truncated, _ = env.step(action)
            live = ~done
            for i, name in enumerate(STAGES):  # subtasks happen in order; count the furthest reached
                hit = obs["subtask_terms"][name].cpu().numpy().astype(bool) & live & (stage == i)
                stage[hit] = i + 1
            # A dropped cube also terminates, so success comes from its own term.
            won = env.termination_manager.get_term("success").cpu().numpy() & live
            ended = (terminated | truncated).cpu().numpy() & live
            success[won] = True
            stage[won] = len(STAGES) + 1
            steps[ended] = t + 1
            done |= ended
            if args.gif and r == 0 and not done[0]:  # an ended env has already auto-reset
                views = [obs["policy"][c][0].to(torch.uint8).cpu().numpy() for c in CAMS]
                frames.append(Image.fromarray(np.concatenate(views, axis=1)))
            if done.all():
                break
        names = ("none",) + STAGES + ("success",)
        for i in range(min(n, args.episodes - r * n)):
            writer.writerow([args.run, args.policy, args.ckpt, condition, seed, i, int(success[i]), names[stage[i]], steps[i]])
        f.flush()
        print(f"round {r} seed {seed}: {success.sum()}/{n} success", flush=True)
        if frames:
            frames[0].save(args.gif, save_all=True, append_images=frames[1::2], duration=100, loop=0)

env.close()
app.close()
