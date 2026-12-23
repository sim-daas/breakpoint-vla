"""Record 1080p videos of a served policy in the SO-101 twin: front view and wrist POV, kept by outcome
(successes by default; failures for the baseline side of a camera-shift comparison).

The policy still sees its 320x240 front/wrist cameras; two extra 1920x1080 cameras at the same poses render
only for the video. Each env streams frames straight to ffmpeg (libx264: 16 NVENC sessions run out of memory), so nothing large sits in memory;
files of episodes not kept are deleted. Per kept episode: <tag>_front.mp4, <tag>_wrist.mp4, <tag>_pip.mp4
(front with the wrist view inset), <tag>_policy.mp4 (the policy's own 320x240 front | wrist) and, with --wide,
<tag>_wide.mp4. Videos are selected successes, not a success rate: report rates from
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
parser.add_argument("--hd", default="front,wrist", help="1080p views to record (front only fits PathTracing in 16 GB)")
parser.add_argument("--wide", default=None, help="add a 1080p wide shot: a WIDE name or 'eye_x,y,z:target_x,y,z' (env frame)")
parser.add_argument("--hide_sash", action="store_true", help="tube: hide the hood sash (for wide shots from outside)")
parser.add_argument("--env", type=int, default=None, help="keep only this env (paired runs: same seed, other policy)")
parser.add_argument("--task", choices=("stack", "tube"), default="stack")
parser.add_argument("--rendermode", default=None, help="RaytracedLighting | RealTimePathTracing | PathTracing (default: kit's)")
parser.add_argument("--pt_spp", type=int, default=16, help="PathTracing samples per pixel per frame")
parser.add_argument("--actions", default=None,
                    help="npz: if it exists, replay its seed + actions open-loop (no policy server, render-mode A/B); "
                         "else save the round of the first kept episode (all envs: num_envs=1 fails the tube task)")
parser.add_argument("--move", default=None, help="move the front camera: 'step:az_deg:height_m,...' (so101_twin/perturb.py)")
parser.add_argument("--slowmo", action="store_true", help="replay only: film the wide shot at every physics step (100 fps) for "
                    "real slow motion; writes <tag>_wide.mp4 of the saved env only")
parser.add_argument("--cam_prop", action="store_true", help="show a cube camera at the policy camera's pose (replay only)")
parser.add_argument("--rack_shift", default=None, help="tube: slide the target rack: 'start_step,steps,metres'")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import time  # noqa: E402

import carb  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import so101_twin  # noqa: E402,F401
from so101_twin.perturb import Perturb, camera_prop_cfg  # noqa: E402
from isaaclab_arena.policy.websocket_client import WebsocketClientPolicy  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from so101_twin.stack_env_cfg import WRIST_POS, WRIST_ROT, _camera  # noqa: E402

TASK_ID, TASK = {"stack": ("SO101-Stack-Joint-Pos-Visuomotor", "Put the red cube on the blue cube."),
                 "tube": ("SO101-Tube-Joint-Pos-Visuomotor", "Put the test tube into the other rack.")}[args.task]
REPLAY = np.load(args.actions) if args.actions and os.path.exists(args.actions) else None
if REPLAY is not None:
    args.num_envs, args.max_rounds, args.seed, args.keep = REPLAY["actions"].shape[1], 1, int(REPLAY["seed"]), "all"
settings = carb.settings.get_settings()
if args.rendermode:
    settings.set("/rtx/rendermode", args.rendermode)
    if args.rendermode == "PathTracing":
        settings.set("/rtx/pathtracing/spp", args.pt_spp)
        settings.set("/rtx/pathtracing/totalSpp", args.pt_spp)
print("rendermode:", settings.get("/rtx/rendermode"), flush=True)
W, H = 1920, 1080
# Wide shots (eye, look-at), env frame (picked 2026-12-22). front/top look in through the sash: use --hide_sash.
WIDE = {"inside": ((0.55, -0.5, 0.6), (0.15, 0.0, 0.0)), "front": ((0.95, 0.55, 0.45), (0.17, 0.0, 0.06)),
        "top": ((0.7, 0.0, 0.75), (0.2, 0.0, 0.0))}
SASH = [f"Hood/offset/lab/group_002/mesh_{i}" for i in (104, 108, 109)]  # handle bar, frame, glass
CAMS = {"front_cam": "front", "wrist_cam": "wrist"}

cfg = parse_env_cfg(TASK_ID, num_envs=args.num_envs)
az, dz = map(float, args.cam_view.split(","))
cfg.events.place_front_cam.params = {"azimuth_deg": az, "height": dz}
cfg.scene.front_hd = _camera("{ENV_REGEX_NS}/front_hd", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
cfg.scene.wrist_hd = _camera("{ENV_REGEX_NS}/Robot/gripper/wrist_hd", WRIST_POS, WRIST_ROT)
HD = [c for c in args.hd.split(",") if c] + (["wide"] if args.wide else [])
cfg.scene.wide_hd = _camera("{ENV_REGEX_NS}/wide_hd", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)) if args.wide else None
if "wrist" not in HD:
    cfg.scene.wrist_hd = None
if "front" not in HD:
    cfg.scene.front_hd = None
for cam in [getattr(cfg.scene, f"{c}_hd") for c in HD]:
    cam.height, cam.width = H, W
    cam.spawn.vertical_aperture = cam.spawn.horizontal_aperture * H / W  # same horizontal FOV, 16:9
    cam.spawn.clipping_range = (0.01, 30.0)
if args.cam_prop:
    assert REPLAY is not None, "--cam_prop would be visible to the policy: use it with --actions <saved episode>"
    cfg.scene.cam_prop = camera_prop_cfg()
if args.slowmo:
    assert REPLAY is not None and args.wide and not args.rack_shift
    cfg.sim.render_interval = 1
env = gym.make(TASK_ID, cfg=cfg).unwrapped
if args.hide_sash:
    from pxr import UsdGeom

    for i in range(args.num_envs):
        for path in SASH:
            prim = env.sim.stage.GetPrimAtPath(f"/World/envs/env_{i}/{path}")
            assert prim.IsValid(), f"no sash prim /World/envs/env_{i}/{path}"
            UsdGeom.Imageable(prim).MakeInvisible()
if args.wide:
    pose = WIDE.get(args.wide) or [tuple(map(float, v.split(","))) for v in args.wide.split(":")]  # or "x,y,z:x,y,z"
    eye, at = (torch.tensor([v], device=env.device) + env.scene.env_origins for v in pose)
    env.scene.sensors["wide_hd"].set_world_poses_from_view(eye, at)
perturb = Perturb(env, args.move, args.rack_shift, (az, dz))
client = None if REPLAY is not None else WebsocketClientPolicy(host="localhost", port=args.port)
os.makedirs(args.out_dir, exist_ok=True)


def encoder(path, size=(W, H), fps=args.fps):
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", path],
        stdin=subprocess.PIPE,
    )


def pip(tag):
    """Front view with the wrist view inset at a third of the width, bottom right."""
    base = os.path.join(args.out_dir, tag)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", f"{base}_front.mp4", "-i", f"{base}_wrist.mp4", "-filter_complex",
         "[1]scale=640:-2,pad=iw+8:ih+8:4:4:white[w];[0][w]overlay=W-w-24:H-h-24",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", f"{base}_pip.mp4"],
        check=True,
    )


if args.slowmo:
    film, substep, update = None, 0, env.scene.update

    def update_and_film(dt):
        """After each physics step: write its frame, then move the camera on to the next physics step's pose."""
        global substep
        update(dt)
        if film is not None:
            substep += 1
            img = env.scene.sensors["wide_hd"].data.output["rgb"][int(REPLAY["env"]), ..., :3]
            film.stdin.write(img.to(torch.uint8).cpu().numpy().tobytes())
            perturb.apply((substep + 1) / env.cfg.decimation - 1)

    env.scene.update = update_and_film

kept = 0
for r in range(args.max_rounds):
    seed = args.seed + r
    env.seed(seed)
    obs, _ = env.reset()
    n, max_steps = args.num_envs, env.max_episode_length
    tags = [f"seed{seed}_env{i}_az{az:g}_dz{dz:g}" for i in range(n)]
    pipes = {(i, c): encoder(os.path.join(args.out_dir, f"{tags[i]}_{c}.mp4")) for i in range(n) for c in HD}
    # What the policy sees: its 320x240 front | wrist images, side by side.
    pipes.update({(i, "policy"): encoder(os.path.join(args.out_dir, f"{tags[i]}_policy.mp4"), (640, 240)) for i in range(n)})
    done, success = np.zeros(n, bool), np.zeros(n, bool)
    taken, t0 = [], time.time()
    if args.slowmo:
        for (i, c), p in pipes.items():
            p.stdin.close(), p.wait()
            os.path.exists(p.args[-1]) and os.remove(p.args[-1])
        pipes = {}
        tag = tags[int(REPLAY["env"])]
        film = encoder(os.path.join(args.out_dir, f"{tag}_wide.mp4"), fps=args.fps * env.cfg.decimation)
    for t in range(max_steps if REPLAY is None else len(REPLAY["actions"])):
        if REPLAY is not None:
            chunk = REPLAY["actions"][t][:, None]
        elif t % args.exec_steps == 0:
            chunk = client.infer({
                "images": {k: obs["policy"][c].to(torch.uint8).cpu().numpy() for c, k in CAMS.items()},
                "state": obs["policy"]["joint_pos_abs"][:, :6].cpu().numpy(),
                "task": TASK,
            })["actions"]
        # Frames of the state the policy acts on; an ended env has already auto-reset, so it stops recording.
        frames = {c: env.scene.sensors[f"{c}_hd"].data.output["rgb"][..., :3].to(torch.uint8).cpu().numpy() for c in HD}
        frames["policy"] = torch.cat([obs["policy"][c] for c in CAMS], dim=2).to(torch.uint8).cpu().numpy()
        for i in np.flatnonzero(~done) if pipes else []:
            for c in frames:
                pipes[i, c].stdin.write(frames[c][i].tobytes())
        action = chunk[:, 0 if REPLAY is not None else t % args.exec_steps]
        taken.append(action)
        perturb.apply(t if not args.slowmo else t - 1 + 1 / env.cfg.decimation)
        obs, _, terminated, truncated, _ = env.step(torch.from_numpy(action).to(env.device))
        live = ~done
        success |= env.termination_manager.get_term("success").cpu().numpy() & live
        done |= (terminated | truncated).cpu().numpy() & live
        if done.all() or (REPLAY is not None and done[int(REPLAY["env"])]):
            break
    if args.slowmo:
        film.stdin.close(), film.wait()
        film = None
    print(f"{t + 1} steps, {(time.time() - t0) / (t + 1):.3f} s/step", flush=True)
    match = {"success": success, "failure": ~success, "all": np.ones(n, bool)}[args.keep]
    if args.env is not None:
        match = match & (np.arange(n) == args.env)
    if REPLAY is not None:
        match = np.arange(n) == int(REPLAY["env"])
        print(f"replay env {int(REPLAY['env'])}: success {bool(success[int(REPLAY['env'])])}", flush=True)
    keep = match & (np.cumsum(match) <= args.want - kept)
    for (i, c), p in pipes.items():
        p.stdin.close()
        p.wait()
        if not keep[i]:
            os.remove(os.path.join(args.out_dir, f"{tags[i]}_{c}.mp4"))
    for i in np.flatnonzero(keep) if {"front", "wrist"} <= set(HD) else []:
        pip(tags[i])
    if args.actions and REPLAY is None and keep.any():
        np.savez(args.actions, seed=seed, env=int(np.flatnonzero(keep)[0]), actions=np.stack(taken))
        args.actions = None  # save only the first kept episode
    kept += int(keep.sum())
    print(f"round {r} seed {seed}: {success.sum()}/{n} success, kept {kept}/{args.want} ({args.keep})", flush=True)
    if kept >= args.want:
        break

env.close()
app.close()
