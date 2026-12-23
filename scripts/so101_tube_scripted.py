"""Scripted SO-101 test-tube transfer (Mimic source demos, and the pre-training feasibility test): pick the tube
top-down out of the source rack, lift it clear, drop it into a random slot of the target rack.

Prints the success rate and, per failure, the stage it stopped at. --noise adds a uniform xy error to the drop
point (hole-tolerance check, like the 2026-12-12 cube grasp sweep).
Runs in env_arena:  SO101_LAB=0 python scripts/so101_tube_scripted.py --num_demos 20 --dataset_file datasets/so101_tube_src.hdf5
"""

import argparse
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="SO101-Tube-IK-Abs-Visuomotor")
parser.add_argument("--num_demos", type=int, default=20)
parser.add_argument("--max_tries", type=int, default=None, help="stop after this many attempts (default 2x num_demos)")
parser.add_argument("--dataset_file", default=None, help="record successful demos here (hdf5)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--open", type=float, default=0.6, help="gripper closedness while approaching (0 = fully open)")
parser.add_argument("--shut", type=float, default=1.1,
                    help="closedness when gripping: 1.0 is joint 0 rad, where the jaws still stand ~13 mm apart above "
                         "the fingertips; 1.1 drives the jaw to its -0.175 rad limit so it keeps squeezing the tube")
parser.add_argument("--grip_depth", default="0.05", help="TCP below the tube top at the grasp [m]")
parser.add_argument("--shift", default="0.015",
                    help="TCP offset [m] from the tube axis along the closing axis (towards the moving jaw), so the tube "
                         "sits against the fixed jaw: the TCP is 25 mm off the fixed jaw, tuned for 4 cm cubes")
parser.add_argument("--release_z", type=float, default=None,
                    help="tube-bottom height at release [m]; default just inside the top-plate hole")
parser.add_argument("--noise", type=float, default=0.0, help="uniform xy error [m] on the drop point")
parser.add_argument("--gif", default=None, help="save the first attempt, front | wrist side by side")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
# Cameras only feed --gif, --dataset_file and TUBE_DEBUG renders; without them a try runs several times faster
# (no rendering each step, no rendering kit at startup). Physics is identical.
CAMERAS = bool(args.gif or args.dataset_file or os.environ.get("TUBE_DEBUG"))
args.enable_cameras = CAMERAS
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
from so101_twin.tube_env_cfg import PLATES, RACK_H, TUBE_L, hole_positions, rack_frame  # noqa: E402

OPEN, SHUT = args.open, args.shut
# Comma lists sweep a grid, one (shift, depth) pair per try, cycling.
GRID = [(float(s), float(d)) for s in args.shift.split(",") for d in args.grip_depth.split(",")]
CLEAR = 0.018  # tube bottom above the rack top while carrying (the arm lags and the tube slips a few mm)

cfg = parse_env_cfg(args.task, num_envs=1)
cfg.seed = args.seed
cfg.terminations.time_out = None
if not CAMERAS:
    cfg.scene.front_cam = cfg.scene.wrist_cam = None
    cfg.observations.policy.front_cam = cfg.observations.policy.wrist_cam = None
    cfg.events.place_front_cam = None
    cfg.image_obs_list = []
    cfg.num_rerenders_on_reset = 0
success = cfg.terminations.success
cfg.terminations.success = None
if args.dataset_file:
    cfg.recorders = ActionStateRecorderManagerCfg()
    out_dir, out_name = os.path.split(os.path.abspath(args.dataset_file))
    cfg.recorders.dataset_export_dir_path, cfg.recorders.dataset_filename = out_dir, os.path.splitext(out_name)[0]
    cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
if os.environ.get("TUBE_DEBUG"):
    from so101_twin.stack_env_cfg import _camera

    cfg.scene.dbg_cam = _camera("{ENV_REGEX_NS}/dbg_cam", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    cfg.scene.dbg_cam.height, cfg.scene.dbg_cam.width = 480, 640
env = gym.make(args.task, cfg=cfg).unwrapped
dev = env.device
frames, cmd = [], {}


def rel(name):
    return env.scene[name].data.root_pos_w.torch[0] - env.scene.env_origins[0]


def closing_angle(rack):
    """Jaw closing axis along the rack's local x (across the hole row), of the two signs the one nearest radial."""
    pos, rot = rack_frame(env, rack)
    a = math.atan2(float(rot[0, 1, 0]), float(rot[0, 0, 0]))
    radial = math.atan2(float(pos[0, 1]), float(pos[0, 0]))
    return min((a, a + math.pi), key=lambda b: abs(math.remainder(b - radial, 2 * math.pi)))


def action(pos, angle, grip):
    """TCP at env-frame `pos`, fingers down, closing axis at `angle` -> IK-Abs action in the base frame."""
    c, s = math.cos(angle), math.sin(angle)
    rot = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev)
    r = env.scene["robot"].data
    t_b, r_b = r.root_pos_w.torch[0] - env.scene.env_origins[0], M.matrix_from_quat(r.root_quat_w.torch[:1])[0]
    quat_b = M.quat_from_matrix((r_b.T @ rot).unsqueeze(0))[0]
    return torch.cat([r_b.T @ (pos - t_b), quat_b, torch.tensor([grip], device=dev)]).unsqueeze(0)


def go(target, angle, grip, steps):
    start = cmd.get("pos", target)
    for i in range(1, steps + 1):
        cmd["pos"] = start + (target - start) * i / steps
        obs, *_ = env.step(action(cmd["pos"], angle, grip))
        if args.gif:
            front, wrist = (obs["policy"][k][0].to(torch.uint8).cpu().numpy() for k in ("front_cam", "wrist_cam"))
            frames.append(Image.fromarray(np.concatenate([front, wrist], axis=1)))
    if os.environ.get("TUBE_DEBUG"):
        print(f"  go -> {target.cpu().numpy().round(3)} grip {grip}: tcp {tcp().cpu().numpy().round(3)} "
              f"tube {rel('tube').cpu().numpy().round(3)} gz {gz().cpu().numpy().round(2)} q {env.scene['robot'].data.joint_pos.torch[0].cpu().numpy().round(2)}")


def gz():
    """Gripper-link z axis in the world (fingers point along -z): (0, 0, 1) when top-down."""
    r = env.scene["robot"]
    q = r.data.body_quat_w.torch[0, r.find_bodies("gripper")[0][0]]
    return M.matrix_from_quat(q.unsqueeze(0))[0, :, 2]


def bottom():
    """Tube bottom centre, env frame."""
    t = env.scene["tube"].data
    return rel("tube") - M.matrix_from_quat(t.root_quat_w.torch[:1])[0, :, 2] * TUBE_L / 2


def tcp():
    return env.scene["ee_frame"].data.target_pos_w.torch[0, 0] - env.scene.env_origins[0]


def snap(at, tag, angle):
    """Close-up of the jaw around `at`, viewed across the closing axis, and from above (debug)."""
    o = env.scene.env_origins[:1]
    side = torch.tensor((-math.sin(angle), math.cos(angle), 0.0), device=dev)
    for k, off in enumerate((0.10 * side + torch.tensor((0.0, 0.0, 0.01), device=dev),
                             torch.tensor((0.002, 0.0, 0.16), device=dev))):
        eye = at + off
        env.scene.sensors["dbg_cam"].set_world_poses_from_view(eye.unsqueeze(0) + o, at.unsqueeze(0) + o)
        for _ in range(3):
            env.sim.render()
        env.scene.sensors["dbg_cam"].update(0.0, force_recompute=True)
        img = env.scene.sensors["dbg_cam"].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
        Image.fromarray(img).save(f"outputs/tube_test/dbg_{tag}_{k}.png")


snap.n = 0


tilt = {"deg": float("nan")}


def demo(shift, depth):
    """Returns the stage reached: 'ok' or where it failed."""
    cmd.clear()
    cmd["pos"] = tcp()
    a, t = closing_angle("rack_src"), rel("tube")
    grasp = t + torch.tensor((shift * math.cos(a), shift * math.sin(a), TUBE_L / 2 - depth), device=dev)
    up = lambda p, z: torch.tensor((float(p[0]), float(p[1]), z), device=dev)  # noqa: E731
    carry_z = RACK_H + CLEAR + (TUBE_L - depth)
    go(up(grasp, float(grasp[2]) + 0.04), a, OPEN, 40)
    go(grasp, a, OPEN, 25)
    if os.environ.get("TUBE_DEBUG"):
        snap(grasp, "1open", a)
    go(grasp, a, SHUT, 20)
    if os.environ.get("TUBE_DEBUG"):
        snap(grasp, "2shut", a)
    go(up(grasp, carry_z), a, SHUT, 30)
    go(cmd["pos"], a, SHUT, 10)  # settle
    if os.environ.get("TUBE_DEBUG"):
        snap(grasp, "3lift", a)
    if rel("tube")[2] - TUBE_L / 2 < RACK_H:  # tube bottom not clear of the source rack
        return "grasp", float((tcp() - grasp).norm())
    b = closing_angle("rack_dst")
    hole = hole_positions(env, "rack_dst")[0, torch.randint(0, 5, (1,)).item()]
    hole[:2] += (torch.rand(2, device=dev) * 2 - 1) * args.noise
    held = float(tcp()[2] - bottom()[2])  # TCP height above the tube bottom, as held
    # The tube hangs off the fixed jaw, not at the TCP, and may tilt in the grip: aim the tube bottom at the hole,
    # correcting the TCP target from the measured bottom position after each settle.
    target = up(hole, carry_z)
    go(target, b, SHUT, 40)
    for _ in range(5):
        go(target, b, SHUT, 15)
        err = hole[:2] - bottom()[:2]
        target[:2] += err
    reach = float(err.norm())
    tilt["deg"] = math.degrees(math.acos(min(1.0, float(M.matrix_from_quat(env.scene["tube"].data.root_quat_w.torch[:1])[0, 2, 2]))))
    # Tube axis in the gripper link frame (x: fixed -> moving jaw, y: along the jaw face, z: up the fingers)
    rb = env.scene["robot"]
    rg = M.matrix_from_quat(rb.data.body_quat_w.torch[:1, rb.find_bodies("gripper")[0][0]])[0]
    tilt["grip"] = (rg.T @ M.matrix_from_quat(env.scene["tube"].data.root_quat_w.torch[:1])[0, :, 2]).cpu().numpy().round(2)
    tilt["gz"] = gz().cpu().numpy().round(2)
    if os.environ.get("TUBE_DEBUG"):
        snap(up(hole, 0.06), "4above", b)
    # Lower until the tube bottom is just inside the top-plate hole, then let go: the two hole plates guide it
    # down upright (it tilts 10-20 deg in the jaw, too much to push it all the way down).
    # The arm's tracking error changes as it descends (~7 mm): re-aim with the tube bottom just above the rack.
    target = up(target, RACK_H + 0.004 + held)
    go(target, b, SHUT, 25)
    for _ in range(5):
        go(target, b, SHUT, 12)
        err = hole[:2] - bottom()[:2]
        target[:2] += err
    reach = float(err.norm())
    go(up(target, (PLATES[1][0] if args.release_z is None else args.release_z) + held), b, SHUT, 20)
    go(cmd["pos"], b, SHUT, 15)  # settle
    if os.environ.get("TUBE_DEBUG"):
        snap(up(hole, 0.04), "5drop", b)
    go(cmd["pos"], b, OPEN, 15)
    go(cmd["pos"], b, OPEN, 15)  # let it fall and settle before the jaw moves away
    go(up(hole, carry_z), b, OPEN, 20)
    for _ in range(10):
        go(cmd["pos"], b, OPEN, 1)
        if not bool(success.func(env, **success.params)[0]):
            return "place", reach
    return "ok", reach


env.reset()
ok = tries = 0
stats = {}
while ok < args.num_demos and tries < (args.max_tries or 2 * args.num_demos):
    tries += 1
    shift, depth = GRID[(tries - 1) % len(GRID)]
    stage, err = demo(shift, depth)
    stats[stage] = stats.get(stage, 0) + 1
    if frames:
        frames[0].save(args.gif, save_all=True, append_images=frames[1::2], duration=100, loop=0)
        frames.clear()
        args.gif = None
    if stage == "ok" and args.dataset_file:
        env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
        env.recorder_manager.set_success_to_episodes([0], torch.tensor([[True]], device=dev))
        env.recorder_manager.export_episodes([0])
    ok += stage == "ok"
    t = rel("tube")
    # Final tube axis in the target rack frame (x across the row, y along it): which way it leans.
    _, rr = rack_frame(env, "rack_dst")
    ax = (rr[0].T @ M.matrix_from_quat(env.scene["tube"].data.root_quat_w.torch[:1])[0, :, 2]).cpu().numpy().round(2)
    print(f"  final axis in rack frame {ax}, bottom {bottom().cpu().numpy().round(3)}")
    print(f"try {tries} shift {shift} depth {depth}: {stage} (err {err * 1000:.1f} mm, tilt {tilt['deg']:.1f} deg, axis in gripper {tilt.get('grip')}, gripper z {tilt.get('gz')}, tube at {t.cpu().numpy().round(3)}); ok {ok}/{tries}",
          flush=True)
    if args.dataset_file:
        env.recorder_manager.reset()
    env.reset()

print(f"RESULT success {ok}/{tries} stages {stats}", flush=True)
env.close()
app.close()
