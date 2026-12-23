"""Mid-episode perturbations for the demos, shared by scripts/eval_sim.py and scripts/record_video.py.

  --move "100:0:0,160:30:0"   front-camera keyframes step:azimuth_deg:height_m, smoothstep in between, held outside
  --rack_shift 130,20,0.04    slide the target rack along x by 4 cm over 20 steps from step 130, towards the far
                              side of its reset range
Call `apply(t)` right before env.step(t): the step renders the moved camera, so the policy sees it on its next query.
"""

import math
import os

import torch

import isaaclab.utils.math as M

from .stack_env_cfg import FRONT_TARGET, orbit_eye, set_front_cam

PROP_USD = os.path.join(os.path.dirname(__file__), "..", "assets", "generated", "camera_prop.usd")
RACK_X_MID = 0.155  # middle of the target rack's reset range (tube_env_cfg reset_tube_scene)


def smooth(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


def camera_at(keys, t):
    """(azimuth_deg, height_m) at step t."""
    if t <= keys[0][0]:
        return keys[0][1:]
    for (t0, a0, h0), (t1, a1, h1) in zip(keys, keys[1:]):
        if t <= t1:
            s = smooth((t - t0) / (t1 - t0))
            return a0 + s * (a1 - a0), h0 + s * (h1 - h0)
    return keys[-1][1:]


def parse_move(text):
    return [tuple(float(v) for v in k.split(":")) for k in text.split(",")]


def build_camera_prop(path=PROP_USD):
    """A 5 cm cube camera, visual only (no colliders, kinematic). Lens along -z, up +y, like the camera it stands for.
    For hero shots of a replayed episode: the policy cameras would see it, so do not use it while a policy runs."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    os.makedirs(os.path.dirname(path), exist_ok=True)
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/CameraProp")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(0.1)

    def look(name, rgb, rough, metal=0.0, glow=None):
        m = UsdShade.Material.Define(stage, f"/CameraProp/{name}")
        sh = UsdShade.Shader.Define(stage, f"/CameraProp/{name}/shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        if glow:
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*glow))
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return m

    shell, dark = look("shell", (0.055, 0.052, 0.050), 0.38), look("dark", (0.03, 0.03, 0.03), 0.35)
    ring, glass = look("ring", (0.75, 0.72, 0.64), 0.3, 1.0), look("glass", (0.02, 0.015, 0.03), 0.03)
    tally = look("tally", (0.6, 0.02, 0.08), 0.4, glow=(1.6, 0.03, 0.12))

    def bind(prim, m):
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(m)

    def box(name, size, pos, m):
        c = UsdGeom.Cube.Define(stage, f"/CameraProp/{name}")
        c.CreateSizeAttr(1.0)
        c.AddTranslateOp().Set(Gf.Vec3d(*pos))
        c.AddScaleOp().Set(Gf.Vec3f(*size))
        bind(c, m)

    def tube(name, radius, height, pos, m):
        c = UsdGeom.Cylinder.Define(stage, f"/CameraProp/{name}")
        c.CreateRadiusAttr(radius)
        c.CreateHeightAttr(height)
        c.CreateAxisAttr("Z")
        c.AddTranslateOp().Set(Gf.Vec3d(*pos))
        bind(c, m)

    box("body", (0.050, 0.050, 0.044), (0, 0, 0.004), shell)
    box("face", (0.046, 0.046, 0.004), (0, 0, -0.019), dark)
    box("back", (0.042, 0.042, 0.004), (0, 0, 0.027), dark)
    box("foot", (0.020, 0.006, 0.020), (0, -0.028, 0.004), dark)
    tube("barrel", 0.017, 0.016, (0, 0, -0.028), dark)
    tube("rim", 0.0185, 0.004, (0, 0, -0.037), ring)
    tube("lens", 0.0135, 0.002, (0, 0, -0.0395), glass)
    tube("tally_light", 0.0028, 0.002, (0.017, 0.017, -0.0215), tally)
    stage.GetRootLayer().Save()


def camera_prop_cfg():
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg

    if not os.path.exists(PROP_USD):
        build_camera_prop()
    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/CameraProp", spawn=sim_utils.UsdFileCfg(usd_path=PROP_USD),
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(0.406, 0.245, 0.42)))


class Perturb:
    def __init__(self, env, move=None, rack_shift=None, cam_view=(0.0, 0.0)):
        self.env, self.view = env, cam_view
        self.keys = parse_move(move) if move else None
        self.rack = tuple(float(v) for v in rack_shift.split(",")) if rack_shift else None

    def apply(self, t):
        env, n = self.env, self.env.num_envs
        ids = torch.arange(n, device=env.device)
        if self.keys:
            az, dz = camera_at(self.keys, t + 1)
            full = lambda v: torch.full((n,), float(v), device=env.device)  # noqa: E731
            set_front_cam(env, ids, full(math.radians(az)), full(dz), torch.zeros(n, 3, device=env.device))
        if "cam_prop" in env.scene.rigid_objects:  # the visible camera sits exactly where the policy's camera is
            az, dz = camera_at(self.keys, t + 1) if self.keys else self.view
            full = lambda v: torch.full((n,), float(v), device=env.device)  # noqa: E731
            eye = orbit_eye(full(math.radians(az)), full(dz))
            at = torch.tensor(FRONT_TARGET, device=env.device).expand(n, 3)
            rot = M.quat_from_matrix(M.create_rotation_matrix_from_view(eye, at, "Z", device=env.device))
            env.scene["cam_prop"].write_root_pose_to_sim_index(
                root_pose=torch.cat([eye + env.scene.env_origins, rot], -1), env_ids=ids)
        if self.rack:
            start, steps, dist = self.rack
            if t == int(start):
                d = env.scene["rack_dst"].data
                self.pose0 = torch.cat([d.root_pos_w.torch, d.root_quat_w.torch], -1).clone()
                x = self.pose0[:, 0] - env.scene.env_origins[:, 0]
                self.sign = torch.where(x < RACK_X_MID, 1.0, -1.0)
            if start <= t <= start + steps:
                pose = self.pose0.clone()
                pose[:, 0] += self.sign * dist * smooth((t - start) / steps)
                env.scene["rack_dst"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
                env.scene["rack_dst"].write_root_velocity_to_sim_index(
                    root_velocity=torch.zeros(n, 6, device=env.device), env_ids=ids)


if __name__ == "__main__":
    k = parse_move("100:0:0,160:30:0")
    assert camera_at(k, 0) == (0, 0) and camera_at(k, 130) == (15, 0) and camera_at(k, 999) == (30, 0)
