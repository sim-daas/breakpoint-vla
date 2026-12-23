"""SO-101 test-tube transfer in the LabUtopia lab_084 fume hood: pick a tube out of a source rack and drop it
upright into a slot of a target rack. Built on the cube-stack env (same robot, IK, cameras, camera DR).

Geometry (2026-12-20): a box-built rack sized from the LabUtopia rack at 1.2x in plan / 0.35x in height (5 holes,
28 mm pitch, 24.7 mm square holes, 3.6 cm tall; the boxes are the visual and the collision); tube 16 x 100 mm (a 13 mm tube slipped out of the jaw; the bigger rack gives the clearance instead). With the 5.2 cm rack and 115 mm tube the carry height put wrist_flex at its limit and
pitched the gripper (and so the tube) 11-28 deg off vertical. Rack and tube shrink together: the tube must stand ~6.5 cm
proud so the fingertips clear the rack at the grasp. Collision: one box per plate segment (24.7 mm square holes; wider in
the top plate), since a convex hull would close the holes. Tubes rest on the worktop through the
rack, as in a real rack.

SO101_LAB=0 skips the hood backdrop (visual only, no physics; `build_hood_usd`).
"""

import math
import os

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as M
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from isaaclab_tasks.contrib.stack import mdp

from .stack_env_cfg import CAM_DR, SO101StackIKAbsEnvCfg, randomize_front_cam

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LABUTOPIA = os.path.join(ROOT, "assets", "labutopia")
RACK_USD = os.path.join(ROOT, "assets", "generated", "tube_rack.usd")
LAB_ANCHOR = (11.03, -0.65, 1.285)  # lab-frame point on the robot base: 3 cm off the hood's back wall

# Rack frame: origin on the worktop under the middle hole; holes in a row along local y, local x across the row.
PITCH = 0.02808
HOLES_Y = tuple((k - 2) * PITCH for k in range(5))
# Collision hole (x across the row, y along it) per plate. Lower plate: 24.7 mm square, as the visual holes. Top plate
# wider (31 x 25 mm, the row pitch caps y) so a slightly tilted tube still enters; the lower plate then stands it up.
HOLES = ((0.0247, 0.0247), (0.031, 0.0252))
RACK_HX, RACK_HY, RACK_H = 0.0375, 0.0939, 0.0364  # half-width, half-length, height
PLATES = ((0.0168, 0.0189), (0.0322, 0.0343))  # z ranges of the two hole plates (0.5x-height values x 0.7)
# Funnel (2026-12-20): 45 deg chamfer ridges on the walls between holes, along the row (the tight axis), so a tube
# landing on a ridge slides into the nearer hole (any target hole counts); lower plate also chamfered across the row.
# Details in build_rack_usd.
# Without it a +-3 mm drop error gave 13/20, +-5 mm 6/20. Rack friction 0.2 (smooth plastic) so the tube slides.
FUNNEL, RACK_FRICTION = 0.006, 0.2
TUBE_R, TUBE_L = 0.008, 0.100


def build_rack_usd(path=RACK_USD):
    """Kinematic rack built from boxes that are both the visual and the collision (what you see is what collides).
    2026-12-20: the LabUtopia mesh used before has 6 round holes, half a pitch off these 5 collision holes, so tubes
    looked like they went through solid plastic."""
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    os.makedirs(os.path.dirname(path), exist_ok=True)
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Rack")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(True)

    boxes, wall = [], 0.004
    for (z0, z1), (hx, hy) in zip(PLATES, HOLES):
        hx, hy, y_in = hx / 2, hy / 2, RACK_HY - wall
        boxes += [((hx, RACK_HX), (-y_in, y_in), (z0, z1)), ((-RACK_HX, -hx), (-y_in, y_in), (z0, z1))]
        edges = [-y_in] + [e for y in HOLES_Y for e in (y - hy, y + hy)] + [y_in]
        boxes += [((-hx, hx), (edges[i], edges[i + 1]), (z0, z1)) for i in range(0, len(edges), 2)]
    boxes += [((-RACK_HX, RACK_HX), ys, (0.0, RACK_H)) for ys in ((RACK_HY - wall, RACK_HY), (-RACK_HY, -RACK_HY + wall))]
    # Funnel slabs: (centre, size, rotation about x, rotation about y), 2 mm thick, top face on the 45 deg slope.
    # Top plate: chamfer ridges along the row only. No slabs across it: the jaw closes along rack x and its fingertips
    # sit in the wide top hole beside the tube (x walls there broke the grasp and the place, 2/20); across the row the
    # 31 mm hole already gives +-7.5 mm. Lower plate: chamfers both ways, so a tube that enters the wide top hole
    # off-centre is led into the 20.6 mm lower hole instead of catching on it and leaning over (fingertips stay
    # ~5 mm above these at the grasp).
    slabs, t, c = [], 0.002, math.sqrt(0.5)
    y_in = RACK_HY - wall
    for (z0, ztop), (hx, hy), across in zip(PLATES, HOLES, (True, False)):
        hx, hy = hx / 2, hy / 2
        if across:
            for sg in (1.0, -1.0):
                mx, mz = sg * (hx + FUNNEL / 2), ztop + FUNNEL / 2
                slabs.append(((mx + sg * c * t / 2, 0.0, mz - c * t / 2), (FUNNEL / c, 2 * y_in, t), 0.0, -45.0 * sg))
        edges = [-y_in] + [e for y in HOLES_Y for e in (y - hy, y + hy)] + [y_in]
        for i in range(0, len(edges), 2):  # chamfer each wall from both hole edges up to its middle
            y0, y1 = edges[i], edges[i + 1]
            rise = min(FUNNEL, (y1 - y0) / 2)
            for ye, sg in ((y0, 1.0), (y1, -1.0)):
                if abs(abs(ye) - y_in) < 1e-6:
                    continue  # end wall, no hole on that side
                my, mz = ye + sg * rise / 2, ztop + rise / 2
                slabs.append(((0.0, my + sg * c * t / 2, mz - c * t / 2), (2 * hx, rise / c, t), 45.0 * sg, 0.0))

    mat = UsdShade.Material.Define(stage, "/Rack/physics_material")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(RACK_FRICTION)
    pm.CreateDynamicFrictionAttr(RACK_FRICTION)
    pm.CreateRestitutionAttr(0.0)
    look = UsdShade.Material.Define(stage, "/Rack/look")  # off-white polypropylene
    sh = UsdShade.Shader.Define(stage, "/Rack/look/shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.86, 0.87, 0.88))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    look.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")

    def collider(cube):
        cube.CreateSizeAttr(1.0)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(look)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        col = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
        col.CreateContactOffsetAttr(0.001)
        col.CreateRestOffsetAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")

    for i, ((x0, x1), (y0, y1), (z0, z1)) in enumerate(boxes):
        cube = UsdGeom.Cube.Define(stage, f"/Rack/collision/box{i}")
        cube.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
        cube.AddScaleOp().Set(Gf.Vec3f(x1 - x0, y1 - y0, z1 - z0))
        collider(cube)
    for i, (ctr, size, rx, ry) in enumerate(slabs):
        cube = UsdGeom.Cube.Define(stage, f"/Rack/collision/funnel{i}")
        cube.AddTranslateOp().Set(Gf.Vec3d(*ctr))
        cube.AddRotateXYZOp().Set(Gf.Vec3f(rx, ry, 0.0))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        collider(cube)
    stage.Save()
    return path


# V-groove pad on the fixed jaw (sim-only part, 2026-12-20, option 3): two 2 mm plates at +-45 deg about the finger
# axis, so the tube sits on two contact lines and cannot pivot about one pinch line. Gripper link frame: fingers
# along -z, fixed-jaw inner face at x = -0.009, jaw centre y = -0.005, fingertips end at z = -0.105.
# Apex 2 mm inside the face: a 16 mm tube then sits with its axis at x ~0 and clears the flat face by ~1 mm.
VPAD_APEX, VPAD_ARM, VPAD_T, VPAD_Z = (-0.011, -0.005), 0.014, 0.002, (-0.098, -0.045)


def add_vpad(gripper_path):
    """Add the V-groove pad colliders under the robot's gripper (fixed jaw) link prim."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    import isaaclab.sim.utils as su

    stage = su.get_current_stage()
    (ax, ay), (z0, z1), c = VPAD_APEX, VPAD_Z, math.sqrt(0.5)
    for k, sgn in enumerate((1.0, -1.0)):
        d, out = (c, sgn * c), (-c, sgn * c)  # arm direction from the apex; outward normal (away from the groove)
        cube = UsdGeom.Cube.Define(stage, f"{gripper_path}/vpad/arm{k}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(ax + d[0] * VPAD_ARM / 2 + out[0] * VPAD_T / 2,
                                           ay + d[1] * VPAD_ARM / 2 + out[1] * VPAD_T / 2, (z0 + z1) / 2))
        cube.AddRotateZOp().Set(sgn * 45.0)
        cube.AddScaleOp().Set(Gf.Vec3f(VPAD_ARM, VPAD_T, z1 - z0))
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.25, 0.25)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        col = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
        col.CreateContactOffsetAttr(0.001)
        col.CreateRestOffsetAttr(0.0)


def spawn_robot_with_vpad(prim_path, cfg, *args, **kwargs):
    """The stock SO-101 USD spawn, then the V-groove pad on every spawned robot's fixed jaw."""
    import isaaclab.sim.utils as su
    from isaaclab.sim.spawners.from_files import spawn_from_usd

    prim = spawn_from_usd(prim_path, cfg, *args, **kwargs)
    for p in su.find_matching_prim_paths(prim_path + "/gripper"):
        add_vpad(p)
    return prim


HOOD_USD = os.path.join(ROOT, "assets", "generated", "hood_084.usd")
# Presentation lights (2026-12-20 sweep, `outputs/light_sweep2/`), env frame: a warm 0.7 x 0.25 m panel in the top
# front of the hood (where real hoods have it; further back it reflects in the worktop in the front view) and a small
# soft key from front-left for contact shadows. With the dome at 200 @ 7000 K and RTX ambient 0.3 (`set_ambient`).
HOOD_LIGHTS = (("panel", (0.62, 0.0, 0.95), 5000.0, 8000.0), ("key", (0.70, 0.45, 0.85), 4500.0, 2000.0))


def build_hood_usd(path=HOOD_USD):
    """Our fume hood cut out of lab_084, placed in the env frame, plus the presentation lights. Spawned once per env, so
    every env has the same backdrop (the whole 31 x 26 m room only fit around env 0). It references the lab and
    deactivates every top-level prim but the hood (group_002), the hood's own lights and the material scopes."""
    from pxr import Gf, Usd, UsdGeom, UsdLux

    lab_path = os.path.join(LABUTOPIA, "Labs/lab_084/lab_084.usd")
    lab = Usd.Stage.Open(lab_path)
    box = (UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
           .ComputeWorldBound(lab.GetPrimAtPath("/World/group_002")).ComputeAlignedRange())
    lo, hi = box.GetMin(), box.GetMax()
    keep = {"group_002"}
    for c in lab.GetPrimAtPath("/World").GetChildren():
        if c.HasAPI(UsdLux.LightAPI):
            t = UsdGeom.Xformable(c).ComputeLocalToWorldTransform(0).ExtractTranslation()
            if lo[0] <= t[0] <= hi[0] and lo[1] <= t[1] <= hi[1]:
                keep.add(c.GetName())
        elif not c.IsA(UsdGeom.Xformable):  # Looks scopes and such
            keep.add(c.GetName())

    os.makedirs(os.path.dirname(path), exist_ok=True)
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Hood")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Xform.Define(stage, "/Hood/offset").AddTranslateOp().Set(Gf.Vec3d(*(-v for v in LAB_ANCHOR)))
    UsdGeom.Xform.Define(stage, "/Hood/offset/lab").GetPrim().GetReferences().AddReference(lab_path, "/World")
    for c in lab.GetPrimAtPath("/World").GetChildren():
        if c.GetName() not in keep:
            stage.OverridePrim(f"/Hood/offset/lab/{c.GetName()}").SetActive(False)
    for name, pos, temp, power in HOOD_LIGHTS:
        if name == "panel":
            L = UsdLux.RectLight.Define(stage, f"/Hood/{name}")
            L.CreateWidthAttr(0.7)
            L.CreateHeightAttr(0.25)  # emits along its -z: identity faces down
        else:
            L = UsdLux.SphereLight.Define(stage, f"/Hood/{name}")
            L.CreateRadiusAttr(0.08)
        L.CreateIntensityAttr(power)
        L.CreateEnableColorTemperatureAttr(True)
        L.CreateColorTemperatureAttr(temp)
        L.AddTranslateOp().Set(Gf.Vec3d(*pos))
    stage.Save()
    print(f"hood USD: kept {sorted(keep)}")
    return path


def set_ambient(env, env_ids, value: float = 0.3):
    """RTX ambient fill (kit default 1.0 flattens the shading)."""
    import carb

    carb.settings.get_settings().set("/rtx/sceneDb/ambientLightIntensity", value)


def rack_frame(env, name):
    """Rack position (env frame) and rotation matrix, batched over envs."""
    r = env.scene[name].data
    return r.root_pos_w.torch - env.scene.env_origins, M.matrix_from_quat(r.root_quat_w.torch)


def hole_positions(env, name):
    """Hole centres on the worktop, env frame: (num_envs, 5, 3)."""
    pos, rot = rack_frame(env, name)
    local = torch.zeros(5, 3, device=env.device)
    local[:, 1] = torch.tensor(HOLES_Y, device=env.device)
    return pos[:, None] + torch.einsum("nij,kj->nki", rot, local)


def reset_tube_scene(env, env_ids, src_range: dict, dst_range: dict, yaw: float):
    """Racks at random positions, turned to face the robot (+-yaw), and the tube in a random source slot."""
    n = len(env_ids)
    o = env.scene.env_origins[env_ids]

    def u(lo, hi):
        return torch.rand(n, device=env.device) * (hi - lo) + lo

    for name, rng in (("rack_src", src_range), ("rack_dst", dst_range)):
        x, y = u(*rng["x"]), u(*rng["y"])
        q = M.quat_from_euler_xyz(torch.zeros(n, device=env.device), torch.zeros(n, device=env.device),
                                  torch.atan2(y, x) + u(-yaw, yaw))
        pose = torch.cat([torch.stack([x, y, torch.zeros_like(x)], -1) + o, q], -1)
        env.scene[name].write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        env.scene[name].write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=env_ids)
    # The rack's sim pose updates on the next step; compute the slot from the pose just written.
    holes_local = torch.tensor(HOLES_Y, device=env.device)[torch.randint(0, 5, (n,), device=env.device)]
    src = env.scene["rack_src"].data
    pos, quat = src.root_pos_w.torch[env_ids], src.root_quat_w.torch[env_ids]
    slot = pos + M.quat_apply(quat, torch.stack([torch.zeros(n, device=env.device), holes_local,
                                                  torch.full((n,), TUBE_L / 2 + 0.001, device=env.device)], -1))
    tube = env.scene["tube"]
    tube.write_root_pose_to_sim_index(root_pose=torch.cat([slot, quat], -1), env_ids=env_ids)
    tube.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=env_ids)


def tube_in_rack(env, min_jaw: float = 0.5):
    """Success: the tube is inside a target-rack hole, whatever its lean. Its bottom
    rests on the worktop within a hole (bottom centre within half the lower-plate hole width of the hole axis), and
    the jaw is open (released). A tube on the rack top, on the worktop, caught on a plate or still held fails."""
    tube = env.scene["tube"].data
    p = tube.root_pos_w.torch - env.scene.env_origins
    bottom = p - M.matrix_from_quat(tube.root_quat_w.torch)[:, :, 2] * TUBE_L / 2
    d = (bottom[:, None, :2] - hole_positions(env, "rack_dst")[..., :2]).norm(dim=-1).min(dim=1).values
    on_worktop = bottom[:, 2] < 0.01
    robot = env.scene["robot"]
    jaw = robot.data.joint_pos.torch[:, robot.find_joints("gripper")[0][0]]
    return (d < HOLES[0][0] / 2) & on_worktop & (jaw > min_jaw)


def tube_lifted(env, min_z: float = 0.06, max_dist: float = 0.06):
    """Grasp done: tube centre lifted >1 cm off its seated height (0.047 m) and near the TCP. `mdp.object_grasped`
    ("TCP within 6 cm, jaw not fully open") fired ~25 steps before the jaw closed, so Mimic replayed the close and
    lift relative to the target rack (2026-12-20)."""
    tube = env.scene["tube"].data.root_pos_w.torch
    tcp = env.scene["ee_frame"].data.target_pos_w.torch[:, 0]
    return (tube[:, 2] - env.scene.env_origins[:, 2] > min_z) & (torch.linalg.vector_norm(tube - tcp, dim=1) < max_dist)


@configclass
class TubeSubtaskCfg(ObsGroup):
    grasp_1 = ObsTerm(func=tube_lifted)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class SO101TubeIKAbsEnvCfg(SO101StackIKAbsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        s = self.scene
        s.cube_1 = s.cube_2 = s.cube_3 = None
        # Grip torque 1 -> 2 N.m (STS3215 stalls at ~2-3 N.m): at 1 N.m the thin tube slips out on the carry.
        s.robot.actuators["gripper"].joint_effort_limit = 2.0
        if os.environ.get("SO101_VPAD", "0") == "1":  # off: 6/20 vs 14/20 without (2026-12-20)
            s.robot.spawn.func = spawn_robot_with_vpad
        if not os.path.exists(RACK_USD):
            build_rack_usd()
        rack = sim_utils.UsdFileCfg(usd_path=RACK_USD)
        s.rack_src = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/RackSrc", spawn=rack,
                                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.16, -0.10, 0.0)))
        s.rack_dst = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/RackDst", spawn=rack,
                                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.16, 0.10, 0.0)))
        s.tube = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Tube",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.16, -0.10, TUBE_L / 2 + 0.001)),
            spawn=sim_utils.CylinderCfg(
                radius=TUBE_R, height=TUBE_L, axis="Z",
                rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16,
                                                             solver_velocity_iteration_count=1,
                                                             max_depenetration_velocity=1.0),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.015),
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.15, 0.15)),
            ),
        )
        if os.environ.get("SO101_TUBE_LOOK", "plain") != "plain":  # visual only, same collider (tube_look.py)
            from .tube_look import spawn_tube

            s.tube.spawn.func = spawn_tube
            if os.environ.get("SO101_TUBE_FILL"):
                from .tube_look import spawn_rack

                for r in (s.rack_src, s.rack_dst):
                    r.spawn = rack.replace(func=spawn_rack)
        if os.environ.get("SO101_LAB", "1") != "0":
            if not os.path.exists(HOOD_USD):
                build_hood_usd()
            s.lab = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Hood", spawn=sim_utils.UsdFileCfg(usd_path=HOOD_USD))
            s.table.spawn.visible = False  # the hood worktop is the visible table; the stock table keeps the collider
            s.plane.spawn.visible = False
            s.light.spawn.intensity = 200.0  # the hood's own light + HOOD_LIGHTS do the rest
            s.light.spawn.enable_color_temperature, s.light.spawn.color_temperature = True, 7000.0
            self.events.set_ambient = EventTerm(func=set_ambient, mode="startup")

        pol = self.observations.policy
        pol.object = pol.cube_positions = pol.cube_orientations = None
        self.observations.subtask_terms = TubeSubtaskCfg()
        self.events.randomize_cube_positions = None
        self.events.reset_tube_scene = EventTerm(
            func=reset_tube_scene, mode="reset",
            # Holes at r ~0.17-0.22 m: further out, wrist_flex hits its limit at carry height and the tube tilts
            # >10 deg, which jams it in the two hole plates.
            # The 1.2x rack is 18.8 cm long: |y| >= 0.11 and yaw 0.15 keep the two racks >= ~2 cm apart; outer holes
            # stay within r ~0.23 m.
            params={"src_range": {"x": (0.13, 0.18), "y": (-0.13, -0.11)},
                    "dst_range": {"x": (0.13, 0.18), "y": (0.11, 0.13)}, "yaw": 0.15},
        )
        t = self.terminations
        t.cube_1_dropping = t.cube_2_dropping = t.cube_3_dropping = None
        t.tube_dropping = DoneTerm(func=mdp.root_height_below_minimum,
                                   params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("tube")})
        t.success = DoneTerm(func=tube_in_rack)


@configclass
class SO101TubeJointPosEnvCfg(SO101TubeIKAbsEnvCfg):
    """Policy eval env: absolute joint-position actions, as the LeRobot datasets store them."""

    def __post_init__(self):
        super().__post_init__()
        from .stack_env_cfg import SO101_ARM_JOINTS

        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=SO101_ARM_JOINTS, scale=1.0, use_default_offset=False)
        self.actions.gripper_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=["gripper"], scale=1.0, use_default_offset=False)


@configclass
class SO101TubeMimicEnvCfg(SO101TubeIKAbsEnvCfg, MimicEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        from isaaclab_mimic.envs.franka_stack_ik_abs_mimic_env_cfg import FrankaCubeStackIKAbsMimicEnvCfg

        self.datagen_config = FrankaCubeStackIKAbsMimicEnvCfg().datagen_config
        self.datagen_config.name = "so101_tube_ik_abs"
        self.datagen_config.generation_keep_failed = False
        common = dict(subtask_term_offset_range=(0, 0), selection_strategy="nearest_neighbor_object",
                      selection_strategy_kwargs={"nn_k": 3}, action_noise=0.002, num_interpolation_steps=5,
                      num_fixed_steps=0, apply_noise_during_interpolation=False)
        self.subtask_configs = {"so101": [
            SubTaskConfig(object_ref="tube", subtask_term_signal="grasp_1", description="Grasp the tube", **common),
            SubTaskConfig(object_ref="rack_dst", subtask_term_signal=None, description="Drop it into the rack", **common),
        ]}
        self.subtask_configs["so101"][0].subtask_term_offset_range = (10, 20)


@configclass
class SO101TubeMimicCamDREnvCfg(SO101TubeMimicEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.place_front_cam = EventTerm(func=randomize_front_cam, mode="reset", params=dict(CAM_DR))
