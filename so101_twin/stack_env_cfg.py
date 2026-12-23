"""SO-101 cube stacking (one stack: red on blue; green stays on the table as a distractor) with cameras, on top of Isaac Lab's upstream SO-101 stack task
(`isaaclab_tasks.contrib.stack.config.so101`), which has no cameras and no Mimic config.

- SO101StackIKAbsEnvCfg: absolute-pose IK actions [pos, quat xyzw, gripper closedness 0..1], for scripted
  source demos and Mimic. Front camera + wrist camera, 240x320 like piper_twin.
- SO101StackMimicEnvCfg: the same env plus Franka IK-Abs stack Mimic settings (3 subtasks).
- SO101StackMimicCamDREnvCfg: the Mimic env with the front camera re-posed every episode (AnyViewDex-style).
- SO101StackJointPosEnvCfg: absolute joint-position actions (5 arm + gripper), for closed-loop policy eval,
  matching the real SO-101 LeRobot action space (6 joint targets).
"""

import math
import os

import torch

import isaaclab.sim as sim_utils
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from isaaclab_tasks.contrib.stack import mdp
from isaaclab_tasks.contrib.stack.config.so101.stack_ik_abs_env_cfg import SO101CubeStackEnvCfg
from isaaclab_tasks.contrib.stack.stack_env_cfg import ObservationsCfg

# Front camera in the env frame (robot base at the origin, reaching +x; cubes at x 0.15-0.30).
# Opposite the robot, looking back at the workspace centre. D435-like 69 deg HFOV, as piper_twin.
# SO101_FRONT_EYE="x,y,z" overrides the eye (camera-placement experiment, 2026-12-12); the look-at stays.
FRONT_EYE = tuple(float(v) for v in os.environ.get("SO101_FRONT_EYE", "0.62,0.0,0.38").split(","))
FRONT_TARGET = (0.20, 0.0, 0.02)
CAM_SIZE = (240, 320)  # height, width; the real 640x480 camera is downscaled to this
FOCAL_LENGTH = 15.3
# Wrist camera on the outside of the fixed jaw, in the gripper link frame (fingers along -z, fixed jaw on -x,
# moving jaw on +x). ROS convention: looks along the fingers, tilted 30 deg towards the moving jaw, jaws at
# the bottom of the image, like the printable SO-101 wrist mount.
WRIST_POS = (-0.07, 0.0, -0.01)
WRIST_ROT = (0.68301, 0.68301, 0.18301, 0.18301)
# Grasp point, in the gripper link frame: where a grasped cube's centre sits, measured in sim (+2 mm off the
# fixed jaw, whose inner face is at x = -0.009; fingertips end at z = -0.105).
TCP_OFFSET = (0.016, -0.005, -0.085)

SO101_ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# Episode-level front-camera randomisation, modelled on AnyViewDex Table II: azimuth around the look-at
# point, eye height +-0.15 m, look-at origin +-3 cm. Pitch comes from the look-at, so it is not sampled.
CAM_DR = {"azimuth_deg": 45.0, "height": 0.15, "target": 0.03}


def joint_pos_target(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Commanded joint positions (the PD targets the action terms set last step)."""
    return env.scene[asset_cfg.name].actuators.target_command.position.torch[:, asset_cfg.joint_ids]


def orbit_eye(azimuth: torch.Tensor, dz: torch.Tensor, eye=FRONT_EYE, target=FRONT_TARGET) -> torch.Tensor:
    """Front-camera eye rotated by `azimuth` [rad] about the vertical through `target`, raised by `dz`."""
    ex, ey = eye[0] - target[0], eye[1] - target[1]
    c, s = torch.cos(azimuth), torch.sin(azimuth)
    return torch.stack([target[0] + c * ex - s * ey, target[1] + s * ex + c * ey, eye[2] + dz], dim=-1)


def set_front_cam(env, env_ids, azimuth, dz, dtarget):
    """Place the front camera of `env_ids` (env-frame orbit parameters, tensors of len(env_ids))."""
    origins = env.scene.env_origins[env_ids]
    eyes = orbit_eye(azimuth, dz) + origins
    targets = torch.tensor(FRONT_TARGET, device=env.device) + dtarget + origins
    for name in ("front_cam", "front_hd"):  # front_hd: 1080p twin used only for video (scripts/record_video.py)
        if name in env.scene.sensors:
            env.scene.sensors[name].set_world_poses_from_view(eyes, targets, env_ids)


def place_front_cam(env, env_ids, azimuth_deg: float = 0.0, height: float = 0.0):
    """Fixed front-camera viewpoint; the nominal one by default, or an eval viewpoint."""
    n = len(env_ids)
    full = lambda v: torch.full((n,), v, device=env.device)  # noqa: E731
    set_front_cam(env, env_ids, full(math.radians(azimuth_deg)), full(height), torch.zeros(n, 3, device=env.device))


def randomize_front_cam(env, env_ids, azimuth_deg: float, height: float, target: float):
    def u(lim, *shape):  # uniform in [-lim, lim]
        return (torch.rand(len(env_ids), *shape, device=env.device) * 2 - 1) * lim

    set_front_cam(env, env_ids, u(math.radians(azimuth_deg)), u(height), u(target, 3))


@configclass
class SO101ObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        joint_pos_abs = ObsTerm(func=mdp.joint_pos)  # LeRobot observation.state (5 arm + gripper)
        joint_pos_target = ObsTerm(func=joint_pos_target)  # action labels
        front_cam = ObsTerm(
            func=mdp.image, params={"sensor_cfg": SceneEntityCfg("front_cam"), "data_type": "rgb", "normalize": False}
        )
        wrist_cam = ObsTerm(
            func=mdp.image, params={"sensor_cfg": SceneEntityCfg("wrist_cam"), "data_type": "rgb", "normalize": False}
        )

    policy: PolicyCfg = PolicyCfg()
    rgb_camera = None


def _camera(prim_path, pos, rot):
    return CameraCfg(
        prim_path=prim_path,
        update_period=0.0,
        height=CAM_SIZE[0],
        width=CAM_SIZE[1],
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=FOCAL_LENGTH, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.01, 2.0)
        ),
        offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="ros"),
    )


@configclass
class SO101StackIKAbsEnvCfg(SO101CubeStackEnvCfg):
    observations: SO101ObservationsCfg = SO101ObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.isaac_teleop = None  # XR teleop pipeline; demos are scripted
        # End effector = grasp point, for both the IK target and ee_frame (upstream leaves both at the gripper link
        # origin, 8.5 cm from a held cube, so the 6 cm `object_grasped` subtask signal never fires).
        self.actions.arm_action.body_offset = DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=TCP_OFFSET)
        self.scene.ee_frame.target_frames[0].offset.pos = TCP_OFFSET
        # Upstream spawns cubes out to r = 0.32 m, but top-down grasps at table height straighten the elbow
        # past r ~ 0.25 m (measured: the descent stalls 4 cm above the cube). Keep the cubes inside that.
        self.events.randomize_cube_positions.params["pose_range"].update(x=(0.12, 0.24), y=(-0.10, 0.10))
        # Success also wants the jaw "open", by default within ~3e-4 rad of 1.745, but the jaw settles at
        # its 1.7453 limit and fails that; accept 0.2 rad, as upstream's joint-teleop SO-101 env does (0.5).
        # One stack only (red on blue): the second stack fails on gripper geometry, not on learning. The SO-101 jaw
        # servo sticks out 8.4 cm sideways and knocks the 2-cube tower when the third cube is within ~7 cm of it.
        self.terminations.success = DoneTerm(
            func=mdp.cubes_stacked, params={"cube_3_cfg": None, "atol": 0.2, "rtol": 0.0}
        )
        self.scene.front_cam = _camera("{ENV_REGEX_NS}/front_cam", FRONT_EYE, (0.0, 0.0, 0.0, 1.0))
        self.scene.wrist_cam = _camera("{ENV_REGEX_NS}/Robot/gripper/wrist_cam", WRIST_POS, WRIST_ROT)
        self.image_obs_list = ["front_cam", "wrist_cam"]
        self.num_rerenders_on_reset = 1  # else the first frame after a reset is blank or stale
        # The offset cannot express a look-at, so the nominal front pose is applied on every reset.
        self.events.place_front_cam = EventTerm(func=place_front_cam, mode="reset")


@configclass
class SO101StackMimicEnvCfg(SO101StackIKAbsEnvCfg, MimicEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Reuse Franka's IK-Abs stack datagen and subtask settings (same cubes, same subtask signals).
        from isaaclab_mimic.envs.franka_stack_ik_abs_mimic_env_cfg import FrankaCubeStackIKAbsMimicEnvCfg

        franka = FrankaCubeStackIKAbsMimicEnvCfg()
        self.datagen_config = franka.datagen_config
        self.datagen_config.name = "so101_stack_ik_abs"
        # Franka keeps failed attempts in a side file: ~2.3x the successes' size here (two cameras), and slower.
        self.datagen_config.generation_keep_failed = False
        grasp, place = franka.subtask_configs["franka"][:2]  # pick red, place on blue (the final subtask)
        place.subtask_term_signal, place.subtask_term_offset_range = None, (0, 0)
        self.subtask_configs = {"so101": [grasp, place]}


@configclass
class SO101StackMimicCamDREnvCfg(SO101StackMimicEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.place_front_cam = EventTerm(func=randomize_front_cam, mode="reset", params=dict(CAM_DR))


@configclass
class SO101StackJointPosEnvCfg(SO101StackIKAbsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=SO101_ARM_JOINTS, scale=1.0, use_default_offset=False
        )
        self.actions.gripper_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=["gripper"], scale=1.0, use_default_offset=False
        )

