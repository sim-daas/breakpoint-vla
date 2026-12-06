"""PiPER cube stacking: the Franka visuomotor stack task and its Mimic config, with the robot,
workspace and camera swapped. One fixed RGB camera (no wrist camera), 4:3 like the real one.

- PiperStackIKRelEnvCfg: IK-relative actions, for teleop recording and Mimic.
- PiperStackMimicEnvCfg: the same env with Franka's Mimic subtask/datagen settings.
- PiperStackJointPosEnvCfg: absolute joint-position actions, for closed-loop policy eval.
"""

from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.devices.device_base import DevicesCfg
from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_mimic.envs.franka_stack_ik_rel_visuomotor_mimic_env_cfg import (
    FrankaCubeStackIKRelVisuomotorMimicEnvCfg,
)
from isaaclab_tasks.contrib.stack import mdp
from isaaclab_tasks.contrib.stack.config.franka.stack_ik_rel_visuomotor_env_cfg import (
    FrankaCubeStackVisuomotorEnvCfg,
    ObservationsCfg,
)
from isaaclab_tasks.contrib.stack.stack_env_cfg import make_ee_frame_cfg

from .robot import PIPER_GRIPPER_OPEN, PIPER_HIGH_PD_CFG, PIPER_TCP_OFFSET

_LINKS = "{ENV_REGEX_NS}/Robot/Geometry/base_link"
_GRIPPER_BASE = f"{_LINKS}/link1/link2/link3/link4/link5/link6/flange_link/gripper_base"

# Fixed camera, set to a plausible table view until Track B calibrates the real one.
# Position in the robot base frame; rotation xyzw, ROS convention, looking at (0.27, 0, 0.10).
# Focal length gives a RealSense D435-like 69 deg horizontal FOV with the stock 20.955 mm aperture.
TABLE_CAM_POS = (0.62, 0.28, 0.42)
TABLE_CAM_ROT = (0.38515, 0.80136, -0.41251, -0.19826)
TABLE_CAM_FOCAL_LENGTH = 15.3
TABLE_CAM_SIZE = (240, 320)  # height, width


def joint_pos_target(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Commanded joint positions (the PD targets the action term set last step)."""
    return env.scene[asset_cfg.name].actuators.target_command.position.torch[:, asset_cfg.joint_ids]


@configclass
class PiperObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        joint_pos_abs = ObsTerm(func=mdp.joint_pos)  # LeRobot observation.state
        joint_pos_target = ObsTerm(func=joint_pos_target)  # LeRobot action labels, one step later
        wrist_cam = None

    policy: PolicyCfg = PolicyCfg()


@configclass
class PiperStackIKRelEnvCfg(FrankaCubeStackVisuomotorEnvCfg):
    observations: PiperObservationsCfg = PiperObservationsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = PIPER_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.semantic_tags = [("class", "robot")]

        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["joint[1-6]"],
            body_name="gripper_base",
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
            scale=0.5,
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=PIPER_TCP_OFFSET),
        )
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["gripper_joint.*"],
            open_command_expr={"gripper_joint.*": PIPER_GRIPPER_OPEN},
            close_command_expr={"gripper_joint.*": 0.0},
        )
        self.gripper_joint_names = ["gripper_joint.*"]
        self.gripper_open_val = PIPER_GRIPPER_OPEN
        self.gripper_threshold = 0.005

        self.scene.ee_frame = make_ee_frame_cfg(
            base_prim_path=_LINKS,
            target_specs=[(_GRIPPER_BASE, "end_effector", PIPER_TCP_OFFSET)],
            marker_scale=(0.1, 0.1, 0.1),
        )

        # The PiPER reaches ~0.63 m; top-down grasps work for x in 0.2-0.45 m at table height.
        cube_pose = self.events.randomize_cube_positions.params
        cube_pose["pose_range"].update(x=(0.22, 0.38), y=(-0.12, 0.12))
        cube_pose["min_separation"] = 0.08
        self.scene.cube_1.init_state.pos = (0.25, 0.0, 0.0203)
        self.scene.cube_2.init_state.pos = (0.32, 0.06, 0.0203)
        self.scene.cube_3.init_state.pos = (0.35, -0.08, 0.0203)

        self.scene.wrist_cam = None
        self.image_obs_list = ["table_cam"]
        self.scene.table_cam.height, self.scene.table_cam.width = TABLE_CAM_SIZE
        self.scene.table_cam.offset.pos = TABLE_CAM_POS
        self.scene.table_cam.offset.rot = TABLE_CAM_ROT
        self.scene.table_cam.spawn.focal_length = TABLE_CAM_FOCAL_LENGTH

        self.teleop_devices = DevicesCfg(
            devices={"keyboard": Se3KeyboardCfg(pos_sensitivity=0.05, rot_sensitivity=0.05, sim_device=self.sim.device)}
        )


@configclass
class PiperStackMimicEnvCfg(FrankaCubeStackIKRelVisuomotorMimicEnvCfg, PiperStackIKRelEnvCfg):
    """MRO runs the PiPER env setup, then Franka's datagen and subtask settings on top."""

    # Redeclared: the dataclass would otherwise take Franka's inherited field from the Mimic base.
    observations: PiperObservationsCfg = PiperObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.datagen_config.name = "piper_stack_ik_rel_visuomotor"


@configclass
class PiperStackJointPosEnvCfg(PiperStackIKRelEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=["joint[1-6]"], scale=1.0, use_default_offset=False
        )
