"""AgileX PiPER (6-DOF + parallel gripper) for Isaac Lab, from the USD built by build_asset.sh."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

PIPER_USD = str(Path(__file__).parent / "assets/piper/piper.usd/piper/piper.usda")

# Gripper base 0.30 m in front of the base, 0.22 m up, pointing straight down (FK on the URDF).
PIPER_READY_JOINT_POS = {
    "joint1": 0.0,
    "joint2": 1.659,
    "joint3": -1.138,
    "joint4": 0.0,
    "joint5": 1.137,
    "joint6": 0.0,
    "gripper_joint.*": 0.05,
}
PIPER_GRIPPER_OPEN = 0.05  # per finger, both open positive (see build_asset.sh)
PIPER_TCP_OFFSET = (0.0, 0.0, 0.125)  # gripper_base -> finger pads; fingertips end at 0.138

# Stiff PD and no gravity on the arm, as Franka's HIGH_PD config does for IK tracking.
PIPER_HIGH_PD_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=PIPER_USD,
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=0
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos=PIPER_READY_JOINT_POS),
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-6]"],
            joint_effort_limit=100.0,
            stiffness=400.0,
            damping=80.0,
            armature=1e-3,
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper_joint.*"],
            joint_effort_limit=10.0,
            stiffness=2e3,
            damping=1e2,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
