"""PiPER twin tasks. Importing this module registers them; Isaac Lab scripts take
`--external_callback piper_twin.register`, and gym ids also work as `piper_twin:<id>`."""

import gymnasium as gym

_CFG = f"{__name__}.stack_env_cfg"

gym.register(
    id="IsaacContrib-Stack-Cube-Piper-IK-Rel-Visuomotor",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={"env_cfg_entry_point": f"{_CFG}:PiperStackIKRelEnvCfg"},
    disable_env_checker=True,
)
gym.register(
    id="Isaac-Stack-Cube-Piper-IK-Rel-Visuomotor-Mimic-v0",
    entry_point="isaaclab_mimic.envs.franka_stack_ik_rel_mimic_env:FrankaCubeStackIKRelMimicEnv",
    kwargs={"env_cfg_entry_point": f"{_CFG}:PiperStackMimicEnvCfg"},
    disable_env_checker=True,
)
gym.register(
    id="IsaacContrib-Stack-Cube-Piper-Joint-Pos-Visuomotor",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={"env_cfg_entry_point": f"{_CFG}:PiperStackJointPosEnvCfg"},
    disable_env_checker=True,
)


def register():
    """No-op hook for Isaac Lab's --external_callback; the import above did the work."""
