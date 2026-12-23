"""SO-101 twin tasks. Importing this module registers them; Isaac Lab scripts take
`--external_callback so101_twin.register`."""

import gymnasium as gym

_CFG = f"{__name__}.stack_env_cfg"
_MIMIC = f"{__name__}.mimic_env:SO101StackIKAbsMimicEnv"

for gym_id, entry, cfg in (
    ("SO101-Stack-IK-Abs-Visuomotor", "isaaclab.envs:ManagerBasedRLEnv", "SO101StackIKAbsEnvCfg"),
    ("SO101-Stack-IK-Abs-Visuomotor-Mimic-v0", _MIMIC, "SO101StackMimicEnvCfg"),
    ("SO101-Stack-IK-Abs-Visuomotor-CamDR-Mimic-v0", _MIMIC, "SO101StackMimicCamDREnvCfg"),
    ("SO101-Stack-Joint-Pos-Visuomotor", "isaaclab.envs:ManagerBasedRLEnv", "SO101StackJointPosEnvCfg"),
    ("SO101-Tube-IK-Abs-Visuomotor", "isaaclab.envs:ManagerBasedRLEnv", "tube_env_cfg:SO101TubeIKAbsEnvCfg"),
    ("SO101-Tube-Joint-Pos-Visuomotor", "isaaclab.envs:ManagerBasedRLEnv", "tube_env_cfg:SO101TubeJointPosEnvCfg"),
    ("SO101-Tube-IK-Abs-Visuomotor-Mimic-v0", _MIMIC, "tube_env_cfg:SO101TubeMimicEnvCfg"),
    ("SO101-Tube-IK-Abs-Visuomotor-CamDR-Mimic-v0", _MIMIC, "tube_env_cfg:SO101TubeMimicCamDREnvCfg"),
):
    mod, _, cls = cfg.rpartition(":")
    entry_cfg = f"{__name__}.{mod}:{cls}" if mod else f"{_CFG}:{cls}"
    gym.register(id=gym_id, entry_point=entry, kwargs={"env_cfg_entry_point": entry_cfg}, disable_env_checker=True)


def register():
    """No-op hook for Isaac Lab's --external_callback; the import above did the work."""
