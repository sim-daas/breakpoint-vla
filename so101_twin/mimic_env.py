"""Franka's IK-Abs Mimic env with a frame fix: Mimic works in the env frame (object poses are relative to
the env origin), while the SO-101 IK-Abs action is a pose in the robot base frame, which sits rotated
90 deg about z and 3 cm down. The Franka env assumes both frames coincide."""

import torch

import isaaclab.utils.math as PoseUtils
from isaaclab_mimic.envs.franka_stack_ik_abs_mimic_env import FrankaCubeStackIKAbsMimicEnv


class SO101StackIKAbsMimicEnv(FrankaCubeStackIKAbsMimicEnv):
    def get_subtask_term_signals(self, env_ids=None):
        # The signals the task's subtask configs use (stack: grasp_1, stack_1; tube: grasp_1), not Franka's fixed three.
        env_ids = slice(None) if env_ids is None else env_ids
        names = {c.subtask_term_signal for cs in self.cfg.subtask_configs.values() for c in cs if c.subtask_term_signal}
        return {k: self.obs_buf["subtask_terms"][k][env_ids] for k in names}

    def _env_T_base(self, env_ids=slice(None)) -> torch.Tensor:
        robot = self.scene["robot"].data
        pos = robot.root_pos_w.torch[env_ids] - self.scene.env_origins[env_ids]
        return PoseUtils.make_pose(pos, PoseUtils.matrix_from_quat(robot.root_quat_w.torch[env_ids]))

    def target_eef_pose_to_action(self, target_eef_pose_dict, gripper_action_dict, noise=None, env_id=0):
        env_T_base = self._env_T_base([env_id])[0]
        base_pose = {k: PoseUtils.pose_inv(env_T_base) @ v for k, v in target_eef_pose_dict.items()}
        return super().target_eef_pose_to_action(base_pose, gripper_action_dict, noise, env_id)

    def action_to_target_eef_pose(self, action):
        # Rows are timesteps of one demo; the base sits at the same env-frame pose in every env.
        env_T_base = self._env_T_base([0])
        return {k: env_T_base @ v for k, v in super().action_to_target_eef_pose(action).items()}
