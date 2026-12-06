# Evaluation protocol

Written before any real-robot run and fixed for Track B. Sim (Phases 1–3) and real use the same task, success rule, stage labels and CSV schema, so `scripts/report.py` reads both.

## Task and success

- **Task:** "Stack the red cube on the blue cube, then the green cube on the red cube." Three 4 cm cubes, AgileX PiPER, one fixed RGB camera.
- **Success:**
  - **Sim:** the stack task's `success` termination fires. It needs all three cubes stacked in order, aligned within the task's tolerances, with the gripper open.
  - **Real:** the operator records success when the three cubes are stacked in order, the gripper has released, and the stack stands for 2 s.
- **Time limit:** 30 s (600 steps at 20 Hz) in sim; 60 s on the real arm.

## Initial conditions

- **Robot start:** the ready pose in `piper_twin/robot.py` (gripper base 0.30 m in front of the base, 0.22 m up, pointing down, fingers open). Sim adds Gaussian joint noise (σ = 0.02 rad) at reset.
- **Cube workspace:** x 0.22–0.38 m, y −0.12–0.12 m in the robot base frame, yaw ±1 rad, at least 8 cm apart.
- **Sim seeds:** episodes run in rounds of `num_envs`, and round r uses seed `base + r`.
  - `val` (base 1000) is only for choosing checkpoints.
  - `test` (base 0) is only for reported numbers.
  - Every policy is evaluated with the same `num_envs` (10), so policies share initial conditions.
- **Real layouts:** take 10 layouts from sim test seeds, print them at 1:1 on a mat registered to the robot base, and use them in a fixed order. Each layout is used `episodes / 10` times.

## Episode counts

| Setting | Episodes per condition | ±CI at 50% / 90% |
|---|---|---|
| Sim | ≥ 100 (Phase 2: 100–200) | ±10 / ±6 points |
| Real baseline and final (before/after fix) | 50 | ±14 / ±9 |
| Real perturbation sweep | 20 | ±21 / ±15 |

Report raw k/n with a Wilson 95% interval. Two policies are only compared on the same initial conditions.

## Perturbation axes (Phase 3 sim, Track B week 3 real)

| Axis | Levels | Sim mechanism | Real |
|---|---|---|---|
| Camera pose | shift 3 / 6 cm, tilt 3 / 6° | `table_cam.offset` | move the tripod by gauge block |
| Robot start pose | joint offsets 0.1 / 0.2 rad | `init_state.joint_pos` | jog before the episode |
| Lighting | dim, side lamp, colour cast | dome light intensity/colour | lamp positions marked on the table |
| Distractors | 1 / 3 unrelated objects | extra rigid objects | same objects, marked spots |
| Instruction | paraphrase, swapped colours | `task` string at the server | same strings |
| Object pose | inside / outside training range | `randomize_cube_positions` ranges | layouts from the wider range |

## Stage and failure labels

`stage` is the furthest subtask reached: `none`, `grasp_1` (red grasped), `stack_1` (red on blue), `grasp_2` (green grasped), or `success`. Sim reads these from the task's subtask terms. A real operator records them from the video.

Failure classes (Phase 3, Track B week 3):

- **Grounding:** a wrong-colour cube was grasped or used as the base.
- **Control:** the right cube, but the grasp, place or release failed.
- **Perception:** fails only under a visual perturbation (camera, lighting, distractors) and succeeds in the nominal condition with the same layout.

## CSV schema

One row per episode. `eval_sim.py` writes it, and real runs use the same columns:

`run, policy, ckpt, condition, seed, env, success, stage, steps`

For real episodes, `seed` is the layout id, `env` is the repeat index, and `steps` is the duration in control steps.

## Camera calibration (when the camera arrives)

1. **Intrinsics:** use the RealSense factory intrinsics, or OpenCV `calibrateCamera` on about 20 ChArUco views. Record fx, fy, cx, cy at the resolution used.
2. **Extrinsics:** put a ChArUco board at a known pose in the robot base frame, either touched off with the gripper tip at three corners or fixed to a jig at the base. `solvePnP` gives T_cam_board, and T_base_cam = T_base_board · T_cam_board⁻¹.
3. **Into the twin** (`piper_twin/stack_env_cfg.py`):
   - `TABLE_CAM_POS`: the translation of T_base_cam.
   - `TABLE_CAM_ROT`: its rotation as an xyzw quaternion, ROS optical convention.
   - `TABLE_CAM_FOCAL_LENGTH = fx · 20.955 / width_px` (aperture in mm).
   - `TABLE_CAM_SIZE`: the real height and width, or the 240×320 the policy sees after resizing.
4. **Check:** render the twin with the real layout and overlay it on a real frame. The cube edges should agree within a few pixels. Then regenerate Mimic data, because the image observations change.

## Real data format

Real recordings must match the sim LeRobot features from `scripts/hdf5_to_lerobot.py`:

- `observation.images.table_cam`: RGB resized to 240×320.
- `observation.state`: joint1..6 (rad) plus one finger opening (m). The PiPER reports total gripper width, so divide it by 2.
- `action`: commanded joint1..6 targets (rad) plus a gripper command (+1 open, −1 close). With leader-arm teleop these are the leader joint positions.
- `task`: the instruction string above.
- Rate: 20 Hz.
