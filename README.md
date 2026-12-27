# Breakpoint VLA

**A small robot arm moves test tubes between two racks. Move its overview camera 20° and it succeeds in at most 3 of 100 tries if it was trained from one camera position, but in 53 of 100 if it was trained from many.** Tested in simulation on an SO-101, a low-cost desktop arm with five joints and a gripper. Built for the Cyberwave Builders SO-101 track, on one RTX A4000 (16 GB).

<!-- VIDEO: on github.com, edit this file, drag docs/tube_demo.mp4 into the editor, and replace the next line with the
     https://github.com/user-attachments/assets/... URL it inserts (alone on its line). GitHub then shows a player here. -->
[![Watch the 62 s demo](docs/tube_demo.jpg)](docs/tube_demo.mp4)

*62 seconds, no sound. Everything is simulated. The tubes were re-rendered for the video: the actions are the policies' own, but both policies were trained and tested on plain red tubes.*

## Result

The arm picks a tube out of one rack and puts it into another, inside a fume hood. It sees only an overview camera, a wrist camera and its own joint positions.

There are two ACT policies. Both had about 1,000 demonstrations and 150,000 training steps. The only difference is the overview camera in the demonstrations:

- **One position:** the camera is always in the same place.
- **Many positions:** the camera is somewhere else in every demonstration (up to 45° to either side and 15 cm up or down).

Tubes in the rack, out of 100 tries:

| Overview camera during the test | One position | Many positions |
|---|---|---|
| **Parked somewhere else** | | |
| Where the first policy trained | 51 | 53 |
| 20° to one side / the other | 0 / 3 | **53 / 53** |
| 40° to one side / the other | 1 / 3 | **41 / 46** |
| 12 cm higher | 1 | **64** |
| **Moving during the task** | | |
| Swings 30° during the grasp | 1 | **50** |
| Never stops, ±40° | 2 | **55** |
| **Camera at the trained position, target rack moves** | | |
| Rack slides 4 cm while the tube is carried | 47 | 42 |

![Camera parked 20 degrees off: the one-position policy misses, the many-positions policy seats the tube](docs/tube_split_20deg.gif)

*The same scene with the camera 20° off. Left: trained from one position. Right: trained from many.*

- **It costs nothing at the original view:** 53 against 51.
- **The one-position policy mostly fails to pick up the tube** once the camera moves. The many-positions policy usually lifts it, and its misses are mostly at the rack.
- **Moving the rack affects both policies about equally.** That test is not about the camera.

### Limits

- Simulation only. Nothing here has run on a real arm.
- One training seed per policy. At 100 tries, a result near 50 has a 95% interval of about ±10.
- All test positions are inside the range used in training (±45°, ±15 cm).
- The policy handles new camera positions, not new looks. With the realistic blood tube from the video it seated 2 of 30, against 18 of 30 with the plain tube. Brighter rendering alone brought the plain tube down to 6 of 30.

Raw data, one row per try: [`results/`](results). `tube_views.md` has the intervals. Repeating two of the tests with 4 parallel environments instead of 10 gave similar numbers (52 against 53, and 3 against 1).

## Earlier: cube stacking, same idea

The arm puts a red cube on a blue one. 1,000 demonstrations per dataset, 100 tries per cell, one training seed.

| Policy, camera in training | 0° | +20° | −20° | +40° | −40° | 12 cm higher |
|---|---|---|---|---|---|---|
| **ACT, many positions** | **65%** | **68%** | **67%** | **48%** | **57%** | **65%** |
| ACT, one position | 64% | 20% | 7% | 6% | 0% | 47% |
| SmolVLA, many positions | 52% | 48% | 48% | 45% | 47% | 45% |
| SmolVLA, one position | 38% | 41% | 37% | 19% | 23% | 43% |

![ACT at +40 degrees, one position vs many](docs/so101_fixed_vs_camdr_40.gif)

*The view from +40°. Top: one position. Bottom: many positions.*

Before that: cube stacking on a PiPER arm (SmolVLA 52/100, ACT 41/100) and SmolVLA on the LIBERO benchmark (258/400).

## How it works

1. A script performs the task 10 times in simulation.
2. Isaac Lab Mimic turns those into about 1,000 demonstrations, with the overview camera fixed (`fixed`) or re-placed every time (`camdr`).
3. The demonstrations are converted to a LeRobot dataset, and ACT is trained on each.
4. The best checkpoint is picked on separate validation scenes at the original view, then tested on 100 new scenes per condition.

## Run it

You need Linux, an NVIDIA RTX GPU with 16 GB, and [conda](https://docs.conda.io). There are two environments: `env_arena` (Isaac Sim 6.1, Isaac Lab 3) and `env_lerobot` (LeRobot 0.6.1). Trained checkpoints are not included.

```bash
bash scripts/setup_envs.sh

# fume hood scene (LabUtopia, about 50 MB)
~/miniconda3/envs/env_lerobot/bin/hf download Ruinwalker/LabUtopia-Dataset --repo-type dataset \
  --include "Labs/lab_084/*" --local-dir assets/labutopia

# test tubes: demonstrations, both datasets, training, validation and the six parked-camera tests
TASK=tube NUM_ENVS=12 STEPS=150000 CKPTS="030000 040000 050000 070000 090000 110000 130000 150000" \
  bash scripts/so101_sim.sh

bash scripts/tube_motion.sh eval   # moving camera and sliding rack
bash scripts/so101_sim.sh          # the cube task
```

Every stage is skipped if its output exists, so you can stop and restart. Set `NTFY_URL` to get a message when a run finishes.

| Path | What |
|---|---|
| `so101_twin/tube_env_cfg.py` | the test-tube task: racks, tube, hood, success check |
| `so101_twin/perturb.py` | moves the camera or the rack during a try |
| `so101_twin/tube_look.py` | the realistic tubes, for video only |
| `so101_twin/stack_env_cfg.py` | the robot, its cameras and the cube task |
| `scripts/so101_sim.sh` | the whole pipeline |
| `scripts/so101_tube_scripted.py` | the scripted demonstrations |
| `scripts/eval_sim.py`, `serve_policy.py`, `report.py` | testing and the results tables |
| `scripts/record_video.py`, `tube_videos.sh`, `tube_cine*.sh`, `tube_look_footage.sh` | video footage |
| `scripts/vla_jepa.sh`, `piper_twin/`, `scripts/phase*.sh` | earlier experiments |

## Papers this builds on

- [ACT](https://arxiv.org/abs/2304.13705) (Zhao et al., 2023) and [SmolVLA](https://arxiv.org/abs/2506.01844) (Shukor et al., 2025): the two policies, used as implemented in LeRobot.
- [MimicGen](https://arxiv.org/abs/2310.17596) (Mandlekar et al., 2023): the method behind Isaac Lab Mimic, which turns 10 demonstrations into 1,000.
- [RoVi-Aug](https://arxiv.org/abs/2409.03403) and [Do You Know Where Your Camera Is?](https://arxiv.org/abs/2510.02268): earlier work on policies that fail when the camera moves, with other fixes.
- [LIBERO](https://arxiv.org/abs/2306.03310) (Liu et al., 2023): the benchmark in the earlier experiments.

New here: the test-tube task, the demonstrations with a different camera position each time, and the tests that move the camera or the rack during a try.

## Credits

The fume hood is from [LabUtopia](https://huggingface.co/datasets/Ruinwalker/LabUtopia-Dataset), licensed CC BY-NC 4.0, and appears in the video and images here. Built with [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [Isaac Lab-Arena](https://github.com/isaac-sim/IsaacLab-Arena) and [LeRobot](https://github.com/huggingface/lerobot).
